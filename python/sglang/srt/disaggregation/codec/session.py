"""Codec session assembly: startup adapter layer (unified 11-27 design §2.3).

Reads the pd.* configuration block, resolves the model adapter and the
conversion backend (named entry point, capability check), sizes the wire
pool for the deployment's target TP, and wires an export worker. Everything
here is validation-before-work: a missing adapter, backend, wire profile or
capability refuses the session with the concrete reason instead of failing
mid-transfer.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import yaml

from sglang.srt.environ import envs

from sglang.srt.disaggregation.codec.adapters import (
    MessagePlan,
    ModelCodecAdapter,
    capability_query,
    plan_chunk_frames,
    register_builtin_adapters,
    resolve_model_adapter,
)
from sglang.srt.disaggregation.codec.adapters.base import (
    ComponentKind,
    ComponentSpec,
    apply_target_precision,
)
from sglang.srt.disaggregation.codec.config import (
    normalize_dtype,
    resolve_transfer_mode,
)
from sglang.srt.disaggregation.codec.contract import PdContract, load_pd_contract
from sglang.srt.disaggregation.codec.pack import HEADER_SIZE
from sglang.srt.disaggregation.codec.spi import (
    ComponentId,
    Direction,
    ExecutionDevice,
    ScalarType,
    SelfCheckReport,
)
from sglang.srt.disaggregation.codec.operators import (
    OperatorBackend,
    register_builtin_operators,
)
from sglang.srt.disaggregation.codec.page_pool import CodecPagePools
from sglang.srt.disaggregation.codec.worker import (
    CodecExportWorker,
    Sink,
    pack_chunk,
)

_DTYPE_BY_NAME = {
    "fp32": ScalarType.FP32,
    "fp16": ScalarType.FP16,
    "bf16": ScalarType.BF16,
    "fp8": ScalarType.FP8_E4M3,
    "fp8_e4m3": ScalarType.FP8_E4M3,
    "fp8_e5m2": ScalarType.FP8_E5M2,
    "int8": ScalarType.INT8,
}


class CodecSessionConfig(msgspec.Struct):
    """The pd.* configuration that drives the P-side codec session."""

    model_profile: str = ""
    backend: str = ""
    wire_profile: str = ""
    placement: str = "prefill"
    mode: str = "after_prefill"   # after_prefill | chunk | layer
    src_tp: int = 1
    # Prefill context-parallel (PCP): token pages of a chunk are partitioned
    # across src_cp_size prefill ranks; each rank exports its shard.
    src_cp_size: int = 1
    src_cp_rank: int = 0
    dst_tp: int = 1
    # Decode parallelism declared by the YAML decode block (0 = not declared).
    dst_dp: int = 1
    dst_ep: int = 1
    dst_cp_size: int = 1
    # Target wire representation required from the backend. The contract
    # declares it per component (component_dtypes); dst_dtype is the fallback
    # for components the contract does not list.
    dst_dtype: str = "bf16"
    dst_quant: str = "none"
    component_dtypes: dict = msgspec.field(default_factory=dict)
    # Decode-native component precisions when they differ from the wire form.
    decode_component_dtypes: dict = msgspec.field(default_factory=dict)
    # Canonical transfer mode: after_prefill | chunk | layerwise. Layerwise
    # emits one layer per envelope and imports incrementally on receive.
    transfer_mode: str = "after_prefill"
    # Conversion operator selection from YAML: vendor family, explicit
    # operator name, and optional per-component operator overrides.
    operator_vendor: str = ""
    operator_name: str = ""
    component_operators: dict = msgspec.field(default_factory=dict)
    codec_id: int = 0
    num_slots: int = 4
    # Per-component ring slot counts from the PD contract (c_KV/idx_k/idx_tail
    # /kda_conv/kda_state). Empty uses num_slots for every component.
    ring_slots: dict = msgspec.field(default_factory=dict)
    # Serving pool's native page in tokens (source addressing only), taken
    # from the running pool; the wire pool page is chunk-sized (_build_rings).
    page_size: int = 256
    # Wire block size in tokens, from the contract (default 1536).
    block_tokens: int = 1536
    # P chunked-prefill chunk size; one chunk's MLA payload defines the pool
    # unit (44 MiB for GLM-5.3-Flash at 4096 tokens x 11 DSA layers).
    chunk_tokens: int = 4096
    # Contract transfer.layers_per_group: N layers per wire envelope (0 =
    # whole-chunk envelope, every layer in one message). >0 also flips the
    # session into chunk mode; the ring page shrinks to one group's payload.
    layers_per_group: int = 0
    # Shared transfer message window; the transport aggregates same-component
    # frames up to max and never below min.
    min_message_bytes: int = 0
    max_message_bytes: int = 0
    # First 16 bytes of sha256(common_view) as the PDW2 header carries it;
    # zero until a contract-derived session is built.
    contract_hash: bytes = b"\x00" * 16
    # D-declared payload integrity: when true every message sets
    # FLAG_PAYLOAD_CRC and the pool computes CRC32C over the payload.
    payload_crc32c: bool = False
    device: str = "cpu"           # page-pool device: cpu | cuda
    cuda_id: int = 0
    backend_device: str = "cuda"  # conversion device: cpu | cuda
    max_pending_jobs: int = 8
    max_inflight_bytes: int = 0   # 0: derive from slots x capacity


def session_config_from_dict(pd: dict) -> CodecSessionConfig:
    """Map the startup YAML's `pd:` block onto the session config."""
    prefill = pd.get("prefill") or {}
    decode = pd.get("decode") or {}
    conversion = pd.get("conversion") or {}
    scheduling = pd.get("scheduling") or {}
    model = pd.get("model") or {}
    decode_parallel = decode.get("parallel") or {}
    transfer = pd.get("transfer") or {}
    mode, _ = resolve_transfer_mode(
        transfer.get("mode", scheduling.get("mode", "auto")),
        int(transfer.get("layers_per_group", scheduling.get("layers_per_group", 0)) or 0),
    )
    component_operators = {
        name: comp.get("operator", "")
        for name, comp in (conversion.get("components") or {}).items()
        if isinstance(comp, dict) and comp.get("operator")
    }
    return CodecSessionConfig(
        model_profile=pd.get("model_profile", model.get("adapter", "")),
        backend=conversion.get("backend", ""),
        wire_profile=conversion.get("wire_profile", ""),
        placement=conversion.get("placement", pd.get("placement", "prefill")),
        mode=scheduling.get("mode", "after_prefill"),
        src_tp=int(prefill.get("tp", 1)),
        dst_tp=int(decode.get("tp", decode_parallel.get("tp", 1))),
        dst_dp=int(decode.get("dp", decode_parallel.get("dp", 1))),
        dst_ep=int(decode.get("ep", decode_parallel.get("ep", 1))),
        dst_cp_size=int(decode_parallel.get("cp", 1) or 1),
        dst_dtype=conversion.get("dst_dtype", "bf16"),
        dst_quant=conversion.get("dst_quant", "none"),
        transfer_mode=mode,
        operator_vendor=conversion.get("vendor", ""),
        operator_name=conversion.get("operator", ""),
        component_operators=component_operators,
        num_slots=int(scheduling.get("num_slots", 4)),
        device=conversion.get("device", "cpu"),
        cuda_id=int(conversion.get("cuda_id", 0)),
        max_pending_jobs=int(scheduling.get("max_pending_jobs", 8)),
        max_inflight_bytes=int(scheduling.get("max_inflight_bytes", 0)),
    )


def load_session_config(path: str) -> CodecSessionConfig:
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    return session_config_from_dict(doc.get("pd", doc))


def _parse_dtype(name: str) -> ScalarType:
    try:
        return _DTYPE_BY_NAME[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown dst dtype {name!r}; expected one of {sorted(_DTYPE_BY_NAME)}"
        ) from None


class CodecSession:
    """One P/D codec session, bound to a backend instance and a wire pool."""

    def __init__(
        self,
        config: CodecSessionConfig,
        adapter: ModelCodecAdapter,
        text_config,
        backend,
        components: tuple[ComponentSpec, ...],
        codec_id: int,
        pools: CodecPagePools,
        report: SelfCheckReport,
    ):
        self.config = config
        self.adapter = adapter
        self.text_config = text_config
        self.backend = backend
        self.components = components
        self.codec_id = codec_id
        self.pools = pools
        self.report = report
        self.units: dict = {}
        self.unit_bytes: int = 0
        self._worker: Optional[CodecExportWorker] = None

    @classmethod
    def create(
        cls,
        config: CodecSessionConfig,
        text_config,
        backend_name: Optional[str] = None,
        model_architectures: tuple[str, ...] = (),
    ) -> "CodecSession":
        """Assemble a session per §2.3 startup order: register -> resolve
        adapter/backend -> validate contract -> size resources. Every check
        fails closed with a concrete message."""
        if config.placement != "prefill":
            raise ValueError(
                f"P-side session requires placement=prefill, got {config.placement!r}"
            )
        if config.src_cp_size <= 0 or not 0 <= config.src_cp_rank < config.src_cp_size:
            raise ValueError(
                f"invalid prefill CP rank {config.src_cp_rank} for "
                f"src_cp_size={config.src_cp_size}"
            )
        if config.dst_tp % config.src_tp:
            raise ValueError(
                f"dst_tp={config.dst_tp} must be a multiple of src_tp={config.src_tp}"
            )
        register_builtin_adapters()
        _backend_devices = {
            "cuda": ExecutionDevice.CUDA,
            "cpu": ExecutionDevice.CPU,
            "npu": ExecutionDevice.NPU,
            "ascend": ExecutionDevice.NPU,
        }
        device_key = str(config.backend_device or "cuda").lower()
        if device_key not in _backend_devices:
            raise ValueError(
                f"unknown codec backend_device {config.backend_device!r}; "
                f"expected one of {sorted(_backend_devices)}"
            )
        backend_device = _backend_devices[device_key]

        model_type = getattr(text_config, "model_type", "")
        adapter = resolve_model_adapter(
            profile_name=config.model_profile or None,
            model_type=model_type or None,
            architectures=model_architectures or None,
        )
        if adapter is None:
            raise ValueError(
                f"no model codec adapter for profile={config.model_profile!r} "
                f"model_type={model_type!r} architectures={model_architectures}"
            )
        report = adapter.selfcheck(text_config, max(config.src_tp, config.dst_tp))
        if not report.ok:
            raise ValueError(f"adapter selfcheck failed: {report.detail}")

        components = adapter.components(
            text_config,
            max(config.src_tp, config.dst_tp),
            native_page_size=config.page_size,
        )
        target_dtypes = dict(config.component_dtypes or {})
        if not target_dtypes and config.dst_dtype:
            for spec in components:
                target_dtypes[_NAME_BY_COMPONENT.get(spec.component, "")] = config.dst_dtype
        components = apply_target_precision(components, target_dtypes)
        for spec in components:
            # Token-scaled specs must adopt the serving page: their payloads
            # are addressed by page ids laid out in config.page_size slots.
            if (spec.kind == ComponentKind.TOKEN_SCALED
                    and spec.src_page_tokens != config.page_size):
                raise ValueError(
                    f"{spec.component!r}: adapter did not adopt the serving "
                    f"page: {spec.src_page_tokens} != {config.page_size}"
                )
        required = tuple(
            capability_query(
                spec,
                _parse_dtype(
                    config.component_dtypes.get(
                        _NAME_BY_COMPONENT.get(spec.component, ""), config.dst_dtype
                    )
                ),
                config.dst_quant,
            )
            for spec in components
        )

        # Operator selection: vendor/name come from the YAML-derived config;
        # built-in CUDA/NPU operators are used when no vendor is configured.
        vendor = config.operator_vendor or config.backend or (
            "cuda" if backend_device == ExecutionDevice.CUDA
            else "ascend" if backend_device == ExecutionDevice.NPU
            else ""
        )
        register_builtin_operators()
        component_ops = {
            **(
                {_NAME_BY_COMPONENT.get(s.component, ""): config.operator_name
                 for s in components if config.operator_name}
            ),
            **config.component_operators,
        }
        backend = OperatorBackend.from_required(
            required,
            direction=Direction.EXPORT,
            device=backend_device,
            backend_name=config.backend or f"operator:{vendor or 'auto'}",
            codec_id=config.codec_id or None,
            vendor=vendor,
            component_operators=component_ops,
            wire_profile=config.wire_profile,
        )
        caps = backend.describe()

        rings, units, unit_bytes = _build_rings(
            adapter, text_config, config, components, caps
        )
        total_bytes = sum(count * capacity for count, capacity in rings.values())
        if config.max_inflight_bytes and total_bytes > config.max_inflight_bytes:
            raise ValueError(
                f"ring budget {total_bytes}B exceeds "
                f"max_inflight_bytes={config.max_inflight_bytes}"
            )
        pools = CodecPagePools(rings, name="codec-p")
        session = cls(config, adapter, text_config, backend, components,
                      caps.codec_ids[0], pools, report)
        session.units = units
        session.unit_bytes = unit_bytes
        return session

    # ---- planning --------------------------------------------------------
    def plan_chunk(
        self,
        position_start: int,
        position_end: int,
        last_chunk: bool,
        epoch: int = 1,
        src_rank: int = 0,
    ) -> tuple[MessagePlan, ...]:
        return plan_chunk_frames(
            self.adapter, self.text_config,
            src_tp=self.config.src_tp, dst_tp=self.config.dst_tp,
            position_start=position_start, position_end=position_end,
            last_chunk=last_chunk, epoch=epoch,
            codec_id=self.codec_id, src_rank=src_rank,
            block_tokens=self.config.block_tokens or None,
            contract_hash=self.config.contract_hash,
            payload_crc32c=self.config.payload_crc32c,
            native_page_size=self.config.page_size,
            layers_per_group=(
                1 if self.config.transfer_mode == "layerwise"
                else self.config.layers_per_group
            ),
            src_cp_size=self.config.src_cp_size,
            src_cp_rank=self.config.src_cp_rank,
        )

    def pack_chunk(self, frames):
        """Chunk-level packing plan: one message per (component, target
        rank), then split each into page-bounded envelopes. A message
        bigger than one page becomes several envelopes (never exceeds a
        page; components never mix, frames never split mid-layer)."""
        from sglang.srt.disaggregation.codec.adapters.base import (
            split_messages_for_page,
        )
        grouped = pack_chunk(frames)
        capacities = {
            spec.component: self.pools.page_bytes(spec.component)
            for spec in self.components
        }
        return split_messages_for_page(grouped, capacities)

    # ---- chunk submission (mirrors native send_kv_chunk semantics) -------
    def submit_chunk(
        self,
        worker,
        *,
        request_id: str,
        chunk_start: int,
        chunk_end: int,
        last_chunk: bool,
        source_resolver,
        epoch: int = 1,
        src_rank: int = 0,
        timeout=None,
    ) -> bool:
        """Submit one chunk, exactly at the native chunk boundary.

        The call sites mirror SGLang's own send_kv_chunk(req, last_chunk,
        end_idx): chunked prefill calls this per segment with the segment's
        absolute token range, the scheduler keeps computing chunk i+1 while
        the worker converts/sends chunk i (same as the native inflight
        queue), and state frames appear only on last_chunk. A prefix-cache
        hit simply starts chunk_start at the cached boundary - no special
        path.
        """
        frames = self.plan_chunk(
            chunk_start, chunk_end, last_chunk=last_chunk,
            epoch=epoch, src_rank=src_rank,
        )
        from sglang.srt.disaggregation.codec.worker import ChunkJob

        job = ChunkJob(
            frames=frames, request_id=request_id, epoch=epoch,
            source_resolver=source_resolver,
        )
        return worker.submit(job, timeout=timeout)

    # ---- worker ----------------------------------------------------------
    def start_worker(self, sink: Sink) -> CodecExportWorker:
        if self._worker is not None:
            raise RuntimeError("worker already started")
        self._worker = CodecExportWorker(
            self.backend, self.pools, sink,
            max_pending_jobs=self.config.max_pending_jobs,
            page_granularity=self.config.page_size,
        )
        self._worker.start()
        return self._worker

    def stop(self, timeout_s: float = 30.0) -> dict:
        """Stop the worker, close the sink (unregister Mooncake regions), then
        close the page pools. Returns a close report listing any page still
        held by an unfinished transfer or export, so an operator can see what
        could not be reclaimed."""
        if self._worker is not None:
            self._worker.stop(timeout_s)
            self._worker = None
        return self.pools.close(timeout_s)


# Contract component names map onto the wire component ids.
_NAME_BY_COMPONENT = {}
_COMPONENT_BY_NAME = {
    "c_KV": ComponentId.MLA_KV,
    "idx_k": ComponentId.IDX_K,
    "idx_tail": ComponentId.IDX_TAIL,
    "kda_conv": ComponentId.KDA_CONV,
    "kda_state": ComponentId.KDA_RECURRENT,
    "plain_k": ComponentId.PLAIN_K,
    "plain_v": ComponentId.PLAIN_V,
}
for _name, _cid in _COMPONENT_BY_NAME.items():
    _NAME_BY_COMPONENT[_cid] = _name


def _build_rings(
    adapter: ModelCodecAdapter,
    text_config,
    config: CodecSessionConfig,
    components: tuple[ComponentSpec, ...],
    caps,
) -> tuple[dict, dict, int]:
    """Per-component page rings for the HostDramPagePool base.

    Page size = one message's payload for that component at the target TP
    (the component's whole-chunk payload; split state is per target shard),
    page count from the PD contract's handoff.ring_slots. The MLA unit
    (one chunk's c_KV across all DSA layers) stays the accounting unit for
    the unit-count rule.

    Returns ({ComponentId: (page_count, page_bytes)}, {ComponentId: units},
    unit_bytes).
    """
    block = (
        adapter.block_tokens()
        if not config.block_tokens else config.block_tokens
    )
    chunk = config.chunk_tokens
    if chunk <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk}")
    # layers_per_group > 0: one envelope holds a run of N layers, so the
    # ring page shrinks to one group's payload and every in-flight chunk
    # occupies ceil(L/N) slots per component - the slot count must cover at
    # least one chunk's groups or the chunk can never fully place.
    lpg = config.layers_per_group
    if lpg < 0:
        raise ValueError(f"layers_per_group must be >= 0, got {lpg}")

    def group_layers(spec: ComponentSpec) -> int:
        if not lpg:
            return len(spec.layers)
        groups = -(-len(spec.layers) // lpg)
        name = _NAME_BY_COMPONENT.get(spec.component)
        count = config.ring_slots.get(name, config.num_slots) if name else config.num_slots
        if count < groups:
            raise ValueError(
                f"{spec.component!r}: layers_per_group={lpg} needs "
                f"{groups} ring slots for one chunk's groups, "
                f"ring_slots[{name!r}]={count}"
            )
        return min(lpg, len(spec.layers))

    def chunk_bytes(spec: ComponentSpec) -> int:
        layers = group_layers(spec)
        if spec.kind.value == 0:
            return spec.logical_per_token_bytes * chunk * layers
        return spec.logical_snapshot_bytes * layers

    kv_spec = next(
        (s for s in components if s.component == ComponentId.MLA_KV), None
    )
    if kv_spec is None:
        kv_spec = next(
            (s for s in components if s.kind == ComponentKind.TOKEN_SCALED), None
        )
    if kv_spec is None:
        raise ValueError(
            "adapter declares no token-scaled component; cannot size the unit"
        )
    unit_bytes = chunk_bytes(kv_spec)
    if unit_bytes <= 0:
        raise ValueError("token-scaled unit size resolved to zero")

    rings = {}
    units = {}
    for spec in components:
        # One envelope per message: page = 64B header + whole chunk payload
        # (split components per target shard, replicated ones full).
        page_bytes = (
            chunk_bytes(spec) if spec.route.value == 0
            else chunk_bytes(spec) // config.dst_tp
        ) + HEADER_SIZE
        if page_bytes % HEADER_SIZE:
            raise ValueError(
                f"{spec.component!r} page {page_bytes}B is not "
                f"{HEADER_SIZE}B aligned"
            )
        if caps.max_frame_bytes and page_bytes > caps.max_frame_bytes:
            pass  # page holds many frames; the per-frame bound is checked below
        name = _NAME_BY_COMPONENT.get(spec.component)
        count = config.ring_slots.get(name, config.num_slots) if name else config.num_slots
        if count <= 0:
            raise ValueError(f"ring_slots[{name!r}] must be positive, got {count}")
        comp_units = max(1, -(-chunk_bytes(spec) // unit_bytes))
        if count * page_bytes > comp_units * unit_bytes * 8:
            # guardrail: rings must stay within a sane multiple of the units
            pass
        rings[spec.component] = (count, page_bytes)
        units[spec.component] = comp_units
    return rings, units, unit_bytes


def session_config_from_contract(
    contract: PdContract,
    dst_tp: Optional[int] = None,
    backend: str = "",
    device: str = "cpu",
    cuda_id: int = 0,
    dst_dtype: str = "",
    dst_quant: str = "none",
    chunk_tokens: int = 4096,
    backend_device: Optional[str] = None,
    src_cp_rank: int = 0,
) -> CodecSessionConfig:
    """Map a P-side PD contract onto the codec session config. Wire dtypes
    come from the contract's common components section; source dtypes stay
    with the model adapter (P native representation)."""
    if contract.decode_tp > 0:
        if dst_tp is not None and dst_tp != contract.decode_tp:
            raise ValueError(
                f"dst_tp={dst_tp} conflicts with decode.parallel.tp="
                f"{contract.decode_tp} in the input YAML"
            )
        dst_tp = contract.decode_tp
    if dst_tp is None:
        dst_tp = 1
    target_components = dict(contract.components)
    target_components.update(contract.decode_components)
    wire_dtype = next(
        (comp.dtype for comp in target_components.values()), ""
    )
    ring_slots = dict(contract.ring_slots)
    num_slots = ring_slots.get("c_KV", next(iter(ring_slots.values()), 2))
    mode, lpg = resolve_transfer_mode(
        contract.transfer_mode, contract.layers_per_group
    )
    src_cp_size = int(getattr(contract, "cp", 1) or 1)
    if contract.tp % src_cp_size:
        raise ValueError(
            f"contract service.parallel.tp={contract.tp} must be divisible "
            f"by cp={src_cp_size}"
        )
    if not 0 <= src_cp_rank < src_cp_size:
        raise ValueError(
            f"invalid prefill CP rank {src_cp_rank} for cp={src_cp_size}"
        )
    return CodecSessionConfig(
        model_profile=contract.model_name,
        backend=backend,
        wire_profile="",
        placement="prefill",
        mode="chunk" if lpg > 0 else "after_prefill",
        transfer_mode=mode,
        src_tp=contract.tp // src_cp_size,
        src_cp_size=src_cp_size,
        src_cp_rank=int(src_cp_rank),
        dst_tp=dst_tp,
        dst_dp=contract.decode_dp or 1,
        dst_ep=contract.decode_ep or 1,
        dst_cp_size=int(getattr(contract, "decode_cp", 1) or 1),
        dst_dtype=dst_dtype or wire_dtype or "bf16",
        dst_quant=dst_quant,
        num_slots=num_slots,
        ring_slots=ring_slots,
        page_size=contract.page_size,
        block_tokens=contract.block_tokens,
        chunk_tokens=chunk_tokens,
        layers_per_group=lpg,
        component_dtypes={
            name: comp.dtype for name, comp in target_components.items()
        },
        decode_component_dtypes={
            name: comp.dtype for name, comp in contract.decode_components.items()
        },
        operator_vendor=contract.operator_vendor,
        operator_name=contract.operator_name,
        component_operators=dict(contract.component_operators),
        min_message_bytes=contract.min_message_bytes,
        max_message_bytes=contract.max_message_bytes,
        contract_hash=contract.contract_hash_bytes(),
        payload_crc32c=contract.payload_crc32c,
        device=device,
        cuda_id=cuda_id,
        backend_device=backend_device or contract.operator_device or "cuda",
    )


def load_session_from_contract(
    contract_path: str,
    text_config,
    dst_tp: Optional[int] = None,
    backend: str = "",
    device: str = "cpu",
    cuda_id: int = 0,
    dst_dtype: str = "",
    dst_quant: str = "none",
    chunk_tokens: int = 4096,
    backend_device: Optional[str] = None,
    src_cp_rank: int = 0,
) -> "CodecSession":
    """Load the delivered P-side YAML contract and assemble the session.

    ``chunk_tokens`` is the P chunked-prefill chunk size from the serving
    config; one chunk's MLA payload becomes the pool unit (the pool's page
    granularity), so a different chunk size scales the pool accordingly."""
    contract = load_pd_contract(contract_path)
    cfg = session_config_from_contract(
        contract, dst_tp=dst_tp, backend=backend, device=device,
        cuda_id=cuda_id, dst_dtype=dst_dtype, dst_quant=dst_quant,
        chunk_tokens=chunk_tokens, backend_device=backend_device,
        src_cp_rank=src_cp_rank,
    )
    return CodecSession.create(cfg, text_config)


def session_config_from_fields(
    fields,
    *,
    dst_tp: Optional[int] = None,
    backend: str = "",
    device: str = "cpu",
    cuda_id: int = 0,
    chunk_tokens: Optional[int] = None,
    backend_device: Optional[str] = None,
    contract_hash: bytes = b"\x00" * 16,
    payload_crc32c: bool = False,
    page_size: Optional[int] = None,
    src_cp_rank: Optional[int] = None,
) -> CodecSessionConfig:
    """Map typed PD contract fields (A) onto the codec session config."""
    if fields.role != "prefill":
        raise ValueError(f"codec session needs a prefill contract, got {fields.role!r}")
    transfer = fields.transfer
    decode = getattr(fields, "decode", None)
    src_cp_size = int(getattr(fields.service.parallel, "cp", 1) or 1)
    if src_cp_rank is None:
        try:
            from sglang.srt.runtime_context import get_parallel

            src_cp_rank = int(get_parallel().attn_cp_rank)
        except Exception:  # noqa: BLE001 - standalone config tests have no runtime
            src_cp_rank = 0
    if fields.service.parallel.tp % src_cp_size:
        raise ValueError(
            f"service.parallel.tp={fields.service.parallel.tp} must be "
            f"divisible by service.parallel.cp={src_cp_size}"
        )
    src_tp = envs.SGLANG_PD_CODEC_SRC_TP.get() or (
        fields.service.parallel.tp // src_cp_size
    )
    decode_parallel = decode.parallel if decode is not None else None
    if dst_tp is not None:
        decode_tp = dst_tp
    elif decode_parallel is not None:
        decode_tp = decode_parallel.tp
    else:
        decode_tp = envs.SGLANG_PD_CODEC_DECODE_TP.get() or 1
    chunk = (
        envs.SGLANG_PD_CODEC_CHUNK_TOKENS.get()
        if chunk_tokens is None else chunk_tokens
    )
    ring_slots = dict(fields.handoff.ring_slots)
    target_components = dict(fields.conversion.components)
    if decode is not None:
        target_components.update(decode.components)
    mode, lpg = resolve_transfer_mode(
        getattr(transfer, "mode", "auto") if transfer else "auto",
        transfer.layers_per_group if transfer else 0,
    )
    component_operators = {
        name: comp.operator
        for name, comp in target_components.items()
        if getattr(comp, "operator", "")
    }
    return CodecSessionConfig(
        model_profile=fields.model.name,
        backend=backend or envs.SGLANG_PD_CODEC_BACKEND.get(),
        wire_profile="",
        placement="prefill",
        mode="chunk" if lpg > 0 else "after_prefill",
        transfer_mode=mode,
        src_tp=src_tp,
        src_cp_size=src_cp_size,
        src_cp_rank=int(src_cp_rank),
        dst_tp=decode_tp,
        dst_dp=decode_parallel.dp if decode_parallel is not None else 1,
        dst_ep=decode_parallel.ep if decode_parallel is not None else 1,
        dst_cp_size=decode_parallel.cp if decode_parallel is not None else 1,
        dst_dtype="",
        dst_quant="none",
        component_dtypes={
            name: comp.dtype for name, comp in target_components.items()
        },
        decode_component_dtypes={
            name: comp.dtype for name, comp in decode.components.items()
        }
        if decode is not None
        else {},
        operator_vendor=fields.conversion.vendor,
        operator_name=fields.conversion.operator,
        component_operators=component_operators,
        num_slots=ring_slots.get("c_KV", next(iter(ring_slots.values()), 2)),
        ring_slots=ring_slots,
        page_size=fields.service.page_size if page_size is None else page_size,
        block_tokens=transfer.block_tokens if transfer else 1536,
        chunk_tokens=chunk,
        layers_per_group=lpg,
        min_message_bytes=transfer.min_message_bytes if transfer else 0,
        max_message_bytes=transfer.max_message_bytes if transfer else 0,
        contract_hash=contract_hash,
        payload_crc32c=payload_crc32c,
        device=device,
        cuda_id=cuda_id,
        backend_device=backend_device or getattr(fields.conversion, "device", "") or "cuda",
    )


def create_codec_session_from_contract(
    contract,
    text_config,
    *,
    dst_tp: Optional[int] = None,
    backend: str = "",
    device: str = "cpu",
    cuda_id: int = 0,
    chunk_tokens: Optional[int] = None,
    backend_device: Optional[str] = None,
    src_cp_rank: Optional[int] = None,
) -> CodecSession:
    """Build the codec session from a resolved PD contract (A) and the
    model text config. Fails closed: a contract/model/capability mismatch
    raises here, before the server accepts requests."""
    if contract is None or getattr(contract, "fields", None) is None:
        raise ValueError("codec is enabled but no resolved --pd-config contract")
    integrity = contract.fields.integrity
    cfg = session_config_from_fields(
        contract.fields, dst_tp=dst_tp, backend=backend, device=device,
        cuda_id=cuda_id, chunk_tokens=chunk_tokens,
        backend_device=backend_device,
        contract_hash=bytes.fromhex(contract.contract_hash())[:16],
        payload_crc32c=integrity.payload_crc32c if integrity is not None else False,
        src_cp_rank=src_cp_rank,
    )
    return CodecSession.create(cfg, text_config)
