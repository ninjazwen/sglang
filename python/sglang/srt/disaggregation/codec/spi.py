"""Heterogeneous PD codec SPI: wire descriptors and backend protocol.

Vendors register conversion operators (see ``codec.operators``); the
framework composes them into a backend for a session. Export/import run off
the caller's compute stream; function return never means completion.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Optional

import msgspec
import torch

RAW_CODEC_ID = 0


class Direction(IntEnum):
    EXPORT = 0  # native (P, H200) -> wire
    IMPORT = 1  # wire -> native (D, TX82)


class ExecutionDevice(IntEnum):
    CPU = 0
    CUDA = 1
    NPU = 2  # Ascend and other NPU backends


class ShardRoute(IntEnum):
    """How a component's payload reaches the target TP ranks."""

    REPLICATE = 0
    SPLIT = 1


class ScalarType(IntEnum):
    """Element type of a component's payload on one side of the wire."""

    FP32 = 0
    FP16 = 1
    BF16 = 2
    FP8_E4M3 = 3
    FP8_E5M2 = 4
    INT8 = 5


class ComponentId(IntEnum):
    """What the D model reads at its first decode step; the handoff set is
    registered per model adapter, never inferred. OPAQUE marks state blobs
    (no valid token range semantics). The numeric ids travel in the wire
    header's component field, so they are part of the P/D contract: the
    values below are the D-side table (2026-12-02 protocol freeze)."""

    MLA_KV = 0      # contract name c_KV
    IDX_K = 1
    IDX_TAIL = 2
    KDA_CONV = 3
    KDA_RECURRENT = 4  # contract name kda_state
    PLAIN_K = 5     # contract name plain_k (standard GQA attention K)
    PLAIN_V = 6     # contract name plain_v (standard GQA attention V)
    OPAQUE = 255


# Wire comp_family field, per the D receiver's table (hetero_pd_e2e_transfer
# frame_bytes): 0 = c_KV/idx_k, 1 = idx_tail/kda_conv/kda_state. The indexer
# tail travels as STATE even though it rides on DSA layers.
_KV_FAMILY_COMPONENTS = frozenset((
    ComponentId.MLA_KV,
    ComponentId.IDX_K,
    ComponentId.PLAIN_K,
    ComponentId.PLAIN_V,
))


def component_family(component: ComponentId) -> int:
    """Wire comp_family for one component id."""
    return 0 if component in _KV_FAMILY_COMPONENTS else 1


# Wire dst_rank for replicated components: the receiver uses dst_rank as its
# ring selector and 0xFF means "replicated, ring 0" (hetero_pd reference).
REPLICATED_DST_RANK = 0xFF


class BlockDescriptor(msgspec.Struct):
    """One wire block. Travels to D via the metadata sideband (T5); positions
    are absolute token coordinates, not page-local rows. The header-only
    fields carry the PDW2 wire context: contract hash, staging seq,
    request id, source/target ranks, and the wire page granularity used to
    derive page_first/n_pages."""

    layer_id: int
    component: ComponentId
    position_start: int
    position_end: int
    valid_len: int
    epoch: int
    codec_id: int
    contract_hash: bytes = b"\x00" * 16
    seq: int = 0
    request_id: int = 0
    src_rank: int = 0
    dst_rank: int = 0
    page_tokens: int = 1536
    # Message-level overrides stamped by the planner (D receiver semantics):
    # a chunk-local page_first (D restarts page numbering per chunk) with a
    # span-derived n_pages. -1 = derive from the absolute coordinates.
    page_first: int = -1
    n_pages: int = -1
    # Number of consecutive layers this block carries (1 for a single layer;
    # 0 is only used by LAYER_ALL's chunk-scope envelope).
    layer_count: int = 1


class BlockPlan(msgspec.Struct):
    block: BlockDescriptor
    # logical head -> target TP rank shards (P TP4 -> D TP8 remap)
    dst_rank_shards: list[int]
    payload_bytes: int


class ExportPlan(msgspec.Struct):
    blocks: list[BlockPlan]
    scratch_bytes: int
    # negotiated at bootstrap; DSA models run page_size=256 on 0.5.23
    page_granularity: int
    # upper bound the export may produce; the framework sizes staging before
    # the backend runs, and checks the reported actual bytes after completion
    payload_bytes_upper: int = 0


class DTypePair(msgspec.Struct):
    """One supported conversion for one component: src type/format -> dst
    type/format. quant_* names the quantization scheme applied on that side
    ("none" for unquantized); the vocabulary is advisory until the protocol
    task freezes it, so unknown strings never silently match."""

    src: ScalarType
    dst: ScalarType
    quant_src: str = "none"
    quant_dst: str = "none"


class ComponentCaps(msgspec.Struct):
    """What a backend can do for one component."""

    component: ComponentId
    conversions: list[DTypePair]
    routes: list[ShardRoute]


class CodecCaps(msgspec.Struct):
    backend_name: str
    direction: Direction
    device: ExecutionDevice
    codec_ids: list[int]
    # Wire profiles this backend implements (per-component RepresentationSpec
    # sets). Empty means the backend does not constrain the profile; a
    # configured wire_profile must otherwise be listed.
    wire_profiles: list[str] = msgspec.field(default_factory=list)
    # Per-component conversion matrix; a component absent here is not
    # supported at all by this backend.
    components: list[ComponentCaps] = msgspec.field(default_factory=list)
    # Largest payload this backend produces/consumes in one frame.
    max_frame_bytes: int = 0


class CapabilityQuery(msgspec.Struct):
    """A requirement the D side (or the session contract) places on a
    backend: component, conversion and shard route."""

    component: ComponentId
    src: ScalarType
    dst: ScalarType
    quant_src: str = "none"
    quant_dst: str = "none"
    route: ShardRoute = ShardRoute.REPLICATE


def backend_name_from_config(
    model_profile: str = "",
    backend_name: str = "",
    wire_profile: str = "",
    device: ExecutionDevice = ExecutionDevice.CPU,
    rank: int = 0,
    tp_size: int = 1,
) -> WorkerContext:
    """Build the WorkerContext from the startup YAML's pd.* keys."""
    return WorkerContext(
        device=device, rank=rank, tp_size=tp_size,
        model_profile=model_profile, wire_profile=wire_profile,
        backend_name=backend_name,
    )


def builtin_component_caps() -> list[ComponentCaps]:
    """Capability matrix for byte-level pass-through backends (RAW_V0,
    TEST_CODEC_V0): identity conversions for every component, both shard
    routes. Real conversion backends declare their own matrices."""
    identity = {
        ComponentId.MLA_KV: ScalarType.BF16,
        ComponentId.IDX_K: ScalarType.BF16,
        ComponentId.IDX_TAIL: ScalarType.BF16,
        ComponentId.KDA_CONV: ScalarType.BF16,
        ComponentId.KDA_RECURRENT: ScalarType.FP32,
        ComponentId.PLAIN_K: ScalarType.BF16,
        ComponentId.PLAIN_V: ScalarType.BF16,
    }
    return [
        ComponentCaps(
            component=component,
            conversions=[DTypePair(src=dtype, dst=dtype)],
            routes=[ShardRoute.REPLICATE, ShardRoute.SPLIT],
        )
        for component, dtype in identity.items()
    ]


class SelfCheckReport(msgspec.Struct):
    ok: bool
    detail: str


class CodecHandle:
    """Completion token for one async export/import. Backends complete off the
    caller's stream; poll via done(), block via wait(). Function return of
    export_async/import_async never means done."""

    def __init__(self, desc: str):
        self._desc = desc
        import threading

        self._event = threading.Event()
        self._lock = threading.Lock()
        self._error: Optional[BaseException] = None
        self._cancelled = False
        # Actual bytes the backend produced (export) or consumed (import);
        # report it in set_done so the framework can check it against the
        # plan's payload_bytes_upper and the header's declared length.
        self.payload_bytes: Optional[int] = None

    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout)

    def set_done(
        self,
        error: Optional[BaseException] = None,
        payload_bytes: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._error = error
            self.payload_bytes = payload_bytes
        self._event.set()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True

    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def error(self) -> Optional[BaseException]:
        return self._error


class ImportBuffer:
    """Receive-side unit passed to ``CodecBackend.import_async``.

    ``payload`` is the wire payload view (header stripped); ``dst`` is the
    destination view or target object resolved by the receiver's
    ``ImportTarget``. Existing backends that ignore ``dst`` keep receiving a
    plain payload view when the caller passes one directly.
    """

    __slots__ = ("payload", "dst", "descriptor")

    def __init__(self, payload, dst=None, descriptor: Optional[BlockDescriptor] = None):
        self.payload = payload
        self.dst = dst
        self.descriptor = descriptor


class CodecBackend(ABC):
    """One implementation for one (codec_id, direction, device)."""

    @abstractmethod
    def describe(self) -> CodecCaps: ...

    @abstractmethod
    def codec_ids(self) -> set[int]: ...

    @abstractmethod
    def supports(self, spec, direction: Direction, device: ExecutionDevice) -> bool: ...

    @abstractmethod
    def plan_export(
        self, src_spec, descriptor: BlockDescriptor, target_caps
    ) -> ExportPlan: ...

    @abstractmethod
    def export_async(
        self, src, plan: ExportPlan, payload_view, dependency: Optional[torch.cuda.Event]
    ) -> CodecHandle: ...

    def plan_import(
        self, descriptor: BlockDescriptor, payload_bytes: int
    ) -> ExportPlan:
        """Plan a receive-side import. Default matches the wire payload size."""
        return ExportPlan(
            blocks=[
                BlockPlan(
                    block=descriptor,
                    dst_rank_shards=[],
                    payload_bytes=int(payload_bytes),
                )
            ],
            scratch_bytes=0,
            page_granularity=max(1, int(descriptor.page_tokens or 1)),
            payload_bytes_upper=int(payload_bytes),
        )

    @abstractmethod
    def import_async(
        self, block, descriptor: BlockDescriptor, plan: ExportPlan,
        dependency,
    ) -> CodecHandle: ...

    @abstractmethod
    def cancel(self, handle: CodecHandle) -> None: ...

    @abstractmethod
    def selfcheck(self) -> SelfCheckReport: ...

