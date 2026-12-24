#!/usr/bin/env python3
"""Self-contained CPU tests for the heterogeneous PD codec framework."""
import tempfile
import unittest

import yaml

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

from sglang.srt.disaggregation.codec.adapters import plan_chunk_frames
from sglang.srt.disaggregation.codec.adapters.base import apply_target_precision
from sglang.srt.disaggregation.codec.adapters.qwen3 import Qwen3Adapter
from sglang.srt.disaggregation.codec.config import (
    DeploymentError, load_codec_config, resolve_transfer_mode,
)
from sglang.srt.disaggregation.codec.contract import load_pd_contract
from sglang.srt.disaggregation.codec.operators import (
    ConversionOperator, OperatorBackend, OperatorCaps, OperatorQuery,
    register_builtin_operators, register_operator, reset_operator_registry_for_tests,
    resolve_operator,
)
from sglang.srt.disaggregation.codec.pack import FLAG_LAST, pack_envelope
from sglang.srt.disaggregation.codec.receiver import (
    BufferImportTarget, CodecImportSession, EnvelopeError, decode_envelope,
)
from sglang.srt.disaggregation.codec.session import CodecSession, CodecSessionConfig
from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor, CapabilityQuery, CodecHandle, ComponentId, Direction,
    ExecutionDevice, ImportBuffer, ScalarType, SelfCheckReport, ShardRoute,
)

TEXT_CONFIG = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 8}
CONTRACT_DOC = {
    "schema_version": "1.0", "role": "prefill", "model": {"name": "tiny"},
    "service": {"parallel": {"dp": 1, "tp": 1, "ep": 1}, "page_size": 2,
                "kv_cache_dtype": "bf16"},
    "handoff": {"ring_slots": {"plain_k": 8, "plain_v": 8}},
    "transfer": {"block_tokens": 8, "layers_per_group": 0, "min_message_bytes": 1,
                 "max_message_bytes": 1024 * 1024, "mix_components": False,
                 "mode": "layerwise"},
    "integrity": {"payload_crc32c": True},
    "decode": {"parallel": {"dp": 2, "tp": 4, "ep": 4}, "page_size": 4,
               "kv_cache_dtype": "bf16",
               "components": {"plain_k": {"dtype": "fp16"}, "plain_v": {"dtype": "bf16"}}},
    "conversion": {"is_converter": True, "vendor": "test_vendor",
                   "operator": "test_op",
                   "components": {"plain_k": {"dtype": "fp16", "axis": "token-major",
                                              "operator": "k_op"},
                                  "plain_v": {"dtype": "bf16", "axis": "token-major"}}},
}


def _write(doc):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(doc, f)
    f.close()
    return f.name


def t_yaml():
    path = _write(CONTRACT_DOC)
    c = load_pd_contract(path)
    assert (c.decode_dp, c.decode_tp, c.decode_ep) == (2, 4, 4)
    assert c.decode_components["plain_k"].dtype == "fp16"
    assert c.transfer_mode == "layerwise" and c.operator_vendor == "test_vendor"
    assert c.component_operators["plain_k"] == "k_op"
    cfg = load_codec_config(path)
    assert cfg.decode_parallel.tp == 4 and cfg.decode_parallel.dp == 2
    assert cfg.components["plain_k"].dtype == "fp16"
    assert cfg.transfer_mode == "layerwise" and cfg.layers_per_group == 1
    # standalone decode YAML
    dec = _write({
        "schema_version": "1.0", "role": "decode", "model": {"name": "d"},
        "service": {"parallel": {"dp": 1, "tp": 8, "ep": 8}, "page_size": 16,
                    "kv_cache_dtype": "fp8_e4m3"},
        "conversion": {"is_converter": True, "components": {
            "c_KV": {"dtype": "bf16", "axis": "token-major"},
            "kda_state": {"dtype": "fp32", "axis": "head-major"}}},
    })
    dcfg = load_codec_config(dec)
    assert dcfg.decode_parallel.tp == 8 and dcfg.components["kda_state"].dtype == "fp32"


def t_modes():
    assert resolve_transfer_mode("layer", 0) == ("layerwise", 1)
    assert resolve_transfer_mode("auto", 4) == ("chunk", 4)
    for args in (("chunk", 0), ("bogus", 0)):
        try:
            resolve_transfer_mode(*args)
        except DeploymentError:
            pass
        else:
            raise AssertionError(args)


def t_precision():
    adapter = Qwen3Adapter()
    specs = adapter.components(TEXT_CONFIG, 1, native_page_size=2)
    out = apply_target_precision(specs, {"plain_k": "fp32", "plain_v": "bf16"})
    k = next(s for s in out if s.component == ComponentId.PLAIN_K)
    v = next(s for s in out if s.component == ComponentId.PLAIN_V)
    assert k.logical_per_token_bytes == 2 * 8 * 4
    assert v.logical_per_token_bytes == 2 * 8 * 2


def t_layerwise():
    msgs = plan_chunk_frames(
        Qwen3Adapter(), TEXT_CONFIG, src_tp=1, dst_tp=1, position_start=0,
        position_end=8, last_chunk=True, epoch=1, codec_id=7, block_tokens=8,
        contract_hash=b"\x22" * 16, native_page_size=2, layers_per_group=1,
    )
    assert len(msgs) == 8
    assert all(m.descriptor.layer_count == 1 for m in msgs)
    assert sorted(int(m.descriptor.layer_id) for m in msgs
                  if m.descriptor.component == ComponentId.PLAIN_K) == [0, 1, 2, 3]
    assert all(m.flags & FLAG_LAST for m in msgs)


class _XorOp(ConversionOperator):
    def __init__(
        self, component=ComponentId.PLAIN_K, name="xor_op",
        vendor="test_vendor", device=ExecutionDevice.CPU,
    ):
        self._component, self._name = component, name
        self._vendor, self._device = vendor, device

    def describe(self):
        return OperatorCaps(
            name=self._name, vendor=self._vendor, component=self._component,
            directions=[Direction.EXPORT, Direction.IMPORT],
            devices=[self._device], src=ScalarType.BF16,
            dst=ScalarType.BF16, routes=[ShardRoute.REPLICATE],
        )

    def export_async(self, src, plan, payload_view, dependency=None):
        h = CodecHandle("xor-export")
        try:
            data = bytes(src) if not isinstance(src, (bytes, bytearray, memoryview)) else src
            n = min(len(data), int(plan.payload_bytes))
            payload_view[:n] = bytes(b ^ 0x5A for b in data[:n])
            h.set_done(payload_bytes=n)
        except Exception as exc:  # noqa: BLE001
            h.set_done(error=exc)
        return h

    def import_async(self, payload, plan, dst_view, dependency=None):
        h = CodecHandle("xor-import")
        try:
            n = int(plan.payload_bytes)
            out = bytes(b ^ 0x5A for b in bytes(payload[:n]))
            if hasattr(dst_view, "write"):
                dst_view.write(out)
            else:
                dst_view[:n] = out
            h.set_done(payload_bytes=n)
        except Exception as exc:  # noqa: BLE001
            h.set_done(error=exc)
        return h

    def selfcheck(self):
        return SelfCheckReport(ok=True, detail="xor")


def _register_test_vendor():
    reset_operator_registry_for_tests()
    register_builtin_operators()
    register_operator(_XorOp(ComponentId.PLAIN_K, "xor_op"), replace=True)
    register_operator(_XorOp(ComponentId.PLAIN_V, "xor_op"), replace=True)


def t_operator_registry():
    _register_test_vendor()
    q = OperatorQuery(
        component=ComponentId.PLAIN_K, src=ScalarType.BF16, dst=ScalarType.BF16,
        direction=Direction.EXPORT, device=ExecutionDevice.CPU,
        vendor="test_vendor", name="xor_op",
    )
    assert isinstance(resolve_operator(q), _XorOp)
    try:
        resolve_operator(OperatorQuery(
            component=ComponentId.PLAIN_K, src=ScalarType.BF16,
            dst=ScalarType.BF16, direction=Direction.EXPORT,
            device=ExecutionDevice.CPU, vendor="test_vendor", name="missing",
        ))
    except KeyError:
        pass
    else:
        raise AssertionError("missing operator accepted")


def _required():
    return tuple(CapabilityQuery(
        component=comp, src=ScalarType.BF16, dst=ScalarType.BF16,
        route=ShardRoute.REPLICATE,
    ) for comp in (ComponentId.PLAIN_K, ComponentId.PLAIN_V))


def t_roundtrip_and_receive():
    _register_test_vendor()
    exp = OperatorBackend.from_required(
        _required(), direction=Direction.EXPORT, device=ExecutionDevice.CPU,
        backend_name="test_export", vendor="test_vendor",
    )
    imp = OperatorBackend.from_required(
        _required(), direction=Direction.IMPORT, device=ExecutionDevice.CPU,
        backend_name="test_import", vendor="test_vendor",
    )
    cfg = CodecSessionConfig(
        model_profile="qwen3", page_size=2, block_tokens=8,
        transfer_mode="layerwise", layers_per_group=1,
        component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        decode_component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        dst_tp=1, src_tp=1,
    )
    msgs = plan_chunk_frames(
        Qwen3Adapter(), TEXT_CONFIG, src_tp=1, dst_tp=1, position_start=0,
        position_end=8, last_chunk=True, epoch=1, codec_id=7, block_tokens=8,
        native_page_size=2, layers_per_group=1,
    )
    envelopes, sources = [], {}
    for m in msgs:
        n = m.payload_bytes
        src = bytes((i * 3 + m.descriptor.layer_id) % 251 for i in range(n))
        sources[(int(m.descriptor.layer_id), int(m.descriptor.component))] = src
        spec = type("S", (), {"bytes": n, "page_granularity": 2})()
        plan = exp.plan_export(spec, m.descriptor, None)
        payload = bytearray(n)
        h = exp.export_async(src, plan, memoryview(payload), None)
        assert h.wait(5) and h.error() is None, h.error()
        envelopes.append(pack_envelope(m.descriptor, bytes(payload), flags=m.flags))
    target = BufferImportTarget()
    layers, completed = [], []
    session = CodecImportSession(
        cfg, imp, target,
        expected_layers={ComponentId.PLAIN_K: (0, 1, 2, 3),
                         ComponentId.PLAIN_V: (0, 1, 2, 3)},
        on_layer=lambda d: layers.append((int(d.component), int(d.layer_id))),
        on_complete=lambda rid: completed.append(rid),
    )
    for env in reversed(envelopes):
        assert session.accept_envelope(env)
    assert len(layers) == 8 and completed == [0]
    assert session.received_layers(0, ComponentId.PLAIN_K) == {0, 1, 2, 3}
    for m in msgs:
        key = BufferImportTarget.key(m.descriptor)
        assert bytes(target.buffers[key]) == sources[
            (int(m.descriptor.layer_id), int(m.descriptor.component))
        ]
    # tampered payload / contract hash rejected
    env = bytearray(envelopes[0])
    env[-1] ^= 0xFF
    try:
        decode_envelope(env, expected_contract_hash=b"\x33" * 16)
    except EnvelopeError:
        pass
    except ValueError:
        pass
    else:
        raise AssertionError("tampered payload accepted")
    try:
        decode_envelope(envelopes[0], expected_contract_hash=b"\x44" * 16)
    except EnvelopeError:
        pass
    else:
        raise AssertionError("contract mismatch accepted")


def t_session_backend():
    _register_test_vendor()
    cfg = CodecSessionConfig(
        model_profile="qwen3", backend_device="cpu", device="cpu",
        page_size=2, block_tokens=8, chunk_tokens=8, layers_per_group=1,
        transfer_mode="layerwise", ring_slots={"plain_k": 8, "plain_v": 8},
        num_slots=8, component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        decode_component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        operator_vendor="test_vendor", operator_name="xor_op",
        src_tp=1, dst_tp=1,
    )
    session = CodecSession.create(cfg, TEXT_CONFIG)
    assert isinstance(session.backend, OperatorBackend)
    msgs = session.plan_chunk(0, 8, last_chunk=True, epoch=1, src_rank=0)
    assert len(msgs) == 8 and len(session.pack_chunk(msgs)) == 8
    assert all(m.descriptor.layer_count == 1 for m in session.pack_chunk(msgs))


def t_receive_from_yaml():
    _register_test_vendor()
    doc = {
        "schema_version": "1.0", "role": "decode", "model": {"name": "tiny"},
        "service": {"parallel": {"dp": 1, "tp": 1, "ep": 1}, "page_size": 2,
                    "kv_cache_dtype": "bf16"},
        "transfer": {"block_tokens": 8, "layers_per_group": 1,
                     "mode": "layerwise", "min_message_bytes": 1,
                     "max_message_bytes": 1024 * 1024, "mix_components": False},
        "conversion": {"is_converter": True, "vendor": "test_vendor",
                       "components": {
                           "plain_k": {"dtype": "bf16", "axis": "token-major"},
                           "plain_v": {"dtype": "bf16", "axis": "token-major"}}},
    }
    target = BufferImportTarget()
    session = CodecImportSession.from_yaml(
        _write(doc), Qwen3Adapter(), TEXT_CONFIG, target,
        device=ExecutionDevice.CPU,
    )
    assert isinstance(session.backend, OperatorBackend)
    desc = BlockDescriptor(
        layer_id=1, component=ComponentId.PLAIN_K, position_start=0,
        position_end=8, valid_len=8, epoch=1, codec_id=7, page_tokens=8,
        page_first=0, n_pages=1,
    )
    env = pack_envelope(desc, bytes(b ^ 0x5A for b in bytes(range(16))),
                        flags=FLAG_LAST)
    assert session.accept_envelope(env)
    assert session.received_layers(0, ComponentId.PLAIN_K) == {1}
    assert bytes(target.buffers[BufferImportTarget.key(desc)]) == bytes(range(16))


def t_vendor_hardware_operator():
    """A hardware vendor registers operators for its device through the
    registry and YAML `conversion.vendor` / `conversion.device` selects them."""
    reset_operator_registry_for_tests()
    register_builtin_operators()
    for comp in (ComponentId.PLAIN_K, ComponentId.PLAIN_V):
        register_operator(
            _XorOp(comp, "npu_xor", vendor="ascend", device=ExecutionDevice.NPU),
            replace=True,
        )
    q = OperatorQuery(
        component=ComponentId.PLAIN_K, src=ScalarType.BF16,
        dst=ScalarType.BF16, direction=Direction.EXPORT,
        device=ExecutionDevice.NPU, vendor="ascend", name="npu_xor",
    )
    assert resolve_operator(q).describe().vendor == "ascend"
    doc = {
        "schema_version": "1.0", "role": "decode", "model": {"name": "tiny"},
        "service": {"parallel": {"dp": 1, "tp": 1, "ep": 1}, "page_size": 2,
                    "kv_cache_dtype": "bf16"},
        "transfer": {"block_tokens": 8, "layers_per_group": 1,
                     "mode": "layerwise", "min_message_bytes": 1,
                     "max_message_bytes": 1024 * 1024, "mix_components": False},
        "conversion": {"is_converter": True, "vendor": "ascend",
                       "device": "npu",
                       "components": {
                           "plain_k": {"dtype": "bf16", "axis": "token-major"},
                           "plain_v": {"dtype": "bf16", "axis": "token-major"}}},
    }
    cfg = load_codec_config(_write(doc))
    assert cfg.operator_vendor == "ascend" and cfg.operator_device == "npu"
    session = CodecImportSession.from_yaml(
        _write(doc), Qwen3Adapter(), TEXT_CONFIG, BufferImportTarget()
    )
    assert isinstance(session.backend, OperatorBackend)
    assert session.backend.describe().backend_name

def t_layer_groups():
    """transfer.layers_per_group groups consecutive layers into one envelope."""
    from sglang.srt.disaggregation.codec.adapters import plan_chunk_frames
    from sglang.srt.disaggregation.codec.adapters.qwen3 import Qwen3Adapter
    from sglang.srt.disaggregation.codec.session import CodecSessionConfig, _build_rings
    import types

    cfg = {"num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128}
    msgs4 = plan_chunk_frames(
        Qwen3Adapter(), cfg, src_tp=1, dst_tp=1, position_start=0,
        position_end=1536, last_chunk=False, epoch=1, codec_id=7,
        block_tokens=1536, native_page_size=16, layers_per_group=4,
    )
    assert len(msgs4) == 14
    ks = [m for m in msgs4 if m.descriptor.component == ComponentId.PLAIN_K]
    assert [(int(m.descriptor.layer_id), int(m.descriptor.layer_count)) for m in ks] == [
        (i, 4) for i in range(0, 28, 4)
    ]
    cfg5 = CodecSessionConfig(
        model_profile="qwen3", chunk_tokens=1536, block_tokens=1536,
        ring_slots={"plain_k": 16, "plain_v": 16}, layers_per_group=4,
    )
    rings, _, _ = _build_rings(
        Qwen3Adapter(), cfg, cfg5, Qwen3Adapter().components(cfg, 1),
        types.SimpleNamespace(max_frame_bytes=0),
    )
    assert rings[ComponentId.PLAIN_K][0] == 16


class TestCodecFramework(unittest.TestCase):
    def test_yaml_config(self):
        t_yaml()

    def test_transfer_modes(self):
        t_modes()

    def test_adapter_precision(self):
        t_precision()

    def test_layerwise_planning(self):
        t_layerwise()

    def test_layer_groups(self):
        t_layer_groups()

    def test_operator_registry(self):
        t_operator_registry()

    def test_send_receive_roundtrip(self):
        t_roundtrip_and_receive()

    def test_session_operator_backend(self):
        t_session_backend()

    def test_receive_session_from_yaml(self):
        t_receive_from_yaml()

    def test_hardware_vendor_operator(self):
        t_vendor_hardware_operator()


if __name__ == "__main__":
    unittest.main()
