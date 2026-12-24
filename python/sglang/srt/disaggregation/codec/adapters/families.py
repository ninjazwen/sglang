"""Model adapters for the common DeepSeek / Kimi / MiniMax / dense GQA
families. Geometry comes from each model's HuggingFace text config; target
precision is applied later from the PD contract YAML."""

from __future__ import annotations

from typing import Optional

from sglang.srt.disaggregation.codec.adapters.base import (
    ComponentKind,
    ComponentSpec,
    ModelCodecAdapter,
    ShardRoute,
)
from sglang.srt.disaggregation.codec.pack import FLAG_OPAQUE
from sglang.srt.disaggregation.codec.spi import (
    ComponentId,
    ScalarType,
    SelfCheckReport,
)

DEFAULT_BLOCK_TOKENS = 1536
_WIDTH = {
    ScalarType.BF16: 2,
    ScalarType.FP16: 2,
    ScalarType.FP32: 4,
    ScalarType.FP8_E4M3: 1,
    ScalarType.FP8_E5M2: 1,
    ScalarType.INT8: 1,
}


def cfg_get(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def source_dtype_and_quant(cfg):
    raw = str(cfg_get(cfg, "kv_cache_dtype", "") or "").lower()
    if raw.startswith("fp8"):
        if "e5m2" in raw:
            return ScalarType.FP8_E5M2, "fp8"
        return ScalarType.FP8_E4M3, "blockwise_e4m3_128x128"
    return ScalarType.BF16, "none"


def full_and_linear_layers(cfg) -> tuple[list[int], list[int]]:
    """Return (full-attention layer ids, linear-attention layer ids)."""
    num_layers = int(cfg_get(cfg, "num_hidden_layers"))
    linear_cfg = cfg_get(cfg, "linear_attn_config")
    if isinstance(linear_cfg, dict):
        linear = sorted(int(x) for x in (linear_cfg.get("kda_layers") or []))
        full = linear_cfg.get("full_attn_layers")
        full = sorted(int(x) for x in full) if full is not None else [
            i for i in range(num_layers) if i not in set(linear)
        ]
        if linear:
            return full, linear
    layer_types = cfg_get(cfg, "layer_types") or []
    if layer_types:
        linear, full = [], []
        for i in range(num_layers):
            kind = str(layer_types[i] if i < len(layer_types) else "full_attention")
            (linear if "linear" in kind else full).append(i)
        return full, linear
    return list(range(num_layers)), []


def _token_spec(name, layers, route, elements, page, src_dtype=ScalarType.BF16,
                quant="none", depends_on=(), flags=0):
    return ComponentSpec(
        component=name,
        kind=ComponentKind.TOKEN_SCALED,
        layers=tuple(layers),
        route=route,
        src_dtype=src_dtype,
        src_quant=quant,
        logical_per_token_bytes=elements * _WIDTH[src_dtype],
        logical_elements_per_token=elements,
        valid_range_rule="valid_len_tail_crop",
        snapshot_boundary="per_block",
        depends_on=depends_on,
        src_page_tokens=page,
        frame_flags=flags,
    )


def _snapshot_spec(name, layers, route, elements, src_dtype=ScalarType.BF16,
                   depends_on=()):
    return ComponentSpec(
        component=name,
        kind=ComponentKind.SNAPSHOT,
        layers=tuple(layers),
        route=route,
        src_dtype=src_dtype,
        src_quant="none",
        logical_snapshot_bytes=elements * _WIDTH[src_dtype],
        logical_snapshot_elements=elements,
        valid_range_rule="whole_snapshot",
        snapshot_boundary="final_chunk",
        depends_on=depends_on,
        frame_flags=FLAG_OPAQUE,
    )


def _index_geometry(cfg) -> tuple[int, int]:
    dsa = cfg_get(cfg, "dsa_config")
    head_dim = cfg_get(cfg, "index_head_dim")
    if head_dim is None and isinstance(dsa, dict):
        head_dim = dsa.get("index_head_dim")
    if head_dim is None:
        sparse = cfg_get(cfg, "sparse_attention_config")
        if isinstance(sparse, dict):
            head_dim = sparse.get("sparse_index_dim")
    if head_dim is None:
        return 0, 1
    kpool = cfg_get(cfg, "index_kpool")
    if kpool is None and isinstance(dsa, dict):
        kpool = dsa.get("index_kpool")
    return int(head_dim), max(1, int(kpool or 1))


def _mla_components(cfg, tp_size, page):
    full_layers, linear_layers = full_and_linear_layers(cfg)
    src_dtype, quant = source_dtype_and_quant(cfg)
    kv_lora = int(cfg_get(cfg, "kv_lora_rank", 0) or 0)
    rope = int(cfg_get(cfg, "qk_rope_head_dim", 0) or 0)
    if kv_lora <= 0:
        raise ValueError("MLA adapter requires kv_lora_rank")
    elements = kv_lora + rope
    specs = [
        _token_spec(
            ComponentId.MLA_KV, full_layers, ShardRoute.REPLICATE, elements,
            page, src_dtype=src_dtype, quant=quant, flags=FLAG_OPAQUE,
        )
    ]
    index_head_dim, index_kpool = _index_geometry(cfg)
    if index_head_dim > 0:
        if index_head_dim % index_kpool:
            raise ValueError(
                f"index_head_dim={index_head_dim} not divisible by "
                f"index_kpool={index_kpool}"
            )
        specs.append(_token_spec(
            ComponentId.IDX_K, full_layers, ShardRoute.REPLICATE,
            index_head_dim // index_kpool, page, src_dtype=src_dtype,
            quant=quant, depends_on=(int(ComponentId.MLA_KV),),
        ))
        specs.append(_snapshot_spec(
            ComponentId.IDX_TAIL, full_layers, ShardRoute.REPLICATE,
            2 * index_kpool * index_head_dim, src_dtype=ScalarType.BF16,
            depends_on=(int(ComponentId.IDX_K),),
        ))
    if linear_layers:
        specs.extend(_linear_state_components(cfg, linear_layers))
    return tuple(specs)


def _linear_state_components(cfg, linear_layers):
    la = cfg_get(cfg, "linear_attn_config")
    dtype = ScalarType.FP32 if "fp32" in str(
        cfg_get(cfg, "mamba_ssm_dtype", "float32")
    ).lower() else ScalarType.BF16
    if isinstance(la, dict) and la.get("short_conv_kernel_size") is not None:
        heads = int(la.get("num_heads", cfg_get(cfg, "num_attention_heads", 1)))
        head_dim = int(la.get("head_dim", cfg_get(cfg, "head_dim", 1)))
        k_heads = int(la.get("num_k_heads", heads))
        k_dim = int(la.get("head_k_dim", head_dim))
        kernel = int(la.get("short_conv_kernel_size", 4))
        proj, proj_k = heads * head_dim, k_heads * k_dim
        conv_elems = (kernel - 1) * (proj + 2 * proj_k)
        temporal_elems = heads * head_dim * head_dim
    elif cfg_get(cfg, "linear_num_value_heads") is not None:
        v_heads = int(cfg_get(cfg, "linear_num_value_heads"))
        k_heads = int(cfg_get(cfg, "linear_num_key_heads", v_heads))
        v_dim = int(cfg_get(cfg, "linear_value_head_dim", 1))
        k_dim = int(cfg_get(cfg, "linear_key_head_dim", v_dim))
        kernel = int(cfg_get(cfg, "linear_conv_kernel_dim", 4))
        key_dim, value_dim = k_heads * k_dim, v_heads * v_dim
        conv_elems = (value_dim + 2 * key_dim) * (kernel - 1)
        temporal_elems = v_heads * v_dim * k_dim
    else:
        return ()
    return (
        _snapshot_spec(ComponentId.KDA_CONV, linear_layers, ShardRoute.SPLIT,
                       conv_elems, src_dtype=dtype),
        _snapshot_spec(ComponentId.KDA_RECURRENT, linear_layers,
                       ShardRoute.SPLIT, temporal_elems, src_dtype=dtype),
    )


def gqa_components(cfg, tp_size, page):
    full_layers, linear_layers = full_and_linear_layers(cfg)
    num_heads = int(cfg_get(cfg, "num_attention_heads", 1))
    kv_heads = int(cfg_get(cfg, "num_key_value_heads", num_heads))
    head_dim = int(cfg_get(cfg, "head_dim", 1) or 1)
    src_dtype, quant = source_dtype_and_quant(cfg)
    elements = kv_heads * head_dim
    specs = []
    if full_layers:
        specs.append(_token_spec(
            ComponentId.PLAIN_K, full_layers, ShardRoute.REPLICATE, elements,
            page, src_dtype=src_dtype, quant=quant,
        ))
        specs.append(_token_spec(
            ComponentId.PLAIN_V, full_layers, ShardRoute.REPLICATE, elements,
            page, src_dtype=src_dtype, quant=quant,
        ))
    if linear_layers:
        specs.extend(_linear_state_components(cfg, linear_layers))
    return tuple(specs)


class _BaseFamilyAdapter(ModelCodecAdapter):
    def block_tokens(self) -> int:
        return DEFAULT_BLOCK_TOKENS

    def page_granularity(self, text_config, native_page_size: Optional[int] = None) -> int:
        return native_page_size or 64

    def selfcheck(self, text_config, tp_size: int) -> SelfCheckReport:
        report = super().selfcheck(text_config, tp_size)
        if not report.ok:
            return report
        try:
            specs = self.components(text_config, tp_size)
        except Exception as exc:  # noqa: BLE001
            return SelfCheckReport(ok=False, detail=f"{type(exc).__name__}: {exc}")
        covered = {i for s in specs for i in s.layers}
        expected = set(range(int(cfg_get(text_config, "num_hidden_layers", 0))))
        if expected and covered != expected:
            return SelfCheckReport(
                ok=False,
                detail=f"layer coverage gap: missing {sorted(expected - covered)}",
            )
        return SelfCheckReport(ok=True, detail=f"{len(specs)} components, tp={tp_size}")


class _MLAAdapter(_BaseFamilyAdapter):
    def components(self, text_config, tp_size: int, native_page_size=None):
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        return _mla_components(text_config, tp_size, native_page_size or 64)


class _GQAAdapter(_BaseFamilyAdapter):
    def components(self, text_config, tp_size: int, native_page_size=None):
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        components = list(gqa_components(text_config, tp_size, native_page_size or 64))
        sparse = cfg_get(text_config, "sparse_attention_config")
        if isinstance(sparse, dict):
            head_dim = int(sparse.get("sparse_index_dim", 0) or 0)
            if head_dim > 0:
                full, _ = full_and_linear_layers(text_config)
                src_dtype, quant = source_dtype_and_quant(text_config)
                components.append(_token_spec(
                    ComponentId.IDX_K, full, ShardRoute.REPLICATE, head_dim,
                    native_page_size or 64, src_dtype=src_dtype, quant=quant,
                ))
        return tuple(components)


class DeepSeekAdapter(_MLAAdapter):
    model_types = ("deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v4", "deepseek_v41")
    architectures = (
        "DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM", "DeepseekV4ForCausalLM",
        "DeepseekV41ForCausalLM",
    )
    profile_name = "deepseek"


class KimiAdapter(_MLAAdapter):
    model_types = ("kimi_k2", "kimi_k25", "kimi_linear", "kimi_k3", "kimi_k31")
    architectures = (
        "KimiK25ForConditionalGeneration", "KimiLinearForCausalLM",
        "KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration",
    )
    profile_name = "kimi"


class MiniMaxAdapter(_GQAAdapter):
    model_types = ("minimax_m2", "minimax_m2_vl", "minimax_m3", "minimax_m3_vl")
    architectures = (
        "MiniMaxM2ForCausalLM", "MiniMaxM3ForCausalLM",
        "MiniMaxM3SparseForCausalLM", "MiniMaxM2VLForConditionalGeneration",
        "MiniMaxM3VLForConditionalGeneration",
    )
    profile_name = "minimax"
