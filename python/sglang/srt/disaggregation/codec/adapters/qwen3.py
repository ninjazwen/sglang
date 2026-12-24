"""Qwen3 standard-GQA codec adapter.

K/V handoff set: 28 layers x 8 kv-heads x 128 head-dim x bf16
= 2048 B per token per layer per component (K and V separately).
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.disaggregation.codec.adapters.base import (
    ModelCodecAdapter,
)
from sglang.srt.disaggregation.codec.adapters.families import gqa_components
from sglang.srt.disaggregation.codec.spi import SelfCheckReport

BF16_BYTES = 2
DEFAULT_BLOCK_TOKENS = 1536


def _cfg(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _kv_geometry(text_config) -> tuple[int, int, int]:
    """Return (num_layers, num_kv_heads, head_dim) for Qwen3."""
    num_layers = int(_cfg(text_config, "num_hidden_layers"))
    num_kv_heads = _cfg(text_config, "num_key_value_heads")
    if num_kv_heads is None:
        num_kv_heads = _cfg(text_config, "num_attention_heads")
    head_dim = _cfg(text_config, "head_dim")
    if head_dim is None:
        hidden_size = _cfg(text_config, "hidden_size")
        num_heads = _cfg(text_config, "num_attention_heads")
        if hidden_size is None or num_heads is None or int(num_heads) <= 0:
            raise ValueError("cannot derive head_dim from text_config")
        head_dim = int(hidden_size) // int(num_heads)
    num_layers = int(num_layers)
    num_kv_heads = int(num_kv_heads)
    head_dim = int(head_dim)
    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError(
            "invalid Qwen3 geometry: "
            f"layers={num_layers}, kv_heads={num_kv_heads}, head_dim={head_dim}"
        )
    return num_layers, num_kv_heads, head_dim


class Qwen3Adapter(ModelCodecAdapter):
    model_types = (
        "qwen3", "qwen3_moe", "qwen3_next", "qwen3_next_text",
        "qwen3_5_text", "qwen3_5_moe_text", "qwen3_5",
    )
    architectures = (
        "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "Qwen3NextForCausalLM",
        "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
    )
    profile_name = "qwen3"

    def block_tokens(self) -> int:
        return DEFAULT_BLOCK_TOKENS

    def page_granularity(
        self, text_config, native_page_size: Optional[int] = None
    ) -> int:
        return native_page_size or 1

    def components(
        self, text_config, tp_size: int, native_page_size: Optional[int] = None
    ) -> tuple[ComponentSpec, ...]:
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        page = native_page_size or 1
        return gqa_components(text_config, tp_size, page)

    def selfcheck(self, text_config, tp_size: int) -> SelfCheckReport:
        report = super().selfcheck(text_config, tp_size)
        if not report.ok:
            return report
        num_layers, num_kv_heads, head_dim = _kv_geometry(text_config)
        return SelfCheckReport(
            ok=True,
            detail=(
                f"{num_layers} standard-attention layers, tp={tp_size}, "
                f"kv_heads={num_kv_heads}, head_dim={head_dim}"
            ),
        )
