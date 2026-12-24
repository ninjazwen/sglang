"""CUDA conversion operators (fp8 E4M3 blockwise -> bf16 wire).

Vendor kernels live here and are selected through the operator registry
(vendor ``cuda``); the codec framework itself never imports them.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    dequantize_k_cache_paged_dsa,
)
from sglang.kernels.ops.kvcache.dsa_index_k_cache import dequant_index_k_paged_bf16
from sglang.srt.disaggregation.codec.operators.base import (
    ConversionOperator,
    OperatorCaps,
    OperatorPlan,
)
from sglang.srt.disaggregation.codec.kv_source import (
    StateSliceSource,
    TailSliceSource,
)
from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor,
    CodecHandle,
    ComponentId,
    Direction,
    ExecutionDevice,
    ScalarType,
    SelfCheckReport,
    ShardRoute,
)

CUDA_E4M3_CODEC_ID = 7
QUANT_SRC = "blockwise_e4m3_128x128"
DIM_NOPE = 512
DIM_QUANT = DIM_NOPE + (DIM_NOPE // 128) * 4


def _src_device(src) -> torch.device:
    for attr in ("buffer", "tensor", "tensors"):
        obj = getattr(src, attr, None)
        if attr == "tensors" and obj:
            obj = obj[0]
        if isinstance(obj, torch.Tensor) and obj.is_cuda:
            return obj.device
    return torch.cuda.current_device()


def _paged_parts(src):
    buffer = getattr(src, "buffer", None)
    page_ids = getattr(src, "page_ids", None)
    page_size = getattr(src, "page_size", None)
    if buffer is None or page_ids is None or page_size is None:
        raise TypeError(f"expected paged source, got {type(src).__name__}")
    if not buffer.is_cuda:
        buffer = buffer.cuda()
    return (
        buffer,
        torch.as_tensor(page_ids, dtype=torch.int64, device=buffer.device),
        int(page_size),
    )


def _expand_pages(page_ids: torch.Tensor, page_size: int) -> torch.Tensor:
    offs = torch.arange(page_size, device=page_ids.device, dtype=page_ids.dtype)
    return (page_ids[:, None] * page_size + offs[None, :]).reshape(-1)


def _convert_mla_paged(kv_buffer, page_ids, page_size, out, packed):
    tokens = _expand_pages(page_ids, page_size)
    if packed:
        dequantize_k_cache_paged_dsa(
            kv_buffer.view(torch.float8_e4m3fn), tokens, out=out
        )
    else:
        out.copy_(
            kv_buffer.view(torch.float8_e4m3fn)
            .index_select(0, tokens)
            .to(torch.bfloat16)
        )


def _convert_index_paged(buf, page_ids, page_size, head_dim, out):
    dequant_index_k_paged_bf16(
        buf,
        _expand_pages(page_ids, page_size),
        page_size=page_size,
        index_head_dim=head_dim,
        out=out,
    )


def _export_paged_mla(src, plan, view: memoryview):
    kv_buffer, page_ids, page_size = _paged_parts(src)
    packed = kv_buffer.shape[-1]
    packed_layout = (packed * 128) % 132 == 0
    row = packed * 128 // 132 if packed_layout else packed
    num_tokens = int(page_ids.numel()) * page_size
    want = num_tokens * row * 2
    nbytes = int(plan.payload_bytes)
    if row <= 0 or nbytes != want:
        raise ValueError(f"MLA payload {nbytes}B != {want}B (row={row})")
    out = torch.empty(num_tokens, 1, row, dtype=torch.bfloat16, device=kv_buffer.device)
    _convert_mla_paged(kv_buffer, page_ids, page_size, out, packed_layout)
    view[:nbytes] = out.contiguous().view(torch.uint8).cpu().numpy().tobytes()[:nbytes]


def _export_paged_index(src, plan, view: memoryview):
    buf, page_ids, page_size = _paged_parts(src)
    row = buf.shape[-1] // page_size - 4
    if row <= 0 or (row + 4) * page_size != buf.shape[-1]:
        raise ValueError(f"bad index-K page width {buf.shape[-1]} for page_size={page_size}")
    num_tokens = int(page_ids.numel()) * page_size
    want = num_tokens * row * 2
    nbytes = int(plan.payload_bytes)
    if nbytes != want:
        raise ValueError(f"index-K payload {nbytes}B != {want}B")
    out = torch.empty(num_tokens, 1, row, dtype=torch.bfloat16, device=buf.device)
    _convert_index_paged(buf, page_ids, page_size, row, out.view(num_tokens, row))
    view[:nbytes] = out.contiguous().view(torch.uint8).cpu().numpy().tobytes()[:nbytes]


def _export_plain_kv(src, plan, view: memoryview):
    buf, page_ids, page_size = _paged_parts(src)
    nbytes = int(plan.payload_bytes)
    if buf.dtype != torch.bfloat16:
        raise ValueError(f"plain KV source dtype {buf.dtype} != bfloat16")
    if buf.dim() == 3:
        rows, heads, dim = buf.shape
        row_bytes = heads * dim * buf.element_size()
        if nbytes != int(page_ids.numel()) * page_size * row_bytes:
            raise ValueError("plain KV payload size mismatch")
        page_rows = (
            page_ids[:, None] * page_size
            + torch.arange(page_size, device=buf.device)
        ).reshape(-1)
        out = buf.contiguous().view(rows, heads * dim).index_select(0, page_rows)
    elif buf.dim() == 4:
        pages, heads, pg, dim = buf.shape
        row_bytes = heads * dim * buf.element_size()
        if pg != page_size or nbytes != int(page_ids.numel()) * page_size * row_bytes:
            raise ValueError("plain KV HND page/size mismatch")
        flat = buf.permute(0, 2, 1, 3).contiguous().view(pages, page_size * heads * dim)
        out = flat.index_select(0, page_ids.to(torch.long))
    else:
        raise ValueError(f"plain KV source shape must be NHD/HND, got {tuple(buf.shape)}")
    data = out.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    if len(data) != nbytes:
        raise ValueError(f"plain KV gathered {len(data)}B != payload {nbytes}B")
    view[:nbytes] = data


def _export_state(src: StateSliceSource, plan, view):
    nbytes = int(plan.payload_bytes)
    flat = src.tensor[src.slot].contiguous().reshape(-1).view(torch.uint8)
    view = view if getattr(view, "format", "B") == "B" else view.cast("B")
    sent = 0
    for src_off, dst_off, length in src.blocks:
        chunk = flat[src_off : src_off + length].cpu().numpy().tobytes()
        view[dst_off : dst_off + length] = chunk
        sent += length
    if sent != nbytes:
        raise ValueError(f"state gather wrote {sent}B != payload {nbytes}B")


def _export_tail(src: TailSliceSource, plan, view):
    nbytes = int(plan.payload_bytes)
    view = view if getattr(view, "format", "B") == "B" else view.cast("B")
    view[:] = b"\x00" * nbytes
    bank_bytes = nbytes // 2
    n_slots = len(src.slots)
    if n_slots <= 0 or bank_bytes % n_slots:
        raise ValueError(f"idx_tail geometry invalid: slots={n_slots} bank_bytes={bank_bytes}")
    row_bytes = bank_bytes // n_slots
    for bank, tensor in enumerate(src.tensors):
        for slot in src.valid_slots:
            pos = src.slots.index(slot)
            data = (
                tensor[src.req_pool_idx, slot]
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
                .cpu()
                .numpy()
                .tobytes()
            )
            if len(data) != row_bytes:
                raise ValueError(f"idx_tail row {slot} carries {len(data)}B != {row_bytes}B")
            off = bank * bank_bytes + pos * row_bytes
            view[off : off + row_bytes] = data


def _copy_to_dst(payload, dst, nbytes: int):
    if dst is None:
        raise ValueError("import operator requires a destination view")
    if hasattr(dst, "write"):
        dst.write(bytes(payload)[:nbytes])
    else:
        if isinstance(dst, memoryview) and dst.format != "B":
            dst = dst.cast("B")
        dst[:nbytes] = payload[:nbytes]


class _CudaExportOperator(ConversionOperator):
    def __init__(self, name, component, src, dst, route, fn, quant_src="none"):
        self._fn = fn
        self._caps = OperatorCaps(
            name=name, vendor="cuda", component=component,
            directions=[Direction.EXPORT], devices=[ExecutionDevice.CUDA],
            src=src, dst=dst, quant_src=quant_src, routes=[route],
            codec_ids=[CUDA_E4M3_CODEC_ID],
        )

    def describe(self):
        return self._caps

    def export_async(self, src, plan, payload_view, dependency=None):
        h = CodecHandle(f"cuda export {self._caps.name}")
        try:
            with torch.cuda.device(_src_device(src)):
                self._fn(src, plan, payload_view)
            h.set_done(payload_bytes=int(plan.payload_bytes))
        except Exception as exc:  # noqa: BLE001
            h.set_done(error=exc)
        return h

    def import_async(self, payload, plan, dst_view, dependency=None):
        h = CodecHandle(f"cuda import export-only {self._caps.name}")
        h.set_done(error=NotImplementedError(f"{self._caps.name!r} is export-only"))
        return h

    def selfcheck(self):
        if self._caps.component not in (ComponentId.MLA_KV, ComponentId.IDX_K):
            return SelfCheckReport(ok=True, detail="cuda slice operator")
        try:
            torch.manual_seed(3)
            num_tokens, dim_nope, group = 512, DIM_NOPE, 128
            q8 = (torch.randn(num_tokens, dim_nope, device="cuda") * 0.5).to(
                torch.float8_e4m3fn
            )
            scales = torch.rand(num_tokens, dim_nope // group, device="cuda") + 0.5
            packed = torch.cat([q8.view(torch.uint8), scales.view(torch.uint8)], dim=1)
            kv = packed.view(num_tokens, 1, DIM_QUANT).contiguous()
            out = torch.empty(num_tokens, 1, dim_nope, dtype=torch.bfloat16, device="cuda")
            _convert_mla_paged(
                kv, torch.arange(num_tokens // 64, device="cuda"), 64, out, True
            )
            ref = (
                q8.to(torch.bfloat16).view(num_tokens, dim_nope // group, group)
                * scales.to(torch.bfloat16).unsqueeze(-1)
            ).reshape(num_tokens, dim_nope)
            err = (out.view(num_tokens, -1).float() - ref.float()).abs().max().item()
            return SelfCheckReport(ok=err < 0.05, detail=f"max_err={err:.4f}")
        except Exception as exc:  # noqa: BLE001
            return SelfCheckReport(ok=False, detail=f"{type(exc).__name__}: {exc}")


class _CudaCopyImportOperator(ConversionOperator):
    def __init__(self, component, dtype, route=ShardRoute.REPLICATE):
        self._caps = OperatorCaps(
            name=f"cuda_{ComponentId(component).name.lower()}_import_copy",
            vendor="cuda", component=component,
            directions=[Direction.IMPORT],
            devices=[ExecutionDevice.CUDA, ExecutionDevice.CPU],
            src=dtype, dst=dtype, routes=[route],
            codec_ids=[CUDA_E4M3_CODEC_ID],
        )

    def describe(self):
        return self._caps

    def export_async(self, src, plan, payload_view, dependency=None):
        h = CodecHandle("cuda import-only")
        h.set_done(error=NotImplementedError("import-only operator"))
        return h

    def import_async(self, payload, plan, dst_view, dependency=None):
        h = CodecHandle(f"cuda import {self._caps.name}")
        try:
            _copy_to_dst(payload, dst_view, int(plan.payload_bytes))
            h.set_done(payload_bytes=int(plan.payload_bytes))
        except Exception as exc:  # noqa: BLE001
            h.set_done(error=exc)
        return h

    def selfcheck(self):
        return SelfCheckReport(ok=True, detail="cuda import copy")


def _slice_fn(src, plan, view):
    nbytes = int(plan.payload_bytes)
    if isinstance(src, StateSliceSource):
        _export_state(src, plan, view)
    elif isinstance(src, TailSliceSource):
        _export_tail(src, plan, view)
    else:
        raw = src if not isinstance(src, torch.Tensor) else src.cpu().numpy()
        view = view if getattr(view, "format", "B") == "B" else view.cast("B")
        view[:nbytes] = bytes(raw)[:nbytes]


def cuda_e4m3_operators() -> list[ConversionOperator]:
    ops = [
        _CudaExportOperator("cuda_mla_kv_fp8e4m3_to_bf16", ComponentId.MLA_KV,
                            ScalarType.FP8_E4M3, ScalarType.BF16,
                            ShardRoute.REPLICATE, _export_paged_mla, QUANT_SRC),
        _CudaExportOperator("cuda_idx_k_fp8e4m3_to_bf16", ComponentId.IDX_K,
                            ScalarType.FP8_E4M3, ScalarType.BF16,
                            ShardRoute.REPLICATE, _export_paged_index, QUANT_SRC),
        _CudaExportOperator("cuda_plain_k_bf16_gather", ComponentId.PLAIN_K,
                            ScalarType.BF16, ScalarType.BF16,
                            ShardRoute.REPLICATE, _export_plain_kv),
        _CudaExportOperator("cuda_plain_v_bf16_gather", ComponentId.PLAIN_V,
                            ScalarType.BF16, ScalarType.BF16,
                            ShardRoute.REPLICATE, _export_plain_kv),
        _CudaExportOperator("cuda_idx_tail_slice", ComponentId.IDX_TAIL,
                            ScalarType.BF16, ScalarType.BF16,
                            ShardRoute.REPLICATE, _slice_fn),
        _CudaExportOperator("cuda_kda_conv_slice", ComponentId.KDA_CONV,
                            ScalarType.BF16, ScalarType.BF16,
                            ShardRoute.SPLIT, _slice_fn),
        _CudaExportOperator("cuda_kda_recurrent_slice", ComponentId.KDA_RECURRENT,
                            ScalarType.FP32, ScalarType.FP32,
                            ShardRoute.SPLIT, _slice_fn),
    ]
    for comp, dt, route in (
        (ComponentId.MLA_KV, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.IDX_K, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.IDX_TAIL, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.KDA_CONV, ScalarType.BF16, ShardRoute.SPLIT),
        (ComponentId.KDA_RECURRENT, ScalarType.FP32, ShardRoute.SPLIT),
        (ComponentId.PLAIN_K, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.PLAIN_V, ScalarType.BF16, ShardRoute.REPLICATE),
    ):
        ops.append(_CudaCopyImportOperator(comp, dt, route))
    return ops


__all__ = [
    "CUDA_E4M3_CODEC_ID",
    "QUANT_SRC",
    "cuda_e4m3_operators",
]
