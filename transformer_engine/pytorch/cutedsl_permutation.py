# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""PyTorch dispatch and workspace management for cuda.coop.cutlass CuTeDSL MoE permutation."""

from typing import Dict, Optional, Tuple

import torch

from transformer_engine.common.CuTeDSL.coop_utils import (
    is_coop_cutlass_available,
    report_coop_fallback,
)
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.quantized_tensor import QuantizedTensor, Quantizer
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockwiseQTensor
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage

_TORCH_TO_STR = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.uint8: "uint8",
    torch.int32: "int32",
    torch.int64: "int64",
}

_FP8_DTYPE_TO_STR = {
    DType.kFloat8E4M3: "Float8E4M3",
    DType.kFloat8E5M2: "Float8E5M2",
}

_IDX_MAX_SUPPORTED_EXPERTS = 1024


class _DeviceWorkspace:
    """Reusable per-device scratch buffers to avoid allocations on steady-state MoE calls."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.scratch_u8 = torch.empty(0, dtype=torch.uint8, device=device)
        self.status_i32 = torch.zeros(4, dtype=torch.int32, device=device)
        self.dummies_1d: Dict[torch.dtype, torch.Tensor] = {}
        self.dummies_2d: Dict[torch.dtype, torch.Tensor] = {}

    def get_scratch_views(self, specs: Tuple[Tuple[int, torch.dtype], ...]):
        """Carve 16-byte aligned 1D tensor views from a single grow-only byte buffer."""
        offsets = []
        total_bytes = 0
        for numel, dtype in specs:
            elem_size = torch.empty(0, dtype=dtype).element_size()
            nbytes = max(16, numel * elem_size)
            aligned = (nbytes + 15) & ~15
            offsets.append((total_bytes, max(1, numel), dtype, elem_size))
            total_bytes += aligned

        if self.scratch_u8.numel() < total_bytes:
            self.scratch_u8 = torch.empty(total_bytes, dtype=torch.uint8, device=self.device)

        views = []
        for start, count, dtype, elem_size in offsets:
            byte_slice = self.scratch_u8[start : start + count * elem_size]
            views.append(byte_slice.view(dtype))
        return views

    def dummy_1d(self, dtype: torch.dtype) -> torch.Tensor:
        """Return a cached 1-element 1D placeholder tensor for unused optional kernel arguments."""
        t = self.dummies_1d.get(dtype)
        if t is None:
            t = torch.empty(1, dtype=dtype, device=self.device)
            self.dummies_1d[dtype] = t
        return t

    def dummy_2d(self, dtype: torch.dtype) -> torch.Tensor:
        """Return a cached (1, 1) 2D placeholder tensor for unused optional kernel arguments."""
        t = self.dummies_2d.get(dtype)
        if t is None:
            t = torch.empty((1, 1), dtype=dtype, device=self.device)
            self.dummies_2d[dtype] = t
        return t


_WORKSPACES: Dict[Tuple[int, int], _DeviceWorkspace] = {}


def _get_ws(device: torch.device) -> _DeviceWorkspace:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    dev = torch.device("cuda", idx)
    if torch.cuda.is_current_stream_capturing():
        return _DeviceWorkspace(dev)
    stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
    key = (idx, stream_id)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _DeviceWorkspace(dev)
        _WORKSPACES[key] = ws
    return ws


def _is_16b_aligned(t: torch.Tensor, row_bytes: int) -> bool:
    return (row_bytes % 16 == 0) and (t.data_ptr() % 16 == 0)


def _contig(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t if t.is_contiguous() else t.contiguous()


def can_fuse_mxfp8_quantizer(inp: torch.Tensor, quantizer: Optional[Quantizer]) -> bool:
    """Return whether ``quantizer`` can be fused directly into MoE token permutation."""
    if quantizer is None or not isinstance(quantizer, MXFP8Quantizer):
        return False
    if isinstance(inp, QuantizedTensor):
        return False
    if inp.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if inp.dim() != 2 or inp.size(1) == 0 or (inp.size(1) % 32 != 0):
        return False
    if not quantizer.rowwise_usage or quantizer.columnwise_usage or quantizer.with_2d_quantization:
        return False
    return quantizer.dtype in _FP8_DTYPE_TO_STR


def compute_aligned_padding_metadata(
    tokens_per_expert: torch.Tensor,
    align_size: int,
    target_device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], int]:
    """Compute (target_tokens_per_expert, pad_offsets, total_padded_tokens).

    Avoids unnecessary GPU synchronizations when ``tokens_per_expert`` is already on CPU,
    and otherwise runs a single cooperative block scan on GPU instead of five separate kernels.
    """
    if not torch.compiler.is_compiling() and tokens_per_expert.device.type == "cpu":
        counts_cpu = tokens_per_expert.to(torch.int64)
        target_cpu = ((counts_cpu + align_size - 1) // align_size) * align_size
        pad_lens_cpu = target_cpu - counts_cpu
        total_pad = int(pad_lens_cpu.sum().item())
        total_padded = int(target_cpu.sum().item())
        target_gpu = target_cpu.to(device=target_device, non_blocking=True)
        if total_pad == 0:
            return target_gpu, None, total_padded
        pad_off_cpu = torch.empty_like(counts_cpu)
        pad_off_cpu[0] = 0
        if counts_cpu.numel() > 1:
            torch.cumsum(pad_lens_cpu[:-1], dim=0, out=pad_off_cpu[1:])
        return target_gpu, pad_off_cpu.to(device=target_device, non_blocking=True), total_padded

    num_experts = tokens_per_expert.numel()
    if (
        not torch.compiler.is_compiling()
        and is_coop_cutlass_available()
        and tokens_per_expert.device.type == "cuda"
        and num_experts <= 1024
        and tokens_per_expert.dtype in (torch.int32, torch.int64)
    ):
        try:
            # pylint: disable=import-outside-toplevel
            from transformer_engine.common.CuTeDSL.permutation import (
                get_compiled_aligned_pad_offsets,
            )

            tpe = _contig(tokens_per_expert)
            ws = _get_ws(target_device)
            (v_starts,) = ws.get_scratch_views(((num_experts, torch.int32),))
            target_gpu = torch.empty(num_experts, dtype=torch.int64, device=target_device)
            pad_off_gpu = torch.empty(num_experts, dtype=torch.int64, device=target_device)
            stream = torch.cuda.current_stream(target_device).cuda_stream
            fn = get_compiled_aligned_pad_offsets(_TORCH_TO_STR[tpe.dtype])
            fn(
                tpe.view(-1),
                target_gpu,
                pad_off_gpu,
                v_starts,
                ws.status_i32,
                num_experts,
                align_size,
                stream,
            )
            summary_cpu = ws.status_i32[:2].cpu()
            total_padded = int(summary_cpu[0].item())
            total_pad = int(summary_cpu[1].item())
            return target_gpu, (None if total_pad == 0 else pad_off_gpu), total_padded
        except Exception as exc:  # pylint: disable=broad-exception-caught
            report_coop_fallback(f"aligned_pad_offsets failed: {exc}")

    tpe_gpu = tokens_per_expert.to(target_device)
    target_gpu = (torch.ceil(tpe_gpu / align_size) * align_size).long()
    if torch.equal(tpe_gpu, target_gpu):
        return target_gpu, None, int(target_gpu.sum().item())
    pad_lengths = target_gpu - tpe_gpu
    cum_pad = torch.cumsum(pad_lengths, dim=0)
    pad_offsets = torch.cat(
        [torch.zeros(1, dtype=cum_pad.dtype, device=target_device), cum_pad[:-1]]
    )
    return target_gpu, pad_offsets, int(target_gpu.sum().item())


def _build_index_row_id_map(
    index: torch.Tensor,
    num_tokens: int,
    top_k: int,
    output_tokens: int,
    ws: _DeviceWorkspace,
    stream: int,
) -> Optional[torch.Tensor]:
    # pylint: disable=import-outside-toplevel
    from transformer_engine.common.CuTeDSL.permutation import (
        get_compiled_index_multi_cta,
        get_compiled_index_single_cta,
    )

    idx_contig = _contig(index)
    num_routes = num_tokens * top_k
    row_id_map = torch.empty((num_routes,), dtype=torch.int32, device=index.device)

    if num_routes <= 8192:
        fn = get_compiled_index_single_cta()
        fn(
            idx_contig.view(-1),
            row_id_map,
            ws.status_i32,
            num_tokens,
            top_k,
            num_routes,
            output_tokens,
            stream,
        )
    else:
        if torch.cuda.is_current_stream_capturing():
            # Multi-CTA 11-bit histogram covers experts 0..1023 + -1 and signals
            # overflow via status_i32[0], which cannot be host-checked during
            # graph capture; defer >8192-route captures to native DeviceRadixSort.
            return None
        tile = 2048
        num_ctas = (num_routes + tile - 1) // tile
        hist_len = (_IDX_MAX_SUPPORTED_EXPERTS + 1) * num_ctas
        hist, base, s_route, s_pack = ws.get_scratch_views(
            (
                (hist_len, torch.int32),
                (hist_len, torch.int32),
                (num_routes, torch.int32),
                (num_routes, torch.int32),
            )
        )
        ws.status_i32[0].zero_()
        fn = get_compiled_index_multi_cta(False)
        fn(
            idx_contig.view(-1),
            row_id_map,
            hist,
            base,
            s_route,
            s_pack,
            ws.status_i32,
            num_tokens,
            top_k,
            num_routes,
            output_tokens,
            num_ctas,
            stream,
        )
        # Unlike mask_map, te_moe::permute_index_map does not receive num_experts,
        # so the >8192-route 11-bit multi-CTA path reads status_i32[0] (1 D2H int32
        # sync) to verify no key fell outside {-1} U [0, 1023] before consuming row_id_map.
        if int(ws.status_i32[0].item()) != 0:
            return None
    return row_id_map


def _build_mask_row_id_map(
    routing_map: torch.Tensor,
    num_tokens: int,
    num_experts: int,
    num_out_tokens: int,
    ws: _DeviceWorkspace,
    stream: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    # pylint: disable=import-outside-toplevel
    from transformer_engine.common.CuTeDSL.permutation import (
        get_compiled_mask_row_id_map,
        mask_expert_tier,
        mask_tokens_per_cta,
    )

    e_tier = mask_expert_tier(num_experts)
    if e_tier == 0:
        raise ValueError(f"num_experts={num_experts} exceeds coop mask-map limit (1024)")

    rmap = _contig(routing_map)
    if rmap.dtype == torch.bool:
        rmap_in = rmap.view(torch.uint8)
        dtype_str = "uint8"
    elif rmap.dtype in (torch.uint8, torch.int32, torch.int64):
        rmap_in = rmap
        dtype_str = _TORCH_TO_STR[rmap.dtype]
    else:
        rmap_in = rmap.to(torch.int32)
        dtype_str = "int32"

    tok_tile = mask_tokens_per_cta(e_tier)
    num_ctas = (num_tokens + tok_tile - 1) // tok_tile
    ws_elems = num_experts * num_ctas
    bitmask, hist, base, total_valid = ws.get_scratch_views(
        (
            (ws_elems, torch.uint64),
            (ws_elems, torch.int32),
            (ws_elems, torch.int32),
            (1, torch.int32),
        )
    )
    row_id_map = torch.empty(
        (num_tokens, num_experts * 2 + 1), dtype=torch.int32, device=routing_map.device
    )
    fn = get_compiled_mask_row_id_map(dtype_str, e_tier)
    fn(
        rmap_in,
        row_id_map,
        bitmask,
        hist,
        base,
        total_valid,
        num_tokens,
        num_experts,
        num_out_tokens,
        num_ctas,
        stream,
    )
    return row_id_map, base, total_valid, num_ctas


def _wrap_mxfp8_output(
    out_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    fake_dtype: torch.dtype,
    quantizer: MXFP8Quantizer,
    requires_grad: bool,
):
    if quantizer.internal:
        return MXFP8TensorStorage(
            shape=out_u8.shape,
            dtype=fake_dtype,
            fp8_dtype=quantizer.dtype,
            rowwise_data=out_u8,
            rowwise_scale_inv=scale_u8,
            columnwise_data=None,
            columnwise_scale_inv=None,
            quantizer=quantizer,
            with_gemm_swizzled_scales=quantizer.optimize_for_gemm,
        )
    return MXFP8Tensor(
        shape=out_u8.shape,
        dtype=fake_dtype,
        fp8_dtype=quantizer.dtype,
        rowwise_data=out_u8,
        rowwise_scale_inv=scale_u8,
        columnwise_data=None,
        columnwise_scale_inv=None,
        quantizer=quantizer,
        requires_grad=requires_grad,
        with_gemm_swizzled_scales=quantizer.optimize_for_gemm,
    )


def try_moe_permute_index_map_fwd(
    inp: torch.Tensor,
    index: torch.Tensor,
    num_out_tokens: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Cooperative CuTeDSL fast path for te_moe::permute_index_map."""
    if not is_coop_cutlass_available() or inp.device.type != "cuda":
        return None
    if isinstance(inp, QuantizedTensor):
        return None

    try:
        # pylint: disable=import-outside-toplevel
        from transformer_engine.common.CuTeDSL.permutation import get_compiled_permute_tokens

        inp_c = _contig(inp)
        num_tokens, hidden_size = inp_c.shape
        top_k = index.size(1)
        output_tokens = num_out_tokens if num_out_tokens > 0 else num_tokens * top_k

        ws = _get_ws(inp_c.device)
        stream = torch.cuda.current_stream(inp_c.device).cuda_stream
        row_id_map = _build_index_row_id_map(index, num_tokens, top_k, output_tokens, ws, stream)
        if row_id_map is None:
            return None

        output = torch.empty((output_tokens, hidden_size), dtype=inp_c.dtype, device=inp_c.device)
        if output_tokens > 0 and hidden_size > 0:
            row_bytes = hidden_size * inp_c.element_size()
            aligned = _is_16b_aligned(inp_c, row_bytes) and _is_16b_aligned(output, row_bytes)
            fn_perm = get_compiled_permute_tokens(
                "float32", "int64", True, False, False, False, aligned
            )
            dummy_u8 = ws.dummy_1d(torch.uint8)
            fn_perm(
                inp_c.view(torch.uint8).view(-1),
                row_id_map,
                ws.dummy_2d(torch.float32),
                dummy_u8,
                ws.dummy_1d(torch.int64),
                output.view(torch.uint8).view(-1),
                dummy_u8,
                ws.dummy_1d(torch.float32),
                num_tokens,
                top_k,
                row_bytes,
                0,
                (row_bytes + 4095) // 4096,
                stream,
            )
        return output, row_id_map
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report_coop_fallback(f"moe_permute_index_map_fwd failed: {exc}")
        return None


def try_moe_permute_index_map_bwd(
    grad_permuted_act: torch.Tensor,
    row_id_map: torch.Tensor,
    num_tokens: int,
    top_k: int,
) -> Optional[torch.Tensor]:
    """Cooperative CuTeDSL fast path for te_moe::permute_index_map_bwd."""
    if not is_coop_cutlass_available() or grad_permuted_act.device.type != "cuda":
        return None
    if grad_permuted_act.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    return try_moe_unpermute_index_map_fwd(
        grad_permuted_act,
        row_id_map,
        torch.empty(0, dtype=torch.float32, device=grad_permuted_act.device),
        num_tokens,
        top_k,
    )


def try_moe_unpermute_index_map_fwd(
    inp: torch.Tensor,
    row_id_map: torch.Tensor,
    probs: torch.Tensor,
    num_tokens: int,
    top_k: int,
) -> Optional[torch.Tensor]:
    """Cooperative CuTeDSL fast path for te_moe::unpermute_index_map_fwd."""
    if not is_coop_cutlass_available() or inp.device.type != "cuda":
        return None
    if inp.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    try:
        # pylint: disable=import-outside-toplevel
        from transformer_engine.common.CuTeDSL.permutation import get_compiled_unpermute_fwd

        inp_c = _contig(inp)
        rm_c = _contig(row_id_map)
        has_probs = probs is not None and probs.numel() > 0
        probs_c = _contig(probs) if has_probs else None
        hidden_size = inp_c.size(1)

        output = torch.empty((num_tokens, hidden_size), dtype=inp_c.dtype, device=inp_c.device)
        if num_tokens == 0 or hidden_size == 0:
            return output

        ws = _get_ws(inp_c.device)
        stream = torch.cuda.current_stream(inp_c.device).cuda_stream
        dtype_str = _TORCH_TO_STR[inp_c.dtype]
        probs_dtype = probs_c.dtype if has_probs else torch.float32
        probs_dtype_str = _TORCH_TO_STR[probs_dtype]

        vec = 8 if inp_c.element_size() == 2 else 4
        row_bytes = hidden_size * inp_c.element_size()
        aligned = (
            (hidden_size % vec == 0)
            and _is_16b_aligned(inp_c, row_bytes)
            and _is_16b_aligned(output, row_bytes)
        )
        tile_cols = 256 * (vec if aligned else 1)

        fn = get_compiled_unpermute_fwd(
            dtype_str, probs_dtype_str, "int64", True, has_probs, False, False, aligned
        )
        fn(
            inp_c.view(-1),
            rm_c,
            probs_c if has_probs else ws.dummy_2d(probs_dtype),
            ws.dummy_1d(probs_dtype),
            ws.dummy_1d(torch.int64),
            output.view(-1),
            ws.dummy_2d(probs_dtype),
            num_tokens,
            top_k,
            hidden_size,
            (hidden_size + tile_cols - 1) // tile_cols,
            stream,
        )
        return output
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report_coop_fallback(f"moe_unpermute_index_map_fwd failed: {exc}")
        return None


def try_moe_unpermute_index_map_bwd(
    unpermuted_act_grad: torch.Tensor,
    fwd_input: torch.Tensor,
    row_id_map: torch.Tensor,
    probs: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Cooperative batched-reduce CuTeDSL fast path for te_moe::unpermute_index_map_bwd."""
    if not is_coop_cutlass_available() or unpermuted_act_grad.device.type != "cuda":
        return None
    if unpermuted_act_grad.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    try:
        # pylint: disable=import-outside-toplevel
        from transformer_engine.common.CuTeDSL.permutation import (
            get_compiled_permute_tokens,
            get_compiled_unpermute_bwd_with_probs,
            select_k_bucket,
        )

        dy_c = _contig(unpermuted_act_grad)
        x_c = _contig(fwd_input)
        rm_c = _contig(row_id_map)
        has_probs = probs is not None and probs.numel() > 0
        top_k = probs.size(1) if has_probs else 1
        num_tokens = probs.size(0) if has_probs else rm_c.size(0)
        hidden_size = dy_c.size(1)

        act_grad = torch.empty((x_c.size(0), hidden_size), dtype=dy_c.dtype, device=dy_c.device)
        prob_grad = torch.empty((num_tokens, top_k), dtype=torch.float32, device=dy_c.device)

        if num_tokens == 0 or hidden_size == 0 or x_c.size(0) == 0:
            if has_probs:
                prob_grad.zero_()
            return act_grad, prob_grad

        ws = _get_ws(dy_c.device)
        stream = torch.cuda.current_stream(dy_c.device).cuda_stream

        if not has_probs:
            row_bytes = hidden_size * dy_c.element_size()
            aligned = _is_16b_aligned(dy_c, row_bytes) and _is_16b_aligned(act_grad, row_bytes)
            fn_perm = get_compiled_permute_tokens(
                "float32", "int64", True, False, False, False, aligned
            )
            dummy_u8 = ws.dummy_1d(torch.uint8)
            fn_perm(
                dy_c.view(torch.uint8).view(-1),
                rm_c,
                ws.dummy_2d(torch.float32),
                dummy_u8,
                ws.dummy_1d(torch.int64),
                act_grad.view(torch.uint8).view(-1),
                dummy_u8,
                ws.dummy_1d(torch.float32),
                num_tokens,
                top_k,
                row_bytes,
                0,
                (row_bytes + 4095) // 4096,
                stream,
            )
            return act_grad, prob_grad

        probs_c = _contig(probs)
        vec = 8 if dy_c.element_size() == 2 else 4
        row_bytes = hidden_size * dy_c.element_size()
        aligned = (
            (hidden_size % vec == 0)
            and _is_16b_aligned(dy_c, row_bytes)
            and _is_16b_aligned(x_c, row_bytes)
            and _is_16b_aligned(act_grad, row_bytes)
        )
        fn_bwd = get_compiled_unpermute_bwd_with_probs(
            _TORCH_TO_STR[dy_c.dtype],
            _TORCH_TO_STR[probs_c.dtype],
            "float32",
            "int64",
            True,
            False,
            aligned,
            select_k_bucket(top_k),
        )
        fn_bwd(
            dy_c.view(-1),
            x_c.view(-1),
            rm_c,
            probs_c,
            ws.dummy_1d(torch.int64),
            act_grad.view(-1),
            prob_grad,
            num_tokens,
            top_k,
            hidden_size,
            stream,
        )
        return act_grad, prob_grad
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report_coop_fallback(f"moe_unpermute_index_map_bwd failed: {exc}")
        return None


def _permute_with_prebuilt_mask_map(
    inp: torch.Tensor,
    row_id_map: torch.Tensor,
    probs: Optional[torch.Tensor],
    pad_offsets: Optional[torch.Tensor],
    num_tokens: int,
    num_experts: int,
    num_out_tokens: int,
    hidden_size: int,
    base_ws: Optional[torch.Tensor] = None,
    total_valid_ws: Optional[torch.Tensor] = None,
    num_ctas_ws: int = 0,
    quantizer: Optional[MXFP8Quantizer] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Execute mask-map token scatter (with optional fused MXFP8 quantization and gap-only pad)."""
    # pylint: disable=import-outside-toplevel
    from transformer_engine.common.CuTeDSL.permutation import (
        get_compiled_permute_quantize_mxfp8,
        get_compiled_permute_tokens,
        get_compiled_zero_padding_gaps,
    )

    device = inp.device
    ws = _get_ws(device)
    stream = torch.cuda.current_stream(device).cuda_stream

    has_probs = probs is not None
    probs_c = _contig(probs) if has_probs else None
    probs_dtype = probs_c.dtype if has_probs else torch.float32
    probs_dtype_str = _TORCH_TO_STR[probs_dtype]

    has_pad = pad_offsets is not None
    pad_c = _contig(pad_offsets) if has_pad else None
    if has_pad and pad_c.dtype not in (torch.int32, torch.int64):
        pad_c = pad_c.to(torch.int64)
    pad_dtype = pad_c.dtype if has_pad else torch.int64
    pad_dtype_str = _TORCH_TO_STR[pad_dtype]
    can_gap_zero = has_pad and base_ws is not None and total_valid_ws is not None

    # Fused high-precision -> permuted (& padded) MXFP8 quantization path.
    if quantizer is not None:
        inp_c = _contig(inp)
        alloc_fn = torch.empty if (not has_pad or can_gap_zero) else torch.zeros
        out_u8 = alloc_fn((num_out_tokens, hidden_size), dtype=torch.uint8, device=device)
        scale_shape = quantizer.get_scale_shape((num_out_tokens, hidden_size), columnwise=False)
        scale_u8 = torch.zeros(scale_shape, dtype=torch.uint8, device=device)
        perm_probs = (
            alloc_fn((num_out_tokens,), dtype=probs_dtype, device=device)
            if has_probs
            else torch.empty(0, device=device)
        )

        if can_gap_zero and num_out_tokens > 0:
            aligned_gap = _is_16b_aligned(out_u8, hidden_size)
            fn_zero = get_compiled_zero_padding_gaps(
                pad_dtype_str, probs_dtype_str, has_probs, False, aligned_gap
            )
            fn_zero(
                out_u8.view(-1),
                ws.dummy_1d(torch.uint8),
                perm_probs if has_probs else ws.dummy_1d(probs_dtype),
                base_ws,
                total_valid_ws,
                pad_c,
                num_experts,
                num_ctas_ws,
                num_out_tokens,
                hidden_size,
                0,
                stream,
            )

        if num_tokens > 0 and num_out_tokens > 0 and hidden_size > 0:
            num_sc = hidden_size // 32
            pad_sc = scale_shape[1]
            fn_pq = get_compiled_permute_quantize_mxfp8(
                _TORCH_TO_STR[inp_c.dtype],
                _FP8_DTYPE_TO_STR[quantizer.dtype],
                probs_dtype_str,
                pad_dtype_str,
                False,
                has_probs,
                has_pad,
                quantizer.optimize_for_gemm,
            )
            fn_pq(
                inp_c,
                row_id_map,
                probs_c if has_probs else ws.dummy_2d(probs_dtype),
                pad_c if has_pad else ws.dummy_1d(pad_dtype),
                out_u8.view(-1),
                scale_u8.view(-1),
                perm_probs if has_probs else ws.dummy_1d(probs_dtype),
                num_tokens,
                num_experts,
                hidden_size,
                num_sc,
                pad_sc,
                (pad_sc + 127) // 128,
                stream,
            )

        q_out = _wrap_mxfp8_output(out_u8, scale_u8, inp_c.dtype, quantizer, requires_grad=False)
        return q_out, perm_probs

    # Pre-quantized FP8 / MXFP8 / Blockwise FP8 or standard high-precision handling.
    fp8 = isinstance(inp, QuantizedTensor)
    per_tensor_recipe = isinstance(inp, Float8Tensor)
    blockwise_recipe = isinstance(inp, Float8BlockwiseQTensor)
    mxfp8_recipe = isinstance(inp, MXFP8Tensor)

    fp8_scale = None
    scale_hidden_dim = 0
    if fp8:
        fp8_dtype = inp._fp8_dtype
        fake_dtype = inp.dtype
        if blockwise_recipe:
            fp8_scale = inp._rowwise_scale_inv.T.contiguous()
            scale_hidden_dim = fp8_scale.shape[1]
            if num_tokens != fp8_scale.shape[0]:
                raise ValueError(
                    f"Scale and input shape mismatch: num_tokens ({num_tokens}) != "
                    f"fp8_scale.shape[0] ({fp8_scale.shape[0]})."
                )
            raw_inp = _contig(inp._rowwise_data)
        elif mxfp8_recipe:
            fp8_scale = inp._rowwise_scale_inv.contiguous()
            scale_hidden_dim = fp8_scale.shape[1]
            if num_tokens != fp8_scale.shape[0]:
                raise ValueError(
                    f"Scale and input shape mismatch: num_tokens ({num_tokens}) != "
                    f"fp8_scale.shape[0] ({fp8_scale.shape[0]})."
                )
            raw_inp = _contig(inp._rowwise_data)
        elif per_tensor_recipe:
            fp8_scale_inv = inp._scale_inv
            raw_inp = _contig(inp._data)
        else:
            raise ValueError("Unsupported FP8 recipe")
    else:
        raw_inp = _contig(inp)

    has_scale = fp8_scale is not None
    alloc_fn = torch.empty if (not has_pad or can_gap_zero) else torch.zeros
    output = alloc_fn((num_out_tokens, hidden_size), dtype=raw_inp.dtype, device=device)
    permuted_scale = (
        alloc_fn((num_out_tokens, scale_hidden_dim), dtype=fp8_scale.dtype, device=device)
        if has_scale
        else None
    )
    perm_probs = (
        alloc_fn((num_out_tokens,), dtype=probs_dtype, device=device)
        if has_probs
        else torch.empty(0, device=device)
    )

    row_bytes = hidden_size * raw_inp.element_size()
    scale_row_bytes = scale_hidden_dim * fp8_scale.element_size() if has_scale else 0

    if can_gap_zero and num_out_tokens > 0:
        aligned_gap = _is_16b_aligned(output, row_bytes)
        fn_zero = get_compiled_zero_padding_gaps(
            pad_dtype_str, probs_dtype_str, has_probs, has_scale, aligned_gap
        )
        fn_zero(
            output.view(torch.uint8).view(-1),
            permuted_scale.view(torch.uint8).view(-1) if has_scale else ws.dummy_1d(torch.uint8),
            perm_probs if has_probs else ws.dummy_1d(probs_dtype),
            base_ws,
            total_valid_ws,
            pad_c,
            num_experts,
            num_ctas_ws,
            num_out_tokens,
            row_bytes,
            scale_row_bytes,
            stream,
        )

    if num_tokens > 0 and num_out_tokens > 0 and row_bytes > 0:
        aligned = _is_16b_aligned(raw_inp, row_bytes) and _is_16b_aligned(output, row_bytes)
        fn_perm = get_compiled_permute_tokens(
            probs_dtype_str,
            pad_dtype_str,
            False,
            has_probs,
            has_scale,
            has_pad,
            aligned,
        )
        dummy_u8 = ws.dummy_1d(torch.uint8)
        fn_perm(
            raw_inp.view(torch.uint8).view(-1),
            row_id_map,
            probs_c if has_probs else ws.dummy_2d(probs_dtype),
            fp8_scale.view(torch.uint8).view(-1) if has_scale else dummy_u8,
            pad_c if has_pad else ws.dummy_1d(pad_dtype),
            output.view(torch.uint8).view(-1),
            permuted_scale.view(torch.uint8).view(-1) if has_scale else dummy_u8,
            perm_probs if has_probs else ws.dummy_1d(probs_dtype),
            num_tokens,
            num_experts,
            row_bytes,
            scale_row_bytes,
            (row_bytes + 4095) // 4096,
            stream,
        )

    if fp8:
        if per_tensor_recipe:
            output = Float8Tensor(
                data=output,
                fp8_dtype=fp8_dtype,
                fp8_scale_inv=fp8_scale_inv,
                shape=output.shape,
                dtype=fake_dtype,
            )
        elif blockwise_recipe:
            output = Float8BlockwiseQTensor(
                shape=output.shape,
                dtype=fake_dtype,
                rowwise_data=output,
                rowwise_scale_inv=permuted_scale.T.contiguous(),
                columnwise_data=None,
                columnwise_scale_inv=None,
                fp8_dtype=fp8_dtype,
                quantizer=None,
                is_2D_scaled=False,
                requires_grad=output.requires_grad,
            )
        elif mxfp8_recipe:
            output = MXFP8Tensor(
                shape=output.shape,
                dtype=fake_dtype,
                fp8_dtype=fp8_dtype,
                rowwise_data=output,
                rowwise_scale_inv=permuted_scale.contiguous(),
                columnwise_data=None,
                columnwise_scale_inv=None,
                quantizer=None,
                requires_grad=output.requires_grad,
                with_gemm_swizzled_scales=False,
            )

    return output, perm_probs


def try_moe_permute_mask_map_fwd(
    inp: torch.Tensor,
    routing_map: torch.Tensor,
    num_out_tokens: int,
    probs: Optional[torch.Tensor],
    pad_offsets: Optional[torch.Tensor],
    quantizer: Optional[MXFP8Quantizer] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Cooperative CuTeDSL fast path for te_moe::permute_mask_map_fwd (+ optional MXFP8 fusion)."""
    if not is_coop_cutlass_available() or inp.device.type != "cuda":
        return None
    if probs is not None and probs.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    num_tokens, hidden_size = inp.size()
    num_experts = routing_map.size(1)
    if num_experts <= 0 or num_experts > 1024:
        return None

    try:
        ws = _get_ws(inp.device)
        stream = torch.cuda.current_stream(inp.device).cuda_stream
        # When pad_offsets is provided, num_out_tokens includes padding rows, while capacity drop
        # is bounded by num_out_tokens (>= valid routed rows).
        row_id_map, base_ws, total_valid_ws, num_ctas = _build_mask_row_id_map(
            routing_map, num_tokens, num_experts, num_out_tokens, ws, stream
        )
        output, perm_probs = _permute_with_prebuilt_mask_map(
            inp,
            row_id_map,
            probs,
            pad_offsets,
            num_tokens,
            num_experts,
            num_out_tokens,
            hidden_size,
            base_ws=base_ws,
            total_valid_ws=total_valid_ws,
            num_ctas_ws=num_ctas,
            quantizer=quantizer,
        )
        return output, row_id_map, perm_probs
    except ValueError:
        # Propagate intentional validation errors (e.g. FP8 scale row mismatch).
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report_coop_fallback(f"moe_permute_mask_map_fwd failed: {exc}")
        return None


def try_moe_permute_mask_map_bwd(
    permuted_act_grad: torch.Tensor,
    permuted_probs_grad: Optional[torch.Tensor],
    row_id_map: torch.Tensor,
    pad_offsets: Optional[torch.Tensor],
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Cooperative CuTeDSL fast path for te_moe::permute_mask_map_bwd."""
    return _try_mask_unpermute_common(
        permuted_act_grad,
        row_id_map,
        merging_probs=None,
        permuted_probs=permuted_probs_grad,
        pad_offsets=pad_offsets,
        num_tokens=num_tokens,
        num_experts=num_experts,
        hidden_size=hidden_size,
    )


def try_moe_unpermute_mask_map_fwd(
    inp: torch.Tensor,
    row_id_map: torch.Tensor,
    merging_probs: Optional[torch.Tensor],
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
    pad_offsets: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Cooperative CuTeDSL fast path for te_moe::unpermute_mask_map_fwd."""
    res = _try_mask_unpermute_common(
        inp,
        row_id_map,
        merging_probs=merging_probs,
        permuted_probs=None,
        pad_offsets=pad_offsets,
        num_tokens=num_tokens,
        num_experts=num_experts,
        hidden_size=hidden_size,
    )
    return None if res is None else res[0]


def _try_mask_unpermute_common(
    inp: torch.Tensor,
    row_id_map: torch.Tensor,
    merging_probs: Optional[torch.Tensor],
    permuted_probs: Optional[torch.Tensor],
    pad_offsets: Optional[torch.Tensor],
    num_tokens: int,
    num_experts: int,
    hidden_size: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not is_coop_cutlass_available() or inp.device.type != "cuda":
        return None
    if inp.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    has_merging = merging_probs is not None
    has_unperm_probs = permuted_probs is not None
    probs_ref = merging_probs if has_merging else permuted_probs
    if probs_ref is not None and probs_ref.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return None

    try:
        # pylint: disable=import-outside-toplevel
        from transformer_engine.common.CuTeDSL.permutation import get_compiled_unpermute_fwd

        inp_c = _contig(inp)
        rm_c = _contig(row_id_map)
        mprobs_c = _contig(merging_probs) if has_merging else None
        pprobs_c = _contig(permuted_probs) if has_unperm_probs else None

        has_pad = pad_offsets is not None
        pad_c = _contig(pad_offsets) if has_pad else None
        if has_pad and pad_c.dtype not in (torch.int32, torch.int64):
            pad_c = pad_c.to(torch.int64)
        pad_dtype = pad_c.dtype if has_pad else torch.int64

        probs_dtype = probs_ref.dtype if probs_ref is not None else torch.float32
        output = torch.empty((num_tokens, hidden_size), dtype=inp_c.dtype, device=inp_c.device)
        unperm_probs = (
            torch.empty((num_tokens, num_experts), dtype=probs_dtype, device=inp_c.device)
            if has_unperm_probs
            else torch.empty(0, device=inp_c.device)
        )

        if num_tokens == 0 or hidden_size == 0:
            if has_unperm_probs and num_tokens > 0:
                unperm_probs.zero_()
            return output, unperm_probs

        ws = _get_ws(inp_c.device)
        stream = torch.cuda.current_stream(inp_c.device).cuda_stream

        vec = 8 if inp_c.element_size() == 2 else 4
        row_bytes = hidden_size * inp_c.element_size()
        aligned = (
            (hidden_size % vec == 0)
            and _is_16b_aligned(inp_c, row_bytes)
            and _is_16b_aligned(output, row_bytes)
        )
        tile_cols = 256 * (vec if aligned else 1)

        fn = get_compiled_unpermute_fwd(
            _TORCH_TO_STR[inp_c.dtype],
            _TORCH_TO_STR[probs_dtype],
            _TORCH_TO_STR[pad_dtype],
            False,
            has_merging,
            has_unperm_probs,
            has_pad,
            aligned,
        )
        fn(
            inp_c.view(-1),
            rm_c,
            mprobs_c if has_merging else ws.dummy_2d(probs_dtype),
            pprobs_c if has_unperm_probs else ws.dummy_1d(probs_dtype),
            pad_c if has_pad else ws.dummy_1d(pad_dtype),
            output.view(-1),
            unperm_probs if has_unperm_probs else ws.dummy_2d(probs_dtype),
            num_tokens,
            num_experts,
            hidden_size,
            (hidden_size + tile_cols - 1) // tile_cols,
            stream,
        )
        return output, unperm_probs
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report_coop_fallback(f"moe_unpermute_mask_map failed: {exc}")
        return None


def try_moe_unpermute_mask_map_bwd_with_probs(
    unpermuted_act_grad: torch.Tensor,
    row_id_map: torch.Tensor,
    fwd_input: torch.Tensor,
    merging_probs: torch.Tensor,
    pad_offsets: Optional[torch.Tensor],
    num_tokens: int,
    num_experts: int,
    num_permuted_tokens: int,
    hidden_size: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Cooperative batched-reduce CuTeDSL fast path for unpermute_mask_map_bwd_with_probs."""
    if not is_coop_cutlass_available() or unpermuted_act_grad.device.type != "cuda":
        return None
    if unpermuted_act_grad.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    if merging_probs.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    try:
        # pylint: disable=import-outside-toplevel
        from transformer_engine.common.CuTeDSL.permutation import (
            get_compiled_unpermute_bwd_with_probs,
            select_k_bucket,
        )

        dy_c = _contig(unpermuted_act_grad)
        x_c = _contig(fwd_input)
        rm_c = _contig(row_id_map)
        probs_c = _contig(merging_probs)
        has_pad = pad_offsets is not None
        pad_c = _contig(pad_offsets) if has_pad else None
        if has_pad and pad_c.dtype not in (torch.int32, torch.int64):
            pad_c = pad_c.to(torch.int64)
        pad_dtype = pad_c.dtype if has_pad else torch.int64

        alloc = torch.zeros if has_pad else torch.empty
        act_grad = alloc((num_permuted_tokens, hidden_size), dtype=dy_c.dtype, device=dy_c.device)
        probs_grad = torch.empty((num_tokens, num_experts), dtype=probs_c.dtype, device=dy_c.device)

        if num_tokens == 0 or hidden_size == 0:
            if num_tokens > 0:
                probs_grad.zero_()
            return act_grad, probs_grad

        ws = _get_ws(dy_c.device)
        stream = torch.cuda.current_stream(dy_c.device).cuda_stream

        vec = 8 if dy_c.element_size() == 2 else 4
        row_bytes = hidden_size * dy_c.element_size()
        aligned = (
            (hidden_size % vec == 0)
            and _is_16b_aligned(dy_c, row_bytes)
            and _is_16b_aligned(x_c, row_bytes)
            and _is_16b_aligned(act_grad, row_bytes)
        )
        # Estimate typical top-K per token from num_permuted_tokens // num_tokens.
        k_est = max(1, min(num_experts, (num_permuted_tokens + num_tokens - 1) // num_tokens))
        probs_str = _TORCH_TO_STR[probs_c.dtype]
        fn_bwd = get_compiled_unpermute_bwd_with_probs(
            _TORCH_TO_STR[dy_c.dtype],
            probs_str,
            probs_str,
            _TORCH_TO_STR[pad_dtype],
            False,
            has_pad,
            aligned,
            select_k_bucket(k_est),
        )
        fn_bwd(
            dy_c.view(-1),
            x_c.view(-1),
            rm_c,
            probs_c,
            pad_c if has_pad else ws.dummy_1d(pad_dtype),
            act_grad.view(-1),
            probs_grad,
            num_tokens,
            num_experts,
            hidden_size,
            stream,
        )
        return act_grad, probs_grad
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report_coop_fallback(f"moe_unpermute_mask_map_bwd_with_probs failed: {exc}")
        return None


def try_moe_unpermute_mask_map_bwd_no_probs(
    unpermuted_act_grad: torch.Tensor,
    row_id_map: torch.Tensor,
    pad_offsets: Optional[torch.Tensor],
    num_tokens: int,
    num_experts: int,
    num_permuted_tokens: int,
    hidden_size: int,
) -> Optional[torch.Tensor]:
    """Cooperative CuTeDSL fast path for te_moe::unpermute_mask_map_bwd_no_probs."""
    if not is_coop_cutlass_available() or unpermuted_act_grad.device.type != "cuda":
        return None

    try:
        output, _ = _permute_with_prebuilt_mask_map(
            unpermuted_act_grad,
            _contig(row_id_map),
            probs=None,
            pad_offsets=pad_offsets,
            num_tokens=num_tokens,
            num_experts=num_experts,
            num_out_tokens=num_permuted_tokens,
            hidden_size=hidden_size,
        )
        return output
    except ValueError:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report_coop_fallback(f"moe_unpermute_mask_map_bwd_no_probs failed: {exc}")
        return None


class _FusedPermuteQuantizeMaskMapFunc(torch.autograd.Function):
    """STE autograd wrapper for fused mask-map token permutation + MXFP8 quantization."""

    @staticmethod
    def forward(  # pylint: disable=missing-function-docstring
        ctx,
        inp: torch.Tensor,
        routing_map: torch.Tensor,
        num_out_tokens: int,
        probs: Optional[torch.Tensor],
        pad_offsets: Optional[torch.Tensor],
        quantizer: MXFP8Quantizer,
    ):
        ctx.empty_input = inp.numel() == 0
        ctx.num_experts = routing_map.size(1)
        ctx.num_tokens = inp.size(0)
        ctx.hidden_size = inp.size(1) if not ctx.empty_input else 0
        ctx.needs_inp_grad = inp.requires_grad
        ctx.needs_probs_grad = probs is not None and probs.requires_grad

        if ctx.empty_input:
            row_id_map = torch.empty(
                (0, routing_map.size(1) * 2 + 1), dtype=torch.int32, device=inp.device
            )
            perm_probs = torch.empty(
                0, dtype=probs.dtype if probs is not None else torch.float32, device=inp.device
            )
            q_out = quantizer(inp.clone())
            ctx.save_for_backward(row_id_map, pad_offsets)
            return q_out, row_id_map, perm_probs

        res = try_moe_permute_mask_map_fwd(
            inp, routing_map, num_out_tokens, probs, pad_offsets, quantizer=quantizer
        )
        if res is None:
            # Clean fallback: run standard permute op then quantizer.
            out_hp, row_id_map, perm_probs = torch.ops.te_moe.permute_mask_map_fwd(
                inp.detach(),
                routing_map,
                num_out_tokens,
                probs.detach() if probs is not None else None,
                pad_offsets,
            )
            q_out = quantizer(out_hp)
        else:
            q_out, row_id_map, perm_probs = res

        ctx.save_for_backward(row_id_map, pad_offsets)
        return q_out, row_id_map, perm_probs

    @staticmethod
    def backward(  # pylint: disable=missing-function-docstring
        ctx, grad_output, _grad_row_id_map, grad_permuted_probs
    ):
        if ctx.empty_input:
            probs_grad = (
                torch.zeros(
                    (ctx.num_tokens, ctx.num_experts),
                    dtype=grad_permuted_probs.dtype,
                    device=grad_permuted_probs.device,
                )
                if ctx.needs_probs_grad
                else None
            )
            return grad_output if ctx.needs_inp_grad else None, None, None, probs_grad, None, None

        if isinstance(grad_output, QuantizedTensor):
            grad_output = grad_output.dequantize()

        row_id_map, pad_offsets = ctx.saved_tensors
        probs_grad_input = (
            grad_permuted_probs
            if (grad_permuted_probs is not None and grad_permuted_probs.numel() > 0)
            else None
        )
        act_grad, probs_grad = torch.ops.te_moe.permute_mask_map_bwd(
            grad_output,
            probs_grad_input,
            row_id_map,
            pad_offsets,
            ctx.num_tokens,
            ctx.num_experts,
            ctx.hidden_size,
        )
        if not ctx.needs_inp_grad:
            act_grad = None
        if not ctx.needs_probs_grad or probs_grad.numel() == 0:
            probs_grad = None
        return act_grad, None, None, probs_grad, None, None


class _FusedPermuteQuantizeIndexMapFunc(torch.autograd.Function):
    """STE autograd wrapper for fused index-map token permutation + MXFP8 quantization."""

    @staticmethod
    def forward(  # pylint: disable=missing-function-docstring
        ctx,
        inp: torch.Tensor,
        index: torch.Tensor,
        num_out_tokens: int,
        max_token_num: int,
        quantizer: MXFP8Quantizer,
    ):
        ctx.empty_input = inp.numel() == 0
        ctx.num_tokens = index.size(0) if not ctx.empty_input else 0
        ctx.top_k = index.size(1) if not ctx.empty_input else 1
        ctx.needs_inp_grad = inp.requires_grad

        if ctx.empty_input:
            row_id_map = torch.empty(0, dtype=torch.int32, device=inp.device)
            ctx.save_for_backward(row_id_map)
            return quantizer(inp.clone()), row_id_map

        if (
            is_coop_cutlass_available()
            and inp.device.type == "cuda"
            and can_fuse_mxfp8_quantizer(inp, quantizer)
        ):
            try:
                # pylint: disable=import-outside-toplevel
                from transformer_engine.common.CuTeDSL.permutation import (
                    get_compiled_permute_quantize_mxfp8,
                )

                inp_c = _contig(inp)
                idx_c = index.to(torch.int32) if index.dtype != torch.int32 else index
                num_tokens, hidden_size = inp_c.shape
                top_k = idx_c.size(1)
                output_tokens = num_out_tokens if num_out_tokens > 0 else num_tokens * top_k

                ws = _get_ws(inp_c.device)
                stream = torch.cuda.current_stream(inp_c.device).cuda_stream
                row_id_map = _build_index_row_id_map(
                    idx_c, num_tokens, top_k, output_tokens, ws, stream
                )
                if row_id_map is not None:
                    out_u8 = torch.empty(
                        (output_tokens, hidden_size), dtype=torch.uint8, device=inp_c.device
                    )
                    scale_shape = quantizer.get_scale_shape(
                        (output_tokens, hidden_size), columnwise=False
                    )
                    scale_u8 = torch.zeros(scale_shape, dtype=torch.uint8, device=inp_c.device)

                    if output_tokens > 0 and hidden_size > 0:
                        num_sc = hidden_size // 32
                        pad_sc = scale_shape[1]
                        fn_pq = get_compiled_permute_quantize_mxfp8(
                            _TORCH_TO_STR[inp_c.dtype],
                            _FP8_DTYPE_TO_STR[quantizer.dtype],
                            "float32",
                            "int64",
                            True,
                            False,
                            False,
                            quantizer.optimize_for_gemm,
                        )
                        fn_pq(
                            inp_c,
                            row_id_map,
                            ws.dummy_2d(torch.float32),
                            ws.dummy_1d(torch.int64),
                            out_u8.view(-1),
                            scale_u8.view(-1),
                            ws.dummy_1d(torch.float32),
                            num_tokens,
                            top_k,
                            hidden_size,
                            num_sc,
                            pad_sc,
                            (pad_sc + 127) // 128,
                            stream,
                        )
                    q_out = _wrap_mxfp8_output(
                        out_u8, scale_u8, inp_c.dtype, quantizer, requires_grad=False
                    )
                    ctx.save_for_backward(row_id_map)
                    return q_out, row_id_map
            except Exception as exc:  # pylint: disable=broad-exception-caught
                report_coop_fallback(f"fused index_map MXFP8 failed: {exc}")

        out_hp, row_id_map = torch.ops.te_moe.permute_index_map(
            inp.detach(), index, num_out_tokens, max_token_num
        )
        ctx.save_for_backward(row_id_map)
        return quantizer(out_hp), row_id_map

    @staticmethod
    def backward(  # pylint: disable=missing-function-docstring
        ctx, grad_permuted_act, _grad_row_id_map
    ):
        if ctx.empty_input or not ctx.needs_inp_grad:
            return grad_permuted_act if ctx.empty_input else None, None, None, None, None
        if isinstance(grad_permuted_act, QuantizedTensor):
            grad_permuted_act = grad_permuted_act.dequantize()
        if not grad_permuted_act.is_contiguous():
            grad_permuted_act = grad_permuted_act.contiguous()
        (row_id_map,) = ctx.saved_tensors
        act_grad = torch.ops.te_moe.permute_index_map_bwd(
            grad_permuted_act, row_id_map, ctx.num_tokens, ctx.top_k
        )
        return act_grad, None, None, None, None


def moe_permute_and_quantize_mask_map(
    inp: torch.Tensor,
    routing_map: torch.Tensor,
    num_out_tokens: int,
    probs: Optional[torch.Tensor],
    pad_offsets: Optional[torch.Tensor],
    quantizer: Quantizer,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch mask-map token permutation with fused MXFP8 quantization (or fallback)."""
    if inp.device.type != "cuda" or not can_fuse_mxfp8_quantizer(inp, quantizer):
        out_hp, row_id_map, perm_probs = torch.ops.te_moe.permute_mask_map_fwd(
            inp, routing_map, num_out_tokens, probs, pad_offsets
        )
        return quantizer(out_hp), row_id_map, perm_probs
    if quantizer.internal and not (
        torch.is_grad_enabled()
        and (inp.requires_grad or (probs is not None and probs.requires_grad))
    ):
        res = try_moe_permute_mask_map_fwd(
            inp, routing_map, num_out_tokens, probs, pad_offsets, quantizer=quantizer
        )
        if res is not None:
            return res
        out_hp, row_id_map, perm_probs = torch.ops.te_moe.permute_mask_map_fwd(
            inp, routing_map, num_out_tokens, probs, pad_offsets
        )
        return quantizer(out_hp), row_id_map, perm_probs
    return _FusedPermuteQuantizeMaskMapFunc.apply(
        inp, routing_map, num_out_tokens, probs, pad_offsets, quantizer
    )


def moe_permute_and_quantize_index_map(
    inp: torch.Tensor,
    index: torch.Tensor,
    num_out_tokens: int,
    max_token_num: int,
    quantizer: Quantizer,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch index-map token permutation with fused MXFP8 quantization (or fallback)."""
    if index.dtype != torch.int32:
        import warnings  # pylint: disable=import-outside-toplevel

        warnings.warn(
            f"The data type of the input `index` of Permute is {index.dtype}! "
            "The recommended type is torch.int32."
        )
        index = index.to(torch.int32)
    if inp.device.type != "cuda" or not can_fuse_mxfp8_quantizer(inp, quantizer):
        out_hp, row_id_map = torch.ops.te_moe.permute_index_map(
            inp, index, num_out_tokens, max_token_num
        )
        return quantizer(out_hp), row_id_map
    if quantizer.internal and not (torch.is_grad_enabled() and inp.requires_grad):
        return _FusedPermuteQuantizeIndexMapFunc.forward(
            type("_DummyCtx", (), {"save_for_backward": lambda *a: None})(),
            inp,
            index,
            num_out_tokens,
            max_token_num,
            quantizer,
        )
    return _FusedPermuteQuantizeIndexMapFunc.apply(
        inp, index, num_out_tokens, max_token_num, quantizer
    )
