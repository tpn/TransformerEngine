# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""PyTorch autograd and dispatch wrapper for CuTeDSL Tensor Core + cuda.coop.cutlass MoE router."""

import os
from typing import Optional, Tuple

import torch
import transformer_engine_torch as tex

from transformer_engine.common.CuTeDSL import coop_utils
from .permutation import moe_permute, moe_permute_and_pad_with_probs
from .router import RoutingMapFormat, fused_topk_with_score_function
from .tensor import Quantizer

_TORCH_TO_CUTE_DTYPE = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def _is_16b_row_aligned(t: torch.Tensor) -> bool:
    """Check 16-byte base pointer and row-stride alignment required for 16B cp.async."""
    if t.data_ptr() % 16 != 0:
        return False
    if t.dim() == 2 and (t.stride(0) * t.element_size()) % 16 != 0:
        return False
    return True


def _passes_router_occupancy_threshold(
    device: torch.device,
    num_tokens: int,
    num_experts: int,
) -> bool:
    """Gate wide-expert (E >= 256) non-Split-K router GEMM on SM occupancy.

    For ``E <= 128`` or small-batch decode (``T <= 16``, 1 CTA/token), the fused
    Tensor Core + ``cuda.coop.cutlass`` router wins across all tested GPUs. For
    ``E >= 256`` at moderate token counts where ``T // 64 < sm_count``, Split-K
    cuBLAS achieves higher SM utilization unless ``NVTE_COOP_ROUTER_FORCE=1`` or
    ``NVTE_COOP_ROUTER_AUTO_THRESHOLD=0`` is set.
    """
    if num_experts <= 128 or num_tokens <= 16:
        return True
    if os.environ.get("NVTE_COOP_ROUTER_FORCE", "0") == "1":
        return True
    if os.environ.get("NVTE_REPORT_COOP_FALLBACK", "") == "ERROR":
        return True
    if os.environ.get("NVTE_COOP_ROUTER_AUTO_THRESHOLD", "1") == "0":
        return True
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    return (num_tokens // 64) >= sm_count


def can_use_fused_router_gemm(
    tokens: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    score_function: str,
    expert_bias: Optional[torch.Tensor] = None,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
) -> bool:
    """Return whether the Tensor Core + cuda.coop.cutlass fused router GEMM supports these args."""
    if not coop_utils.is_coop_cutlass_available():
        return False
    if not tokens.is_cuda or not router_weight.is_cuda:
        return False
    if tokens.dtype not in (torch.bfloat16, torch.float16):
        return False
    if router_weight.dtype != tokens.dtype:
        return False
    if tokens.dim() != 2 or router_weight.dim() != 2:
        return False
    num_experts, hidden_size = router_weight.shape
    if tokens.shape[1] != hidden_size:
        return False
    if hidden_size < 16 or (hidden_size % 8) != 0:
        return False
    if num_experts < 2 or num_experts > 512:
        return False
    if topk < 1 or topk > 32 or topk > num_experts:
        return False
    if score_function not in ("sigmoid", "softmax"):
        return False
    if num_groups is not None or group_topk is not None:
        return False
    if expert_bias is not None:
        if score_function != "sigmoid":
            return False
        if not expert_bias.is_cuda or expert_bias.numel() != num_experts:
            return False
        if expert_bias.dtype not in _TORCH_TO_CUTE_DTYPE:
            return False
    cc = coop_utils.get_device_compute_capability()
    if cc is None or cc[0] < 9:
        return False
    if not _passes_router_occupancy_threshold(
        tokens.device, int(tokens.shape[0]), int(num_experts)
    ):
        return False
    return True


def _run_fused_router_gemm_fwd(
    tokens: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    use_pre_softmax: bool,
    scaling_factor: float,
    score_function: str,
    expert_bias: Optional[torch.Tensor],
    compact_output: bool,
    save_intermediate: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Launch the compiled CuTeDSL Tensor Core + cuda.coop.cutlass router kernel."""
    from tvm_ffi import from_dlpack  # pylint: disable=import-outside-toplevel
    from transformer_engine.common.CuTeDSL.router import (  # pylint: disable=import-outside-toplevel
        get_compiled_fused_router_gemm,
        get_compiled_small_batch_router_topk,
        router_expert_tier,
        router_k_bucket,
    )

    tokens_c = (
        tokens if (tokens.is_contiguous() and _is_16b_row_aligned(tokens)) else tokens.contiguous()
    )
    weight_c = (
        router_weight
        if (router_weight.is_contiguous() and _is_16b_row_aligned(router_weight))
        else router_weight.contiguous()
    )
    num_tokens, hidden_size = tokens_c.shape
    num_experts = weight_c.shape[0]
    in_dtype_str = _TORCH_TO_CUTE_DTYPE[tokens_c.dtype]
    prob_dtype_str = in_dtype_str

    has_bias = expert_bias is not None
    if has_bias:
        bias_c = expert_bias.contiguous()
        bias_dtype_str = _TORCH_TO_CUTE_DTYPE[bias_c.dtype]
    else:
        bias_c = torch.empty((1,), device=tokens_c.device, dtype=torch.float32)
        bias_dtype_str = "float32"

    score_mode = (
        "sigmoid"
        if score_function == "sigmoid"
        else ("pre_softmax" if use_pre_softmax else "post_softmax")
    )
    e_tier = router_expert_tier(num_experts)
    k_bucket = router_k_bucket(topk)

    if compact_output:
        probs = torch.empty((num_tokens, topk), device=tokens_c.device, dtype=tokens_c.dtype)
        routing_out = torch.empty((num_tokens, topk), device=tokens_c.device, dtype=torch.int32)
    else:
        probs = torch.empty((num_tokens, num_experts), device=tokens_c.device, dtype=tokens_c.dtype)
        routing_out = torch.empty(
            (num_tokens, num_experts), device=tokens_c.device, dtype=torch.uint8
        )

    tokens_per_expert = torch.zeros((num_experts,), device=tokens_c.device, dtype=torch.int32)
    stream_ptr = torch.cuda.current_stream(tokens_c.device).cuda_stream

    if num_tokens == 0:
        routing_ret = routing_out if compact_output else routing_out.view(torch.bool)
        inter_ret = (
            torch.empty((0, num_experts), device=tokens_c.device, dtype=torch.float32)
            if save_intermediate
            else None
        )
        return probs, routing_ret, tokens_per_expert, inter_ret

    if num_tokens <= 16 and not save_intermediate:
        fn_small = get_compiled_small_batch_router_topk(
            in_dtype_str,
            prob_dtype_str,
            bias_dtype_str,
            e_tier,
            score_mode,
            has_bias,
            compact_output,
        )
        fn_small(
            from_dlpack(tokens_c),
            from_dlpack(weight_c),
            from_dlpack(bias_c),
            from_dlpack(probs),
            from_dlpack(routing_out),
            from_dlpack(tokens_per_expert),
            int(num_tokens),
            int(num_experts),
            int(hidden_size),
            int(topk),
            float(scaling_factor),
            stream_ptr,
        )
        routing_ret = routing_out if compact_output else routing_out.view(torch.bool)
        return probs, routing_ret, tokens_per_expert, None

    if save_intermediate:
        inter = torch.empty((num_tokens, num_experts), device=tokens_c.device, dtype=torch.float32)
    else:
        inter = torch.empty((1, 1), device=tokens_c.device, dtype=torch.float32)

    use_tcgen05 = coop_utils.has_tcgen05_tmem()
    fn_gemm = get_compiled_fused_router_gemm(
        in_dtype_str,
        prob_dtype_str,
        bias_dtype_str,
        e_tier,
        k_bucket,
        score_mode,
        has_bias,
        compact_output,
        save_intermediate,
        use_tcgen05,
    )
    fn_gemm(
        from_dlpack(tokens_c),
        from_dlpack(weight_c),
        from_dlpack(bias_c),
        from_dlpack(probs),
        from_dlpack(routing_out),
        from_dlpack(tokens_per_expert),
        from_dlpack(inter),
        int(num_tokens),
        int(num_experts),
        int(hidden_size),
        int(topk),
        float(scaling_factor),
        stream_ptr,
    )
    routing_ret = routing_out if compact_output else routing_out.view(torch.bool)
    return probs, routing_ret, tokens_per_expert, (inter if save_intermediate else None)


class _FusedRouterGemmTopkFunc(torch.autograd.Function):
    """Autograd Function for fused Tensor Core MoE router GEMM + Top-K + expert histogram."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        router_weight: torch.Tensor,
        topk: int,
        use_pre_softmax: bool,
        scaling_factor: float,
        score_function: str,
        expert_bias: Optional[torch.Tensor],
        compact_output: bool,
    ):
        # pylint: disable=missing-function-docstring
        need_bwd = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        probs, routing_out, tokens_per_expert, inter = _run_fused_router_gemm_fwd(
            tokens,
            router_weight,
            topk,
            use_pre_softmax,
            scaling_factor,
            score_function,
            expert_bias,
            compact_output,
            save_intermediate=need_bwd,
        )
        ctx.mark_non_differentiable(routing_out, tokens_per_expert)
        ctx.need_bwd = need_bwd
        ctx.topk = topk
        ctx.use_pre_softmax = use_pre_softmax
        ctx.scaling_factor = scaling_factor
        ctx.score_function = score_function
        ctx.compact_output = compact_output
        if need_bwd:
            assert inter is not None
            ctx.save_for_backward(tokens, router_weight, routing_out, inter)
        return probs, routing_out, tokens_per_expert

    @staticmethod
    def backward(ctx, grad_probs, _grad_routing, _grad_tpe):
        # pylint: disable=missing-function-docstring
        if not ctx.need_bwd:
            return None, None, None, None, None, None, None, None
        tokens, router_weight, routing_out, inter = ctx.saved_tensors
        num_tokens = tokens.shape[0]
        num_experts = router_weight.shape[0]

        if ctx.compact_output:
            # Scatter compact [T, K] grad_probs into dense [T, E] for TE's router backward kernel
            grad_probs_dense = torch.zeros(
                (num_tokens, num_experts), device=grad_probs.device, dtype=tokens.dtype
            )
            grad_probs_dense.scatter_(1, routing_out.long(), grad_probs.to(tokens.dtype))
        else:
            grad_probs_dense = grad_probs.to(tokens.dtype).contiguous()

        grad_logits = torch.empty(
            (num_tokens, num_experts), device=tokens.device, dtype=tokens.dtype
        )
        tex.fused_topk_with_score_function_bwd(
            routing_out,
            inter,
            grad_probs_dense,
            grad_logits,
            ctx.topk,
            ctx.use_pre_softmax,
            ctx.scaling_factor,
            ctx.score_function,
            ctx.compact_output,
            int(RoutingMapFormat.BYTEMAP),
        )
        grad_tokens = grad_logits @ router_weight if tokens.requires_grad else None
        grad_weight = grad_logits.t() @ tokens if router_weight.requires_grad else None
        return grad_tokens, grad_weight, None, None, None, None, None, None


def fused_router_gemm_topk_with_score_function(
    tokens: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    use_pre_softmax: bool = False,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    score_function: str = "sigmoid",
    expert_bias: Optional[torch.Tensor] = None,
    compact_output: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused MoE router projection GEMM + score function + Top-K + expert histogram.

    On Blackwell / Vera Rubin datacenter GPUs (SM 10.0 / 10.3 / 10.7) uses ``tcgen05`` + ``TMEM``
    so ``[T, E]`` router logits remain in Tensor Memory and registers without an HBM round-trip;
    on SM 12.0 / 12.1 uses ``warp.MmaF16BF16Op`` Tensor Cores with the same ``cuda.coop.cutlass``
    epilogue. Falls back cleanly to ``torch.nn.functional.linear`` +
    :func:`fused_topk_with_score_function` whenever ``cuda.coop.cutlass`` is disabled or
    arguments fall outside the fused kernel's envelope.

    Returns ``(probs, routing_output, tokens_per_expert)``.
    """
    eff_scale = 1.0 if scaling_factor is None else float(scaling_factor)
    orig_shape = tokens.shape
    tokens_2d = tokens.reshape(-1, orig_shape[-1])

    if can_use_fused_router_gemm(
        tokens_2d,
        router_weight,
        topk=topk,
        score_function=score_function,
        expert_bias=expert_bias,
        num_groups=num_groups,
        group_topk=group_topk,
    ):
        try:
            probs, routing_out, tokens_per_expert = _FusedRouterGemmTopkFunc.apply(
                tokens_2d,
                router_weight,
                topk,
                use_pre_softmax,
                eff_scale,
                score_function,
                expert_bias,
                compact_output,
            )
            if len(orig_shape) > 2:
                lead = orig_shape[:-1]
                probs = probs.reshape(*lead, probs.shape[-1])
                routing_out = routing_out.reshape(*lead, routing_out.shape[-1])
            return probs, routing_out, tokens_per_expert
        except Exception as exc:  # pylint: disable=broad-exception-caught
            coop_utils.report_coop_fallback(f"fused_router_gemm_topk fallback: {exc}")

    # Baseline fallback: unfused GEMM -> fused_topk_with_score_function -> histogram
    logits = torch.nn.functional.linear(tokens_2d, router_weight)
    num_experts = router_weight.shape[0]
    if compact_output:
        topk_idx_buf = torch.empty(
            (tokens_2d.shape[0], topk), device=tokens.device, dtype=torch.int32
        )
        probs_dense, topk_idx = fused_topk_with_score_function(
            logits,
            topk=topk,
            use_pre_softmax=use_pre_softmax,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=eff_scale,
            score_function=score_function,
            expert_bias=expert_bias,
            topk_indices=topk_idx_buf,
        )
        probs_compact = torch.gather(probs_dense, 1, topk_idx.long())
        tpe = torch.bincount(topk_idx.reshape(-1), minlength=num_experts).to(torch.int32)
        if len(orig_shape) > 2:
            lead = orig_shape[:-1]
            probs_compact = probs_compact.reshape(*lead, topk)
            topk_idx = topk_idx.reshape(*lead, topk)
        return probs_compact, topk_idx, tpe

    probs_dense, routing_map = fused_topk_with_score_function(
        logits,
        topk=topk,
        use_pre_softmax=use_pre_softmax,
        num_groups=num_groups,
        group_topk=group_topk,
        scaling_factor=eff_scale,
        score_function=score_function,
        expert_bias=expert_bias,
    )
    tpe = routing_map.to(torch.int32).sum(dim=0)
    if len(orig_shape) > 2:
        lead = orig_shape[:-1]
        probs_dense = probs_dense.reshape(*lead, num_experts)
        routing_map = routing_map.reshape(*lead, num_experts)
    return probs_dense, routing_map, tpe


def fused_moe_router_and_permute(
    tokens: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    *,
    align_size: Optional[int] = None,
    quantizer: Optional[Quantizer] = None,
    use_pre_softmax: bool = False,
    scaling_factor: Optional[float] = None,
    score_function: str = "sigmoid",
    expert_bias: Optional[torch.Tensor] = None,
):
    """End-to-end MoE dispatch: Tensor Core Router GEMM + Top-K/Histogram + Permute (+ Pad + MXFP8).

    Combines ``tcgen05``/``warp.Mma`` Tensor Core router GEMM + ``cuda.coop.cutlass`` Top-K and
    ``coop.histogram`` directly with cooperative ``moe_permute_and_pad_with_probs`` (when
    ``align_size`` is provided) or ``moe_permute_with_probs`` (with ``map_type='index'`` compact
    routing when unpadded), including fused single-read register ``MXFP8`` quantization.
    """
    if align_size is not None:
        probs, routing_map, tokens_per_expert = fused_router_gemm_topk_with_score_function(
            tokens,
            router_weight,
            topk=topk,
            use_pre_softmax=use_pre_softmax,
            scaling_factor=scaling_factor,
            score_function=score_function,
            expert_bias=expert_bias,
            compact_output=False,
        )
        permuted, permuted_probs, row_id_map, pad_offsets, permuted_scale = (
            moe_permute_and_pad_with_probs(
                tokens,
                probs,
                routing_map,
                tokens_per_expert,
                align_size=align_size,
                quantizer=quantizer,
            )
        )
        return (
            permuted,
            permuted_probs,
            row_id_map,
            pad_offsets,
            tokens_per_expert,
            permuted_scale,
        )

    probs_compact, topk_indices, tokens_per_expert = fused_router_gemm_topk_with_score_function(
        tokens,
        router_weight,
        topk=topk,
        use_pre_softmax=use_pre_softmax,
        scaling_factor=scaling_factor,
        score_function=score_function,
        expert_bias=expert_bias,
        compact_output=True,
    )
    permuted, row_id_map = moe_permute(
        tokens,
        topk_indices,
        num_out_tokens=tokens.shape[0] * topk,
        map_type="index",
        quantizer=quantizer,
    )
    return permuted, probs_compact, row_id_map, tokens_per_expert
