# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Benchmark cuda.coop.cutlass CuTeDSL MoE permutation, padding, MXFP8 fusion, and unpermute.

Compares Transformer Engine's baseline CUDA C++ / Triton permutation + MXFP8 quantization
pipelines against the cooperative CuTeDSL (`cuda.coop.cutlass`) implementation across
representative Hopper and Blackwell MoE configurations (64-512 experts, top-2 to top-8,
hidden sizes 2048-8192).
"""

import argparse
from importlib.metadata import version
import json
import os
import time
from typing import Callable, Dict, List, Tuple

import torch

import transformer_engine.pytorch as te  # noqa: F401  # pylint: disable=unused-import
from transformer_engine.common.CuTeDSL import coop_utils
from transformer_engine.common.CuTeDSL.utils import device_compute_capability
from transformer_engine.pytorch import (
    MXFP8Quantizer,
    fused_moe_router_and_permute,
    fused_router_gemm_topk_with_score_function,
    moe_permute,
    moe_permute_and_pad_with_probs,
    moe_permute_with_probs,
    moe_unpermute,
)
from transformer_engine.pytorch.router import fused_topk_with_score_function

DEFAULT_SHAPES: List[Tuple[str, int, int, int, int, int]] = [
    # (label, num_tokens, num_experts, top_k, hidden_size, align_size)
    ("MoE-64E-K2-H2048", 4096, 64, 2, 2048, 128),
    ("MoE-64E-K6-H4096", 4096, 64, 6, 4096, 128),
    ("MoE-128E-K4-H4096", 4096, 128, 4, 4096, 128),
    ("Qwen3-128E-K8-H4096", 4096, 128, 8, 4096, 128),
    ("DeepSeekV3-256E-K8-H7168-T2k", 2048, 256, 8, 7168, 128),
    ("DeepSeekV3-256E-K8-H7168-T4k", 4096, 256, 8, 7168, 128),
    ("Sparse-512E-K8-H4096", 2048, 512, 8, 4096, 128),
    ("Frontier-512E-K8-H8192", 2048, 512, 8, 8192, 128),
]


def _time_cuda_us(fn: Callable[[], object], warmup: int = 15, iters: int = 50) -> float:
    """Measure steady-state median GPU execution latency in microseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    samples_us = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends))
    return samples_us[len(samples_us) // 2]


def _make_routing(
    num_tokens: int, num_experts: int, top_k: int, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic top-k indices, boolean mask map, normalized probs, and CPU counts."""
    torch.manual_seed(2026)
    scores = torch.randn((num_tokens, num_experts), device="cuda", dtype=torch.float32)
    _, indices = torch.topk(scores, k=top_k, dim=-1)
    indices = indices.to(torch.int32).contiguous()

    routing_map = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device="cuda")
    routing_map.scatter_(1, indices.long(), True)

    probs_f32 = torch.softmax(torch.gather(scores, 1, indices.long()), dim=-1)
    probs_mask = torch.zeros((num_tokens, num_experts), dtype=dtype, device="cuda")
    probs_mask.scatter_(1, indices.long(), probs_f32.to(dtype))

    tpe_cpu = routing_map.sum(dim=0).cpu()
    return indices, routing_map, probs_f32.contiguous(), probs_mask.contiguous(), tpe_cpu


def benchmark_shape(
    label: str,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    align_size: int,
    warmup: int,
    iters: int,
    check_mxfp8: bool,
) -> Dict[str, object]:
    """Validate correctness and benchmark baseline vs cuda.coop.cutlass for one MoE shape."""
    dtype = torch.bfloat16
    indices, routing_map, probs_idx, probs_mask, tpe_cpu = _make_routing(
        num_tokens, num_experts, top_k, dtype
    )
    x = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    dy_tokens = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")

    row: Dict[str, object] = {
        "label": label,
        "T": num_tokens,
        "E": num_experts,
        "K": top_k,
        "H": hidden_size,
        "align": align_size,
    }

    # 0. Tensor Core Fused MoE Router GEMM + Score + Top-K + coop.histogram (tcgen05 TMEM / warp.Mma)
    router_w = torch.randn((num_experts, hidden_size), dtype=dtype, device="cuda") * 0.15
    router_bias = torch.randn((num_experts,), dtype=torch.float32, device="cuda") * 0.02

    def base_router_compact():
        logits = torch.nn.functional.linear(x, router_w)
        idx_buf = torch.empty((num_tokens, top_k), device="cuda", dtype=torch.int32)
        p_dense, idx_out = fused_topk_with_score_function(
            logits, top_k, False, None, None, 2.5, "sigmoid", router_bias, topk_indices=idx_buf
        )
        p_comp = torch.gather(p_dense, 1, idx_out.long())
        tpe_out = torch.bincount(idx_out.reshape(-1), minlength=num_experts).to(torch.int32)
        return p_comp, idx_out, tpe_out

    def coop_router_compact():
        return fused_router_gemm_topk_with_score_function(
            x,
            router_w,
            top_k,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=router_bias,
            compact_output=True,
        )

    def base_router_mask():
        logits = torch.nn.functional.linear(x, router_w)
        p_dense, rmap_out = fused_topk_with_score_function(
            logits, top_k, False, None, None, 2.5, "sigmoid", router_bias
        )
        tpe_out = rmap_out.to(torch.int32).sum(dim=0)
        return p_dense, rmap_out, tpe_out

    def coop_router_mask():
        return fused_router_gemm_topk_with_score_function(
            x,
            router_w,
            top_k,
            scaling_factor=2.5,
            score_function="sigmoid",
            expert_bias=router_bias,
            compact_output=False,
        )

    with torch.no_grad():
        coop_utils.set_coop_cutlass_enabled(True)
        t_rc0 = time.perf_counter()
        rc_p_got, rc_i_got, rc_tpe_got = coop_router_compact()
        rm_p_got, rm_m_got, rm_tpe_got = coop_router_mask()
        torch.cuda.synchronize()
        row["router_tc_compile_ms"] = round((time.perf_counter() - t_rc0) * 1e3, 1)

        # Validate against exact IEEE FP64->FP32 router reference (accounting for <1e-5 boundary ties)
        logits_fp32_ref = (x.double() @ router_w.double().t()).float()
        pr_fp32_ref, rm_fp32_ref = fused_topk_with_score_function(
            logits_fp32_ref, top_k, False, None, None, 2.5, "sigmoid", router_bias
        )
        assert int(rm_m_got.sum().item()) == num_tokens * top_k
        assert torch.equal(rm_tpe_got, rm_m_got.to(torch.int32).sum(dim=0))
        assert torch.equal(rc_tpe_got, rm_tpe_got)
        sel_ref = torch.sigmoid(logits_fp32_ref) + router_bias
        got_score_sum = (sel_ref * rm_m_got.float()).sum(dim=-1)
        ref_score_sum = (sel_ref * rm_fp32_ref.float()).sum(dim=-1)
        torch.testing.assert_close(got_score_sum, ref_score_sum, rtol=1e-4, atol=2e-4)
        exact_rows = (rm_m_got == rm_fp32_ref).all(dim=-1)
        assert float(exact_rows.float().mean().item()) >= 0.98
        torch.testing.assert_close(
            rm_p_got[exact_rows], pr_fp32_ref[exact_rows].to(dtype), rtol=1e-2, atol=1e-3
        )
        del logits_fp32_ref, pr_fp32_ref, rm_fp32_ref, sel_ref, rc_p_got, rc_i_got

        coop_utils.set_coop_cutlass_enabled(False)
        rc_base_us = _time_cuda_us(base_router_compact, warmup=warmup, iters=iters)
        rm_base_us = _time_cuda_us(base_router_mask, warmup=warmup, iters=iters)

        coop_utils.set_coop_cutlass_enabled(True)
        rc_coop_us = _time_cuda_us(coop_router_compact, warmup=warmup, iters=iters)
        rm_coop_us = _time_cuda_us(coop_router_mask, warmup=warmup, iters=iters)

        row["router_compact_base_us"] = round(rc_base_us, 1)
        row["router_compact_coop_us"] = round(rc_coop_us, 1)
        row["router_compact_speedup"] = round(rc_base_us / rc_coop_us, 2)
        row["router_mask_base_us"] = round(rm_base_us, 1)
        row["router_mask_coop_us"] = round(rm_coop_us, 1)
        row["router_mask_speedup"] = round(rm_base_us / rm_coop_us, 2)

        if check_mxfp8:
            q_e2e = MXFP8Quantizer(
                fp8_dtype=te.DType.kFloat8E4M3,
                rowwise=True,
                columnwise=False,
            )
            q_e2e.optimize_for_gemm = True

            def base_e2e_mxfp8():
                p_d, r_m, tpe_d = base_router_mask()
                out_hp, p_p, rm_id, pad_o, _ = moe_permute_and_pad_with_probs(
                    x, p_d, r_m, tpe_d, align_size
                )
                return q_e2e(out_hp), p_p, rm_id, pad_o

            def coop_e2e_mxfp8():
                return fused_moe_router_and_permute(
                    x,
                    router_w,
                    topk=top_k,
                    align_size=align_size,
                    quantizer=q_e2e,
                    score_function="sigmoid",
                    scaling_factor=2.5,
                    expert_bias=router_bias,
                )

            coop_utils.set_coop_cutlass_enabled(False)
            e2e_base_us = _time_cuda_us(base_e2e_mxfp8, warmup=warmup, iters=iters)
            coop_utils.set_coop_cutlass_enabled(True)
            e2e_coop_us = _time_cuda_us(coop_e2e_mxfp8, warmup=warmup, iters=iters)
            row["e2e_mxfp8_base_us"] = round(e2e_base_us, 1)
            row["e2e_mxfp8_coop_us"] = round(e2e_coop_us, 1)
            row["e2e_mxfp8_speedup"] = round(e2e_base_us / e2e_coop_us, 2)

    del router_w, router_bias, rm_p_got, rm_m_got, rm_tpe_got, rc_tpe_got
    torch.cuda.empty_cache()

    # 1. Fused Permute + Align-Pad + MXFP8 Quantization (with GEMM-swizzled scales)
    if check_mxfp8:
        q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=False)
        q.optimize_for_gemm = True

        def base_mxfp8():
            out_hp, p_probs, rm, pad_off, target_tpe = moe_permute_and_pad_with_probs(
                x, probs_mask, routing_map, tpe_cpu, align_size
            )
            return q(out_hp), p_probs, rm, pad_off, target_tpe

        def coop_mxfp8():
            return moe_permute_and_pad_with_probs(
                x, probs_mask, routing_map, tpe_cpu, align_size, quantizer=q
            )

        coop_utils.set_coop_cutlass_enabled(False)
        q_ref, pp_ref, _, _, _ = base_mxfp8()

        coop_utils.set_coop_cutlass_enabled(True)
        t0 = time.perf_counter()
        q_got, pp_got, _, _, _ = coop_mxfp8()
        torch.cuda.synchronize()
        compile_ms = (time.perf_counter() - t0) * 1e3

        assert torch.equal(q_got._rowwise_data, q_ref._rowwise_data)
        assert torch.equal(q_got._rowwise_scale_inv, q_ref._rowwise_scale_inv)
        assert torch.equal(pp_got, pp_ref)
        m_padded = q_got.shape[0]
        del q_ref, q_got, pp_ref, pp_got

        coop_utils.set_coop_cutlass_enabled(False)
        base_mxfp8_us = _time_cuda_us(base_mxfp8, warmup=warmup, iters=iters)
        coop_utils.set_coop_cutlass_enabled(True)
        coop_mxfp8_us = _time_cuda_us(coop_mxfp8, warmup=warmup, iters=iters)

        row["M_padded"] = m_padded
        row["mxfp8_compile_ms"] = round(compile_ms, 1)
        row["mxfp8_base_us"] = round(base_mxfp8_us, 1)
        row["mxfp8_coop_us"] = round(coop_mxfp8_us, 1)
        row["mxfp8_speedup"] = round(base_mxfp8_us / coop_mxfp8_us, 2)

    # 2. BF16 Mask-Map Permute + Align-Pad Forward & Unpermute Backward (coop.reduce_batched)
    coop_utils.set_coop_cutlass_enabled(False)
    perm_ref, _, rm_ref, pad_ref, _ = moe_permute_and_pad_with_probs(
        x, probs_mask, routing_map, tpe_cpu, align_size
    )
    coop_utils.set_coop_cutlass_enabled(True)
    perm_got, _, rm_got, pad_got, _ = moe_permute_and_pad_with_probs(
        x, probs_mask, routing_map, tpe_cpu, align_size
    )
    assert torch.equal(perm_got, perm_ref)

    coop_utils.set_coop_cutlass_enabled(False)
    pad_fwd_base_us = _time_cuda_us(
        lambda: moe_permute_and_pad_with_probs(x, probs_mask, routing_map, tpe_cpu, align_size),
        warmup=warmup,
        iters=iters,
    )
    coop_utils.set_coop_cutlass_enabled(True)
    pad_fwd_coop_us = _time_cuda_us(
        lambda: moe_permute_and_pad_with_probs(x, probs_mask, routing_map, tpe_cpu, align_size),
        warmup=warmup,
        iters=iters,
    )
    row["mask_pad_fwd_base_us"] = round(pad_fwd_base_us, 1)
    row["mask_pad_fwd_coop_us"] = round(pad_fwd_coop_us, 1)
    row["mask_pad_fwd_speedup"] = round(pad_fwd_base_us / pad_fwd_coop_us, 2)

    # Mask-map unpermute backward with merging_probs + pad_offsets
    def _bench_mask_unperm_bwd(enable_coop: bool, rm_tensor: torch.Tensor, pad_tensor):
        coop_utils.set_coop_cutlass_enabled(enable_coop)
        u_in = perm_got.detach().requires_grad_(True)
        p_in = probs_mask.detach().requires_grad_(True)
        out = moe_unpermute(
            u_in,
            rm_tensor,
            merging_probs=p_in,
            restore_shape=x.shape,
            map_type="mask",
            pad_offsets=pad_tensor,
        )
        torch.cuda.synchronize()

        def _bwd():
            u_in.grad = None
            p_in.grad = None
            out.backward(dy_tokens, retain_graph=True)

        us = _time_cuda_us(_bwd, warmup=warmup, iters=iters)
        dx, dp = u_in.grad.detach().clone(), p_in.grad.detach().clone()
        return us, dx, dp

    mask_bwd_base_us, dx_m_ref, dp_m_ref = _bench_mask_unperm_bwd(False, rm_ref, pad_ref)
    mask_bwd_coop_us, dx_m_got, dp_m_got = _bench_mask_unperm_bwd(True, rm_got, pad_got)
    torch.testing.assert_close(dx_m_got, dx_m_ref, rtol=2e-2, atol=1e-5)
    torch.testing.assert_close(dp_m_got.float(), dp_m_ref.float(), rtol=2e-2, atol=1e-2)
    del perm_ref, perm_got, dx_m_ref, dx_m_got, dp_m_ref, dp_m_got

    row["mask_unperm_bwd_base_us"] = round(mask_bwd_base_us, 1)
    row["mask_unperm_bwd_coop_us"] = round(mask_bwd_coop_us, 1)
    row["mask_unperm_bwd_speedup"] = round(mask_bwd_base_us / mask_bwd_coop_us, 2)

    # 2b. Unpadded Mask-Map Permute Forward & Unpermute Backward (isolating kernel without pad zero)
    num_out = num_tokens * top_k
    coop_utils.set_coop_cutlass_enabled(False)
    mp_ref, _, mp_rm_ref = moe_permute_with_probs(x, probs_mask, routing_map, num_out)
    mp_fwd_base_us = _time_cuda_us(
        lambda: moe_permute_with_probs(x, probs_mask, routing_map, num_out),
        warmup=warmup,
        iters=iters,
    )
    coop_utils.set_coop_cutlass_enabled(True)
    mp_got, _, mp_rm_got = moe_permute_with_probs(x, probs_mask, routing_map, num_out)
    assert torch.equal(mp_got, mp_ref)
    mp_fwd_coop_us = _time_cuda_us(
        lambda: moe_permute_with_probs(x, probs_mask, routing_map, num_out),
        warmup=warmup,
        iters=iters,
    )
    del mp_ref
    row["mask_fwd_base_us"] = round(mp_fwd_base_us, 1)
    row["mask_fwd_coop_us"] = round(mp_fwd_coop_us, 1)
    row["mask_fwd_speedup"] = round(mp_fwd_base_us / mp_fwd_coop_us, 2)

    def _bench_mp_bwd(enable_coop: bool, rm_t: torch.Tensor):
        coop_utils.set_coop_cutlass_enabled(enable_coop)
        u_in = mp_got.detach().requires_grad_(True)
        p_in = probs_mask.detach().requires_grad_(True)
        out = moe_unpermute(u_in, rm_t, merging_probs=p_in, restore_shape=x.shape, map_type="mask")
        torch.cuda.synchronize()

        def _bwd():
            u_in.grad = None
            p_in.grad = None
            out.backward(dy_tokens, retain_graph=True)

        return _time_cuda_us(_bwd, warmup=warmup, iters=iters)

    mp_bwd_base_us = _bench_mp_bwd(False, mp_rm_ref)
    mp_bwd_coop_us = _bench_mp_bwd(True, mp_rm_got)
    del mp_got
    row["mask_bwd_nopad_base_us"] = round(mp_bwd_base_us, 1)
    row["mask_bwd_nopad_coop_us"] = round(mp_bwd_coop_us, 1)
    row["mask_bwd_nopad_speedup"] = round(mp_bwd_base_us / mp_bwd_coop_us, 2)

    # 3. Index-Map Permute Forward & Unpermute Backward (1-warp CUDA vs 2-warp coop.reduce_batched)
    coop_utils.set_coop_cutlass_enabled(False)
    idx_perm_ref, idx_rm_ref = moe_permute(x, indices, num_out_tokens=num_out, map_type="index")
    idx_fwd_base_us = _time_cuda_us(
        lambda: moe_permute(x, indices, num_out_tokens=num_out, map_type="index"),
        warmup=warmup,
        iters=iters,
    )

    coop_utils.set_coop_cutlass_enabled(True)
    idx_perm_got, idx_rm_got = moe_permute(x, indices, num_out_tokens=num_out, map_type="index")
    assert torch.equal(idx_rm_got, idx_rm_ref)
    assert torch.equal(idx_perm_got, idx_perm_ref)
    idx_fwd_coop_us = _time_cuda_us(
        lambda: moe_permute(x, indices, num_out_tokens=num_out, map_type="index"),
        warmup=warmup,
        iters=iters,
    )
    del idx_perm_ref

    row["idx_fwd_base_us"] = round(idx_fwd_base_us, 1)
    row["idx_fwd_coop_us"] = round(idx_fwd_coop_us, 1)
    row["idx_fwd_speedup"] = round(idx_fwd_base_us / idx_fwd_coop_us, 2)

    def _bench_idx_unperm_bwd(enable_coop: bool):
        coop_utils.set_coop_cutlass_enabled(enable_coop)
        u_in = idx_perm_got.detach().requires_grad_(True)
        p_in = probs_idx.detach().requires_grad_(True)
        out = moe_unpermute(u_in, idx_rm_got, merging_probs=p_in, map_type="index")
        torch.cuda.synchronize()

        def _bwd():
            u_in.grad = None
            p_in.grad = None
            out.backward(dy_tokens, retain_graph=True)

        us = _time_cuda_us(_bwd, warmup=warmup, iters=iters)
        return us, u_in.grad.detach().clone(), p_in.grad.detach().clone()

    idx_bwd_base_us, dx_i_ref, _dp_i_cuda_bf16 = _bench_idx_unperm_bwd(False)
    idx_bwd_coop_us, dx_i_got, dp_i_got = _bench_idx_unperm_bwd(True)
    # TE's CUDA C++ index-map kernel multiplies dy * fwd_input in BF16 before summing, whereas
    # coop multiplies in FP32; validate dp_i_got against exact FP32 dot-product ground truth.
    rm_2d = idx_rm_got.view(top_k, num_tokens).T.long()
    dp_i_fp32_ref = (dy_tokens.float().unsqueeze(1) * idx_perm_got[rm_2d].float()).sum(dim=-1)
    torch.testing.assert_close(dx_i_got, dx_i_ref, rtol=2e-2, atol=1e-5)
    torch.testing.assert_close(dp_i_got, dp_i_fp32_ref, rtol=1e-4, atol=1e-3)
    del idx_perm_got, dx_i_ref, dx_i_got, dp_i_fp32_ref, dp_i_got
    torch.cuda.empty_cache()

    row["idx_unperm_bwd_base_us"] = round(idx_bwd_base_us, 1)
    row["idx_unperm_bwd_coop_us"] = round(idx_bwd_coop_us, 1)
    row["idx_unperm_bwd_speedup"] = round(idx_bwd_base_us / idx_bwd_coop_us, 2)

    coop_utils.set_coop_cutlass_enabled(None)
    return row


def main():
    """Run MoE permute, unpermute, and fused MXFP8 quantization benchmarks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument(
        "--respect-occupancy-threshold",
        action="store_true",
        help="Do not set NVTE_COOP_ROUTER_FORCE=1 when benchmarking E>=256 router shapes.",
    )
    args = parser.parse_args()
    if not args.respect_occupancy_threshold:
        os.environ.setdefault("NVTE_COOP_ROUTER_FORCE", "1")

    ok, reason = coop_utils.is_coop_cutlass_available(return_reason=True)
    if not ok:
        raise RuntimeError(f"cuda.coop.cutlass is not available: {reason}")

    mxfp8_ok = device_compute_capability()[0] >= 10
    mxfp8_reason = "" if mxfp8_ok else "MXFP8 cast requires Blackwell (SM >= 10.0)"
    props = torch.cuda.get_device_properties(0)
    env_info = {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nvrtc": coop_utils._query_nvrtc_version(),
        "nvidia_cutlass_dsl": version("nvidia-cutlass-dsl"),
        "cuda_coop_cutlass": version("cuda-coop-cutlass"),
        "mxfp8_available": mxfp8_ok,
        "router_tensor_core_backend": (
            "tcgen05_tmem" if coop_utils.has_tcgen05_tmem() else "warp_mma"
        ),
    }
    print("=== Hardware & Software Environment ===")
    for k, v in env_info.items():
        print(f"  {k}: {v}")
    if not mxfp8_ok:
        print(f"  (Note: MXFP8 skipped on this GPU: {mxfp8_reason})")
    print()

    results = []
    for shape in DEFAULT_SHAPES:
        label, num_tokens, num_experts, top_k, hidden_size, align_size = shape
        # Guard VRAM on 16 GB desktop GPUs for the largest unpermute backward test if needed.
        est_bytes = num_tokens * top_k * hidden_size * 2 * 5
        if est_bytes > props.total_memory * 0.85:
            print(f"Skipping {label} (exceeds {env_info['vram_gb']} GiB VRAM)")
            continue
        row = benchmark_shape(
            label,
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            align_size,
            warmup=args.warmup,
            iters=args.iters,
            check_mxfp8=mxfp8_ok,
        )
        results.append(row)
        msg = (
            f"[{label:<28}] "
            f"RouterTC: {row['router_compact_base_us']:5.1f}->{row['router_compact_coop_us']:5.1f}us ({row['router_compact_speedup']:.2f}x) | "
            f"MaskPadFwd: {row['mask_pad_fwd_base_us']:6.1f}->{row['mask_pad_fwd_coop_us']:6.1f}us ({row['mask_pad_fwd_speedup']:.2f}x) | "
            f"IdxBwd: {row['idx_unperm_bwd_base_us']:6.1f}->{row['idx_unperm_bwd_coop_us']:6.1f}us ({row['idx_unperm_bwd_speedup']:.2f}x)"
        )
        if mxfp8_ok:
            msg = (
                f"[{label:<28}] "
                f"E2E_TC+MXFP8: {row['e2e_mxfp8_base_us']:7.1f}->{row['e2e_mxfp8_coop_us']:6.1f}us ({row['e2e_mxfp8_speedup']:.2f}x) | "
                f"PermPadMXFP8: {row['mxfp8_base_us']:6.1f}->{row['mxfp8_coop_us']:5.1f}us ({row['mxfp8_speedup']:.2f}x) | "
                + msg.split("] ", 1)[1]
            )
        print(msg, flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"environment": env_info, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
