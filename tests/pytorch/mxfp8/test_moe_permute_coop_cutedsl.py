# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Numerical correctness, bit-exactness, and toolchain-fallback tests for cuda.coop.cutlass MoE."""

# pylint: disable=wrong-import-position

import os
import subprocess
import sys
import textwrap

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.common.CuTeDSL import coop_utils
from transformer_engine.common.CuTeDSL.utils import device_compute_capability
from transformer_engine.pytorch import (
    Float8CurrentScalingQuantizer,
    MXFP8Quantizer,
    moe_permute,
    moe_permute_and_pad_with_probs,
    moe_permute_with_probs,
    moe_unpermute,
)

mxfp8_cast_available = device_compute_capability()[0] >= 10
reason_for_no_mxfp8_cast = "CuTeDSL MXFP8 quantization requires Blackwell (SM >= 10.0)"
fp8_available, reason_for_no_fp8 = te.is_fp8_available(return_reason=True)
coop_available, reason_for_no_coop = coop_utils.is_coop_cutlass_available(return_reason=True)


def _tols(dtype: torch.dtype):
    if dtype == torch.float32:
        return {"rtol": 1e-5, "atol": 1e-5}
    if dtype == torch.float16:
        return {"rtol": 3e-3, "atol": 1e-5}
    return {"rtol": 2e-2, "atol": 1e-5}


@pytest.fixture(autouse=True)
def _restore_coop_override():
    coop_utils.set_coop_cutlass_enabled(None)
    yield
    coop_utils.set_coop_cutlass_enabled(None)


@pytest.mark.skipif(not coop_available, reason=reason_for_no_coop)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "num_tokens, num_experts, top_k, hidden_size, drop_tail",
    [
        (37, 7, 2, 128, 0),  # single-CTA coop radix sort, non-pow2 T & E
        (64, 16, 4, 48, 19),  # unaligned hidden size (48) + capacity drop
        (1024, 256, 8, 512, 0),  # multi-CTA (8192 routes), DeepSeek-V3 E=256, K=8
        (1024, 512, 8, 256, 113),  # multi-CTA E=512 + capacity drop
    ],
)
def test_coop_index_map_cross_backend_parity(
    dtype, num_tokens, num_experts, top_k, hidden_size, drop_tail
):
    """Compare cuda.coop.cutlass index-map permute/unpermute (fwd + bwd) vs CUDA C++ baseline."""
    torch.manual_seed(42)
    indices = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    # Inject negative (-1) dropped expert sentinels as used by EP rank masking.
    indices.view(-1)[::29] = -1
    num_out = max(1, num_tokens * top_k - drop_tail)

    x_base = (
        torch.rand((num_tokens, hidden_size), dtype=dtype, device="cuda") + 0.1
    ).requires_grad_(True)
    p_base = torch.softmax(
        torch.randn((num_tokens, top_k), dtype=torch.float32, device="cuda"), dim=-1
    ).requires_grad_(True)
    dy_perm = torch.rand((num_out, hidden_size), dtype=dtype, device="cuda") + 0.1
    dy_unperm = torch.rand((num_tokens, hidden_size), dtype=dtype, device="cuda") + 0.1

    # Baseline (CUDA C++).
    coop_utils.set_coop_cutlass_enabled(False)
    perm_ref, rm_ref = moe_permute(x_base, indices, num_out_tokens=num_out, map_type="index")
    perm_ref.backward(dy_perm, retain_graph=True)
    dx_perm_ref = x_base.grad.detach().clone()

    u_in_ref = perm_ref.detach().requires_grad_(True)
    unperm_ref = moe_unpermute(u_in_ref, rm_ref, merging_probs=p_base, map_type="index")
    unperm_ref.backward(dy_unperm)
    du_ref = u_in_ref.grad.detach().clone()
    dp_ref = p_base.grad.detach().clone()

    # Cooperative CuTeDSL backend.
    coop_utils.set_coop_cutlass_enabled(True)
    x_coop = x_base.detach().clone().requires_grad_(True)
    p_coop = p_base.detach().clone().requires_grad_(True)

    perm_coop, rm_coop = moe_permute(x_coop, indices, num_out_tokens=num_out, map_type="index")
    assert torch.equal(rm_coop, rm_ref)
    # Valid non-dropped destination rows must match bit-for-bit.
    valid_rows = rm_ref[rm_ref >= 0]
    assert torch.equal(perm_coop[valid_rows], perm_ref[valid_rows])

    perm_coop.backward(dy_perm, retain_graph=True)
    torch.testing.assert_close(x_coop.grad, dx_perm_ref, **_tols(dtype))

    u_in_coop = perm_coop.detach().requires_grad_(True)
    unperm_coop = moe_unpermute(u_in_coop, rm_coop, merging_probs=p_coop, map_type="index")
    torch.testing.assert_close(unperm_coop, unperm_ref, **_tols(dtype))

    unperm_coop.backward(dy_unperm)
    torch.testing.assert_close(u_in_coop.grad[valid_rows], du_ref[valid_rows], **_tols(dtype))
    torch.testing.assert_close(p_coop.grad, dp_ref, **_tols(dtype))


@pytest.mark.skipif(not coop_available, reason=reason_for_no_coop)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("tpe_on_cpu", [True, False])
@pytest.mark.parametrize(
    "num_tokens, num_experts, top_k, hidden_size, align_size",
    [
        (73, 7, 2, 128, 16),
        (256, 64, 6, 256, 128),
        (512, 256, 8, 512, 128),
        (512, 512, 8, 256, 256),
    ],
)
def test_coop_mask_map_and_padding_parity(
    dtype, tpe_on_cpu, num_tokens, num_experts, top_k, hidden_size, align_size
):
    """Compare cuda.coop.cutlass mask-map padded permute + batched-reduce unpermute vs Triton."""
    torch.manual_seed(123)
    routing_map = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device="cuda")
    for t in range(num_tokens):
        exps = torch.randperm(num_experts, device="cuda")[:top_k]
        routing_map[t, exps] = True
    # Leave one token completely unrouted (n_routed == 0) and one routed slot with prob == 0.0.
    routing_map[0].zero_()

    probs_raw = (torch.rand((num_tokens, num_experts), device="cuda") + 0.05) * routing_map
    first_routed = int(torch.nonzero(routing_map[1])[0].item())
    probs_raw[1, first_routed] = 0.0
    probs_init = probs_raw.to(dtype)

    tpe = routing_map.sum(dim=0)
    if tpe_on_cpu:
        tpe = tpe.cpu()

    x_init = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    dy_unperm = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")

    def _run(enable_coop: bool):
        coop_utils.set_coop_cutlass_enabled(enable_coop)
        x = x_init.detach().clone().requires_grad_(True)
        p1 = probs_init.detach().clone().requires_grad_(True)
        perm_out, perm_probs, row_id_map, pad_off, target_tpe = moe_permute_and_pad_with_probs(
            x, p1, routing_map, tpe, align_size
        )
        dy_p = torch.ones_like(perm_out) * 0.25 + (
            torch.arange(perm_out.size(0), device="cuda", dtype=dtype).unsqueeze(1) * 1e-4
        )
        (perm_out.float().sum() + perm_probs.float().sum()).backward(retain_graph=True)
        dx1, dp1 = x.grad.detach().clone(), p1.grad.detach().clone()

        x.grad = None
        perm_out.backward(dy_p)
        dx_body = x.grad.detach().clone()

        u_in = perm_out.detach().clone().requires_grad_(True)
        p2 = probs_init.detach().clone().requires_grad_(True)
        unperm_out = moe_unpermute(
            u_in,
            row_id_map,
            merging_probs=p2,
            restore_shape=x.shape,
            map_type="mask",
            pad_offsets=pad_off,
        )
        unperm_out.backward(dy_unperm)
        return (
            perm_out.detach(),
            perm_probs.detach(),
            pad_off,
            target_tpe,
            dx1,
            dp1,
            dx_body,
            unperm_out.detach(),
            u_in.grad.detach(),
            p2.grad.detach(),
        )

    ref = _run(False)
    got = _run(True)

    # Forward permute + gap-only padding + permuted probs must be bit-exact!
    assert torch.equal(got[0], ref[0])
    assert torch.equal(got[1], ref[1])
    if ref[2] is None:
        assert got[2] is None
    else:
        assert torch.equal(got[2], ref[2])
    assert torch.equal(got[3], ref[3])

    tols = _tols(dtype)
    for idx in (4, 5, 6, 7, 8, 9):
        torch.testing.assert_close(got[idx].float(), ref[idx].float(), **tols)


@pytest.mark.skipif(
    not (coop_available and mxfp8_cast_available),
    reason=reason_for_no_coop or reason_for_no_mxfp8_cast,
)
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("fp8_dtype", [te.DType.kFloat8E4M3, te.DType.kFloat8E5M2])
@pytest.mark.parametrize("swizzled_scales", [False, True])
@pytest.mark.parametrize("mode", ["mask_padded_probs", "mask_plain", "index_plain"])
def test_coop_fused_permute_mxfp8_bit_exact_and_bwd(in_dtype, fp8_dtype, swizzled_scales, mode):
    """Fused MoE permute (+ pad) + MXFP8 quantization must match unfused permute -> MXFP8Quantizer bit-for-bit."""
    torch.manual_seed(777)
    num_tokens, num_experts, top_k, hidden_size, align_size = 192, 64, 4, 512, 128

    quantizer = MXFP8Quantizer(fp8_dtype=fp8_dtype, rowwise=True, columnwise=False)
    quantizer.optimize_for_gemm = swizzled_scales

    x_init = torch.rand((num_tokens, hidden_size), dtype=in_dtype, device="cuda") + 0.1

    if mode == "index_plain":
        indices = torch.stack(
            [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(num_tokens)]
        ).to(torch.int32)

        coop_utils.set_coop_cutlass_enabled(False)
        x_ref = x_init.detach().clone().requires_grad_(True)
        q_ref, rm_ref = moe_permute(
            x_ref, indices, num_out_tokens=num_tokens * top_k, map_type="index", quantizer=quantizer
        )
        dy = torch.rand((num_tokens * top_k, hidden_size), dtype=in_dtype, device="cuda") + 0.1
        (q_ref.dequantize() * dy).sum().backward()

        coop_utils.set_coop_cutlass_enabled(True)
        x_got = x_init.detach().clone().requires_grad_(True)
        q_got, rm_got = moe_permute(
            x_got, indices, num_out_tokens=num_tokens * top_k, map_type="index", quantizer=quantizer
        )
        (q_got.dequantize() * dy).sum().backward()

        assert torch.equal(rm_got, rm_ref)
        assert q_got._with_gemm_swizzled_scales == swizzled_scales
        assert torch.equal(q_got._rowwise_data, q_ref._rowwise_data)
        assert torch.equal(q_got._rowwise_scale_inv, q_ref._rowwise_scale_inv)
        torch.testing.assert_close(x_got.grad, x_ref.grad, **_tols(in_dtype))
        return

    routing_map = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device="cuda")
    for t in range(num_tokens):
        routing_map[t, torch.randperm(num_experts, device="cuda")[:top_k]] = True
    probs_init = ((torch.rand((num_tokens, num_experts), device="cuda") + 0.1) * routing_map).to(
        in_dtype
    )
    # Include a zero-probability routed slot to verify zero-quantization semantics.
    e0 = int(torch.nonzero(routing_map[0])[0].item())
    probs_init[0, e0] = 0.0
    tpe = routing_map.sum(dim=0)

    def _run_mask(enable_coop: bool):
        coop_utils.set_coop_cutlass_enabled(enable_coop)
        x = x_init.detach().clone().requires_grad_(True)
        p = probs_init.detach().clone().requires_grad_(True)
        if mode == "mask_padded_probs":
            q_out, p_probs, rm, pad_off, target_tpe = moe_permute_and_pad_with_probs(
                x, p, routing_map, tpe, align_size, quantizer=quantizer
            )
            loss = q_out.dequantize().float().sum() + p_probs.float().sum()
            loss.backward()
            return q_out, p_probs, rm, pad_off, target_tpe, x.grad, p.grad
        q_out, rm = moe_permute(
            x, routing_map, num_out_tokens=num_tokens * top_k, map_type="mask", quantizer=quantizer
        )
        q_out.dequantize().float().sum().backward()
        return q_out, None, rm, None, None, x.grad, None

    ref = _run_mask(False)
    got = _run_mask(True)

    assert got[0]._with_gemm_swizzled_scales == swizzled_scales
    assert torch.equal(got[0]._rowwise_data, ref[0]._rowwise_data)
    assert torch.equal(got[0]._rowwise_scale_inv, ref[0]._rowwise_scale_inv)
    if ref[1] is not None:
        assert torch.equal(got[1], ref[1])
    torch.testing.assert_close(got[5], ref[5], **_tols(in_dtype))
    if ref[6] is not None:
        torch.testing.assert_close(got[6], ref[6], **_tols(in_dtype))


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_non_mxfp8_quantizer_clean_fallback():
    """Passing a non-MXFP8 quantizer to moe_permute_with_probs falls back cleanly."""
    num_tokens, num_experts, hidden_size = 64, 8, 128
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    rmap = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device="cuda")
    rmap[:, :2] = True
    probs = (torch.rand((num_tokens, num_experts), device="cuda") * rmap).bfloat16()
    q_fp8 = Float8CurrentScalingQuantizer(
        fp8_dtype=te.DType.kFloat8E4M3, device=torch.device("cuda"), columnwise=False
    )
    q_out, p_probs, _ = moe_permute_with_probs(
        x, probs, rmap, num_out_tokens=num_tokens * 2, quantizer=q_fp8
    )
    ref_hp, ref_p, _ = moe_permute_with_probs(x, probs, rmap, num_out_tokens=num_tokens * 2)
    ref_q = q_fp8(ref_hp)
    torch.testing.assert_close(q_out.dequantize(), ref_q.dequantize(), atol=0, rtol=0)
    assert torch.equal(p_probs, ref_p)


@pytest.mark.skipif(not coop_available, reason=reason_for_no_coop)
@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k,hidden_size",
    [
        (9, 128, 4, 512),  # small-batch 1-CTA/token coop.topk_max_pairs + coop.histogram
        (71, 64, 2, 512),  # Top-2 Tensor Core router tier (K_BUCKET=4)
        (97, 64, 6, 512),  # Tensor Core (tcgen05 TMEM on SM100/103/107, warp.Mma on SM120/121)
        (131, 256, 8, 1024),  # DeepSeek-V3 256-expert tier with unaligned token count
        (67, 512, 8, 512),  # 512-expert multi-subtile Tensor Core tier
    ],
)
@pytest.mark.parametrize(
    "score_function,use_pre_softmax,use_bias",
    [
        ("sigmoid", False, True),
        ("softmax", True, False),
        ("softmax", False, False),
    ],
)
@pytest.mark.parametrize("compact_output", [False, True])
def test_fused_tensor_core_router_gemm_topk_parity(
    monkeypatch,
    num_tokens,
    num_experts,
    top_k,
    hidden_size,
    score_function,
    use_pre_softmax,
    use_bias,
    compact_output,
):
    """Verify Tensor Core + coop router GEMM forward/backward parity vs FP32 linear + TE router."""
    from transformer_engine.pytorch.cutedsl_router import (
        fused_router_gemm_topk_with_score_function,
    )
    from transformer_engine.pytorch.router import fused_topk_with_score_function

    monkeypatch.setenv("NVTE_REPORT_COOP_FALLBACK", "ERROR")
    monkeypatch.setenv("NVTE_COOP_ROUTER_FORCE", "1")

    torch.manual_seed(1234 + num_tokens + num_experts)
    scale = 2.5 if score_function == "sigmoid" else 1.0
    tok_ref = (
        (torch.randn((num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16) * 0.2)
        .detach()
        .requires_grad_(True)
    )
    w_ref = (
        (torch.randn((num_experts, hidden_size), device="cuda", dtype=torch.bfloat16) * 0.2)
        .detach()
        .requires_grad_(True)
    )
    tok_got = tok_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)
    bias = (
        torch.randn((num_experts,), device="cuda", dtype=torch.float32) * 0.05 if use_bias else None
    )
    grad_dense = torch.randn((num_tokens, num_experts), device="cuda", dtype=torch.bfloat16)

    logits_fp32 = (tok_ref.double() @ w_ref.double().t()).float()
    if compact_output:
        idx_buf = torch.empty((num_tokens, top_k), device="cuda", dtype=torch.int32)
        probs_dense_ref, idx_ref = fused_topk_with_score_function(
            logits_fp32,
            top_k,
            use_pre_softmax,
            None,
            None,
            scale,
            score_function,
            bias,
            topk_indices=idx_buf,
        )
        probs_ref = torch.gather(probs_dense_ref, 1, idx_ref.long()).to(torch.bfloat16)
        grad_ref = torch.gather(grad_dense, 1, idx_ref.long())
    else:
        probs_f32_ref, rmap_ref = fused_topk_with_score_function(
            logits_fp32,
            top_k,
            use_pre_softmax,
            None,
            None,
            scale,
            score_function,
            bias,
        )
        probs_ref = probs_f32_ref.to(torch.bfloat16)
        grad_ref = grad_dense

    probs_ref.backward(grad_ref)

    probs_got, rout_got, tpe_got = fused_router_gemm_topk_with_score_function(
        tok_got,
        w_got,
        top_k,
        use_pre_softmax=use_pre_softmax,
        scaling_factor=scale,
        score_function=score_function,
        expert_bias=bias,
        compact_output=compact_output,
    )
    grad_got = torch.gather(grad_dense, 1, rout_got.long()) if compact_output else grad_dense
    probs_got.backward(grad_got)

    if compact_output:
        got_sorted = rout_got.sort(dim=-1).values
        ref_sorted = idx_ref.sort(dim=-1).values
        assert torch.equal(
            tpe_got, torch.bincount(rout_got.reshape(-1), minlength=num_experts).to(torch.int32)
        )
        exact_rows = (got_sorted == ref_sorted).all(dim=-1)
        assert float(exact_rows.float().mean().item()) >= 0.98
        ord_got = rout_got[exact_rows].argsort(dim=-1)
        ord_ref = idx_ref[exact_rows].argsort(dim=-1)
        torch.testing.assert_close(
            torch.gather(probs_got[exact_rows], 1, ord_got),
            torch.gather(probs_ref[exact_rows], 1, ord_ref),
            rtol=1e-2,
            atol=1e-3,
        )
    else:
        assert int(rout_got.sum().item()) == num_tokens * top_k
        assert torch.equal(tpe_got, rout_got.to(torch.int32).sum(dim=0))
        exact_rows = (rout_got == rmap_ref).all(dim=-1)
        assert float(exact_rows.float().mean().item()) >= 0.98
        torch.testing.assert_close(
            probs_got[exact_rows], probs_ref[exact_rows], rtol=1e-2, atol=1e-3
        )

    torch.testing.assert_close(
        tok_got.grad[exact_rows], tok_ref.grad[exact_rows], rtol=2e-2, atol=2e-3
    )
    if bool(exact_rows.all().item()):
        torch.testing.assert_close(w_got.grad, w_ref.grad, rtol=2e-2, atol=2e-3)


@pytest.mark.skipif(not coop_available, reason=reason_for_no_coop)
def test_aot_tcgen05_tmem_router_compilation_and_end_to_end_mxfp8():
    """Verify tcgen05 + TMEM AOT compilation (sm_100a, sm_103a, sm_103f) and E2E MXFP8 dispatch."""
    from transformer_engine.common.CuTeDSL.router import get_compiled_fused_router_gemm
    from transformer_engine.pytorch.cutedsl_router import fused_moe_router_and_permute
    from transformer_engine.pytorch.router import fused_topk_with_score_function

    for arch in ("sm_100a", "sm_103a", "sm_103f"):
        fn_tc = get_compiled_fused_router_gemm(
            "bfloat16",
            "bfloat16",
            "float32",
            256,
            8,
            "sigmoid",
            True,
            True,
            False,
            True,
            arch_override=arch,
        )
        assert fn_tc is not None

    if device_compute_capability()[0] < 10:
        return

    torch.manual_seed(77)
    tok = torch.randn((192, 512), device="cuda", dtype=torch.bfloat16) * 0.2
    w = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16) * 0.2
    bias = torch.randn((64,), device="cuda", dtype=torch.float32) * 0.05
    q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    q.optimize_for_gemm = True

    with torch.no_grad():
        perm_q, pprobs, _, pad_off, tpe, _ = fused_moe_router_and_permute(
            tok,
            w,
            topk=6,
            align_size=128,
            quantizer=q,
            score_function="sigmoid",
            scaling_factor=2.5,
            expert_bias=bias,
        )
        logits_r = (tok.double() @ w.double().t()).float()
        pr_r, rm_r = fused_topk_with_score_function(
            logits_r, 6, False, None, None, 2.5, "sigmoid", bias
        )
        tpe_r = rm_r.to(torch.int32).sum(dim=0)
        perm_hp, pprobs_r, _, pad_off_r, _ = moe_permute_and_pad_with_probs(
            tok, pr_r.to(torch.bfloat16), rm_r, tpe_r, align_size=128
        )
        perm_q_r = q(perm_hp)

        assert torch.equal(tpe, tpe_r)
        assert torch.equal(pad_off, pad_off_r)
        assert torch.equal(perm_q._rowwise_data, perm_q_r._rowwise_data)
        assert torch.equal(perm_q._rowwise_scale_inv, perm_q_r._rowwise_scale_inv)
        torch.testing.assert_close(pprobs, pprobs_r, rtol=1e-2, atol=1e-3)


def test_toolchain_gating_and_missing_package_fallback():
    """Verify graceful fallback when cuda.coop.cutlass is absent, disabled, or on CUDA 12."""
    script = textwrap.dedent("""
        import os
        import sys

        mode = sys.argv[1]
        if mode == "missing_pkg":
            sys.modules["cuda.coop"] = None
            sys.modules["cuda.coop.cutlass"] = None
            os.environ["NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN"] = "ERROR"
        elif mode == "cutedsl_disabled":
            os.environ["NVTE_ENABLE_CUTEDSL_BACKEND"] = "0"

        import torch
        import transformer_engine.pytorch as te
        from transformer_engine.common.CuTeDSL import coop_utils

        if mode == "cuda12_nvrtc":
            coop_utils._check_coop_toolchain.cache_clear()
            coop_utils._query_nvrtc_version = lambda: (12, 8)
        elif mode == "cuda135_nvrtc":
            coop_utils._check_coop_toolchain.cache_clear()
            coop_utils._query_nvrtc_version = lambda: (13, 5)

        ok, reason = coop_utils.is_coop_cutlass_available(return_reason=True)
        assert not ok, f"Expected coop unavailable in {mode}, got ok=True"
        if mode in ("cuda12_nvrtc", "cuda135_nvrtc"):
            assert "NVRTC 13.1-13.4" in reason, reason

        x = torch.randn((32, 128), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        rmap = torch.zeros((32, 8), dtype=torch.bool, device="cuda")
        rmap[:, :2] = True
        probs = (torch.rand((32, 8), device="cuda") * rmap).bfloat16().requires_grad_(True)
        tpe = rmap.sum(dim=0)

        out, p_probs, rm, pad_off, _ = te.moe_permute_and_pad_with_probs(x, probs, rmap, tpe, 16)
        unperm = te.moe_unpermute(
            out, rm, merging_probs=probs, restore_shape=x.shape, pad_offsets=pad_off
        )
        unperm.sum().backward()
        assert x.grad is not None and probs.grad is not None
        print("FALLBACK_OK:", mode, reason)
        """)

    for mode in ("missing_pkg", "cutedsl_disabled", "cuda12_nvrtc", "cuda135_nvrtc"):
        env = os.environ.copy()
        res = subprocess.run(
            [sys.executable, "-c", script, mode],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert (
            res.returncode == 0
        ), f"Mode {mode} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert f"FALLBACK_OK: {mode}" in res.stdout


@pytest.mark.skipif(not coop_available, reason=reason_for_no_coop)
def test_index_map_expert_1023_sentinels_010_fallback_and_multistream(monkeypatch):
    """Regression test for expert ID 1023 vs -1 sentinel collision, capacity truncation,
    large positive sentinels across both sides of 8,192 routes, PyPI 0.1.0 histogram
    fallback, and per-stream workspace isolation.
    """
    from transformer_engine.common.CuTeDSL.permutation import metadata as meta_mod
    from transformer_engine.pytorch import cutedsl_permutation as perm_mod

    monkeypatch.setenv("NVTE_REPORT_COOP_FALLBACK", "ERROR")

    # 1. Exact counterexample: [[-1], [1023]] with num_out_tokens=1 must keep expert 1023.
    x2 = torch.tensor([[10.0] * 32, [20.0] * 32], dtype=torch.bfloat16, device="cuda")
    idx2 = torch.tensor([[-1], [1023]], dtype=torch.int32, device="cuda")
    coop_utils.set_coop_cutlass_enabled(False)
    perm_ref, rm_ref = moe_permute(x2, idx2, num_out_tokens=1, map_type="index")
    coop_utils.set_coop_cutlass_enabled(True)
    perm_got, rm_got = moe_permute(x2, idx2, num_out_tokens=1, map_type="index")
    assert torch.equal(rm_got, rm_ref)
    assert torch.equal(perm_got, perm_ref)
    assert int(rm_got[1].item()) == 0 and int(rm_got[0].item()) == -1

    # 2. Both sides of 8,192 routes with expert 1023, -1, and positive capacity sentinels (5000),
    # plus PyPI 0.1.0 (_HAS_HISTOGRAM_COMPOSITE=False) multi-CTA histogram fallback.
    for use_hc in (True, False):
        if use_hc and not meta_mod._HAS_HISTOGRAM_COMPOSITE:
            continue
        monkeypatch.setattr(meta_mod, "_HAS_HISTOGRAM_COMPOSITE", use_hc)
        for num_tokens, top_k, inject_large_pos, expect_coop_direct in (
            (512, 8, True, True),  # 4,096 routes (single-CTA 32-bit unsigned radix sort)
            (1280, 8, False, True),  # 10,240 routes (multi-CTA 1024-expert + -1)
            (1280, 8, True, False),  # 10,240 routes with ID >= 1024 -> overflow fallback to native
        ):
            torch.manual_seed(900 + num_tokens + int(inject_large_pos))
            indices = torch.randint(0, 1024, (num_tokens, top_k), dtype=torch.int32, device="cuda")
            indices[0, 0] = -1
            indices[1, 0] = 1023
            indices.view(-1)[::31] = -1
            if inject_large_pos:
                indices.view(-1)[5::97] = 5000
            x = torch.randn((num_tokens, 64), dtype=torch.bfloat16, device="cuda")
            num_out = num_tokens * top_k - 37

            direct_map = perm_mod._build_index_row_id_map(
                indices,
                num_tokens,
                top_k,
                num_out,
                perm_mod._get_ws(x.device),
                torch.cuda.current_stream(x.device).cuda_stream,
            )
            assert (direct_map is not None) is expect_coop_direct

            coop_utils.set_coop_cutlass_enabled(False)
            p_ref, r_ref = moe_permute(x, indices, num_out_tokens=num_out, map_type="index")
            coop_utils.set_coop_cutlass_enabled(True)
            p_got, r_got = moe_permute(x, indices, num_out_tokens=num_out, map_type="index")

            if expect_coop_direct:
                assert torch.equal(direct_map, r_ref)
            assert torch.equal(r_got, r_ref)
            valid = r_ref[r_ref >= 0]
            assert torch.equal(p_got[valid], p_ref[valid])

    # 3. Multi-stream workspace isolation.
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    with torch.cuda.stream(s1):
        ws1 = perm_mod._get_ws(torch.device("cuda"))
    with torch.cuda.stream(s2):
        ws2 = perm_mod._get_ws(torch.device("cuda"))
    assert ws1 is not ws2


@pytest.mark.skipif(not coop_available, reason=reason_for_no_coop)
def test_router_occupancy_auto_threshold_gating(monkeypatch):
    """Verify default E <= 128 or T <= 16 or T // 64 >= sm_count router occupancy gate,
    that diagnostic reporting does not override occupancy gating, and that PyPI 0.1.0
    histogram fallback compiles both tcgen05 (AOT) and active WarpMMA/tcgen05 routers.
    """
    from transformer_engine.common.CuTeDSL.router import fused_router_gemm as rg_mod
    from transformer_engine.pytorch.cutedsl_router import (
        can_use_fused_router_gemm,
        fused_router_gemm_topk_with_score_function,
    )

    monkeypatch.delenv("NVTE_REPORT_COOP_FALLBACK", raising=False)
    monkeypatch.delenv("NVTE_COOP_ROUTER_FORCE", raising=False)
    monkeypatch.setenv("NVTE_COOP_ROUTER_AUTO_THRESHOLD", "1")

    sm_count = int(torch.cuda.get_device_properties("cuda").multi_processor_count)
    w_128 = torch.randn((128, 512), device="cuda", dtype=torch.bfloat16)
    w_256 = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16)

    tok_mid = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16)
    tok_small = torch.randn((16, 512), device="cuda", dtype=torch.bfloat16)
    tok_large = torch.randn((sm_count * 64, 512), device="cuda", dtype=torch.bfloat16)

    assert can_use_fused_router_gemm(tok_mid, w_128, topk=8, score_function="sigmoid")
    assert can_use_fused_router_gemm(tok_small, w_256, topk=8, score_function="sigmoid")
    assert can_use_fused_router_gemm(tok_large, w_256, topk=8, score_function="sigmoid")
    if sm_count > 1:
        assert not can_use_fused_router_gemm(tok_mid, w_256, topk=8, score_function="sigmoid")
        # Diagnostic reporting must NOT force dispatch when occupancy gating declines.
        monkeypatch.setenv("NVTE_REPORT_COOP_FALLBACK", "ERROR")
        assert not can_use_fused_router_gemm(tok_mid, w_256, topk=8, score_function="sigmoid")
        monkeypatch.setenv("NVTE_COOP_ROUTER_FORCE", "1")
        assert can_use_fused_router_gemm(tok_mid, w_256, topk=8, score_function="sigmoid")

    # Verify PyPI 0.1.0 (_HAS_HISTOGRAM_COMPOSITE=False) compiles sm_100a tcgen05 AOT and runs live.
    monkeypatch.setattr(rg_mod, "_HAS_HISTOGRAM_COMPOSITE", False)
    fn_tc_010 = rg_mod.get_compiled_fused_router_gemm(
        "bfloat16",
        "bfloat16",
        "float32",
        256,
        8,
        "sigmoid",
        True,
        True,
        False,
        True,
        arch_override="sm_100a",
        use_hist_composite=False,
    )
    assert fn_tc_010 is not None
    monkeypatch.setenv("NVTE_COOP_ROUTER_FORCE", "1")
    for w_cur, n_exp in ((w_128, 128), (w_256, 256)):
        probs, rout, tpe = fused_router_gemm_topk_with_score_function(
            tok_mid, w_cur, 8, score_function="sigmoid", compact_output=True
        )
        expected_tpe = torch.bincount(rout.reshape(-1), minlength=n_exp).to(torch.int32)
        assert torch.equal(tpe, expected_tpe)
        assert probs.shape == (64, 8) and rout.shape == (64, 8)
