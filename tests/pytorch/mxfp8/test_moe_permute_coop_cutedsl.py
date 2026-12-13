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
