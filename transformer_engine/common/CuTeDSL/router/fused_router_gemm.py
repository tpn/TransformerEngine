# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused Tensor Core MoE Router GEMM + Score Function + Cooperative Top-K & Histogram.

Architecture dispatch:
- Datacenter Blackwell & Vera Rubin (SM 10.0 B200/GB200, SM 10.3 B300/GB300, SM 10.7 Vera Rubin,
  SM 11.0 Thor): Accumulates ``tokens [M_TILE=64, H] @ router_weight [E, H]^T`` directly in
  on-chip Tensor Memory (TMEM) via ``tcgen05.MmaF16BF16Op`` + 16-byte ``cp.async.cg`` swizzled
  SMEM loads, pulls FP32 logits out via ``tcgen05.Ld16x32bx2Op`` (``LDTM``), and fuses score
  evaluation (``coop.reduce``), Top-K selection (``coop.merge_sort_pairs``), and CTA-wide
  ``tokens_per_expert`` accumulation (``coop.histogram_init`` + ``coop.histogram_composite``,
  with automatic ``coop.histogram`` fallback on PyPI ``cuda-coop-cutlass==0.1.0``)
  without materializing ``[T, E]`` logits in HBM.
- Workstation / Spark Blackwell & Hopper (SM 12.0 RTX 5080 / RTX PRO 6000, SM 12.1 DGX Spark GB10,
  SM 9.0): Uses ``cute.nvgpu.warp.MmaF16BF16Op`` Tensor Core mainloop with the identical
  ``cuda.coop.cutlass`` cooperative epilogue.
- Small-batch / autoregressive decode (``T <= 16``): Uses 1-CTA-per-token
  ``coop.topk_max_pairs(coop.this_block(), ...)`` + ``coop.histogram`` across all SMs.
"""

# Local @cute.struct classes are shared-memory descriptors; CuTeDSL AST lowering requires
# explicit branches instead of Python min()/max() or chained comparisons.
# pylint: disable=missing-class-docstring,consider-using-min-builtin,chained-comparison

import functools
from typing import Optional, Type

import cutlass
from cutlass import cute
from cutlass import Float32, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05, warp
from cutlass import pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module
import cuda.coop.cutlass as coop

from transformer_engine.common.CuTeDSL.activations import exp, sigmoid
from transformer_engine.common.CuTeDSL.coop_utils import get_cute_compile_options

_HAS_HISTOGRAM_COMPOSITE = hasattr(coop, "histogram_init") and hasattr(
    coop, "histogram_composite"
)

_DTYPE_MAP = {
    "bfloat16": cutlass.BFloat16,
    "float16": cutlass.Float16,
    "float32": cutlass.Float32,
}

_NEG_INF = -3.4028234663852886e38
_POS_INF = 3.4028234663852886e38
_ROUTER_EPS = 1e-20


def _unwrap_tvm_ffi(compiled):
    """Extract the underlying TVM-FFI callable to avoid Python wrapper overhead at launch."""
    native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
    return native if native is not None else compiled


def _fake_1d(dtype, size_sym, align: int = 4):
    return cute.runtime.make_fake_compact_tensor(
        dtype, (size_sym,), assumed_align=align
    )


def _fake_2d(dtype, shape_syms, align: int = 4):
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape_syms, stride_order=(1, 0), assumed_align=align
    )


def router_expert_tier(num_experts: int) -> int:
    """Select the compile-time power-of-two expert tier (64..512)."""
    for tier in (64, 128, 256, 512):
        if num_experts <= tier:
            return tier
    raise ValueError(
        f"Fused CuTeDSL router supports num_experts <= 512, got {num_experts}"
    )


def router_k_bucket(topk: int) -> int:
    """Select the compile-time Top-K bucket used for CTA histogram staging (4..32)."""
    for bucket in (4, 8, 16, 32):
        if topk <= bucket:
            return bucket
    raise ValueError(f"Fused CuTeDSL router supports topk <= 32, got {topk}")


@cute.jit
def _cp_async_16b_s2g(smem_ptr: cute.Pointer, gmem_addr: Int64, pred: Int32):
    """Copy 16 bytes asynchronously from global memory to shared memory, or zero-fill if OOB."""
    s_addr = Int32(smem_ptr.toint())
    llvm.inline_asm(
        None,
        [
            s_addr.ir_value(),
            Int64(gmem_addr).ir_value(),
            Int32(pred).ir_value(),
        ],
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, $2, 0;\n"
        "  @p cp.async.cg.shared.global [$0], [$1], 16;\n"
        "  @!p st.shared.v4.u32 [$0], {0, 0, 0, 0};\n"
        "}",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _cp_async_commit():
    """Commit the current cp.async copy group."""
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _cp_async_wait_one():
    """Wait until at most one committed cp.async group remains in flight."""
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 1;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _cp_async_wait_all():
    """Drain all committed cp.async groups."""
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 0;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _atomic_add_i32(ptr: cute.Pointer, val: Int32):
    """Issue a global 32-bit signed integer atomicAdd."""
    llvm.inline_asm(
        None,
        [Int64(ptr.toint()).ir_value(), Int32(val).ir_value()],
        "atom.global.add.s32 _, [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _warp_bcast_lane0_f32(val: Float32) -> Float32:
    """Broadcast lane 0's Float32 reduction result across all 32 lanes of the warp."""
    return cute.arch.inline_ptx(
        "shfl.sync.idx.b32 {$w0}, {$r0}, 0, 31, -1;",
        write_only_types=[Float32],
        read_only_args=[val],
    )


@cute.jit
def _cvt_f32_to_out(
    val: Float32,
    OUT_DTYPE: cutlass.Constexpr[Type[cutlass.Numeric]],
):
    """Convert Float32 probability to the requested output scalar dtype."""
    if cutlass.const_expr(OUT_DTYPE == cutlass.Float32):
        return val
    if cutlass.const_expr(OUT_DTYPE == cutlass.BFloat16):
        bits = cute.arch.inline_ptx(
            "cvt.rn.bf16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[val],
        )
        return bits.bitcast(cutlass.BFloat16)
    bits = cute.arch.inline_ptx(
        "cvt.rn.f16.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Uint16],
        read_only_args=[val],
    )
    return bits.bitcast(cutlass.Float16)


# =============================================================================
# 1. Fused Tensor Core Router GEMM + Score + Top-K + Histogram
#    - use_tcgen05=True : SM 10.0 / 10.3 / 10.7 / 11.0 (tcgen05 + TMEM + LDTM)
#    - use_tcgen05=False: SM 12.0 / 12.1 / 9.0 (warp.MmaF16BF16Op + RMEM)
# =============================================================================


def _build_fused_router_gemm_launcher(
    IN_DTYPE: Type[cutlass.Numeric],
    PROB_DTYPE: Type[cutlass.Numeric],
    E_TIER: int,
    K_BUCKET: int,
    SCORE_MODE: str,
    HAS_BIAS: bool,
    COMPACT_OUTPUT: bool,
    SAVE_INTERMEDIATE: bool,
    USE_TCGEN05: bool,
    USE_HIST_COMPOSITE: bool = True,
):
    """Construct a specialized Tensor Core + cuda.coop.cutlass MoE router launcher."""
    BLOCK_THREADS = 128
    M_TILE = 64 if USE_TCGEN05 else 32
    ITEMS_PER_LANE = E_TIER // 32
    LOGIT_STRIDE = E_TIER + 4
    ROWS_PER_PASS = 16 if (USE_TCGEN05 and E_TIER >= 256) else 32
    NUM_ROW_PASSES = M_TILE // ROWS_PER_PASS
    STEPS_PER_PASS = ROWS_PER_PASS // 4
    HIST_BINS = E_TIER + 1
    BINS_PER_THREAD = (HIST_BINS + BLOCK_THREADS - 1) // BLOCK_THREADS
    PASS_SAMPLES = ROWS_PER_PASS * K_BUCKET
    SAMPLES_PER_PASS_THREAD = (PASS_SAMPLES + BLOCK_THREADS - 1) // BLOCK_THREADS

    @cute.jit
    def _run_coop_router_pass(
        warp_id: Int32,
        lane_id: Int32,
        m_base: Int32,
        r_start: Int32,
        num_tokens: Int32,
        num_experts: Int32,
        topk: Int32,
        scaling_factor: Float32,
        sLogits: cute.Tensor,
        sWarpTopEids: cute.Tensor,
        sSelectedEids: cute.Tensor,
        mBias: cute.Tensor,
        mProbs: cute.Tensor,
        mRoutingOut: cute.Tensor,
        mInter: cute.Tensor,
    ):
        """Process ROWS_PER_PASS token rows in sLogits across 4 warps with coop primitives."""
        for step in cutlass.range_constexpr(STEPS_PER_PASS):
            row_in_pass = step * 4 + warp_id
            tok_local = r_start + row_in_pass
            tok_global = m_base + tok_local
            valid_tok = tok_global < num_tokens

            # Load ITEMS_PER_LANE logits in blocked expert order e = lane_id * ITEMS_PER_LANE + i
            td_logits = coop.ThreadData(ITEMS_PER_LANE, Float32)
            for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                e = lane_id * ITEMS_PER_LANE + i
                val = Float32(_NEG_INF)
                if valid_tok and e < num_experts:
                    val = sLogits[row_in_pass, e]
                td_logits[i] = val

            td_raw = coop.ThreadData(ITEMS_PER_LANE, Float32)
            td_neg_sel = coop.ThreadData(ITEMS_PER_LANE, Float32)
            td_eid = coop.ThreadData(ITEMS_PER_LANE, Int32)

            if cutlass.const_expr(SCORE_MODE == "pre_softmax"):
                row_max = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_logits, binary_op="max")
                )
                safe_max = row_max
                if not valid_tok:
                    safe_max = Float32(0.0)
                td_exp = coop.ThreadData(ITEMS_PER_LANE, Float32)
                for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                    e = lane_id * ITEMS_PER_LANE + i
                    ev = Float32(0.0)
                    if valid_tok and e < num_experts:
                        ev = exp(td_logits[i] - safe_max)
                    td_exp[i] = ev
                row_sum = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_exp, binary_op="sum")
                )
                inv_sum = Float32(1.0) / (row_sum + Float32(_ROUTER_EPS))
                for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                    e = lane_id * ITEMS_PER_LANE + i
                    raw_s = td_exp[i] * inv_sum
                    neg_s = Float32(_POS_INF)
                    if valid_tok and e < num_experts:
                        neg_s = -raw_s
                        if cutlass.const_expr(SAVE_INTERMEDIATE):
                            mInter[tok_global, e] = raw_s
                    td_raw[i] = raw_s
                    td_eid[i] = Int32(e)
                    td_neg_sel[i] = neg_s
            elif cutlass.const_expr(SCORE_MODE == "sigmoid"):
                for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                    e = lane_id * ITEMS_PER_LANE + i
                    raw_s = Float32(0.0)
                    neg_s = Float32(_POS_INF)
                    if valid_tok and e < num_experts:
                        raw_s = sigmoid(td_logits[i])
                        bias_v = Float32(0.0)
                        if cutlass.const_expr(HAS_BIAS):
                            bias_v = Float32(mBias[e])
                        neg_s = -(raw_s + bias_v)
                        if cutlass.const_expr(SAVE_INTERMEDIATE):
                            mInter[tok_global, e] = raw_s
                    td_eid[i] = Int32(e)
                    td_raw[i] = raw_s
                    td_neg_sel[i] = neg_s
            else:
                # post_softmax: select Top-K directly on raw logits, then softmax over Top-K
                for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                    e = lane_id * ITEMS_PER_LANE + i
                    raw_s = Float32(_NEG_INF)
                    neg_s = Float32(_POS_INF)
                    if valid_tok and e < num_experts:
                        raw_s = td_logits[i]
                        neg_s = -raw_s
                        if cutlass.const_expr(SAVE_INTERMEDIATE):
                            mInter[tok_global, e] = Float32(_NEG_INF)
                    td_eid[i] = Int32(e)
                    td_raw[i] = raw_s
                    td_neg_sel[i] = neg_s

            # Overwrite sLogits[row_in_pass, e] with unbiased raw_score for O(1) post-TopK lookup
            cute.arch.sync_warp()
            for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                e = lane_id * ITEMS_PER_LANE + i
                sLogits[row_in_pass, e] = td_raw[i]

            # Stable ascending warp merge sort on -sel_score -> top-K winners at positions 0..topk-1
            _, sorted_eids = coop.merge_sort_pairs(coop.this_warp(), td_neg_sel, td_eid)
            for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                p = lane_id * ITEMS_PER_LANE + i
                if p < 32:
                    sWarpTopEids[warp_id, p] = sorted_eids[i]
            cute.arch.sync_warp()

            win_eid = Int32(0)
            win_raw = Float32(0.0)
            if lane_id < topk and valid_tok:
                win_eid = sWarpTopEids[warp_id, lane_id]
                win_raw = sLogits[row_in_pass, win_eid]

            # Post-TopK normalization across the warp
            prob_unscaled = win_raw
            if cutlass.const_expr(SCORE_MODE == "post_softmax"):
                td_wmax = coop.ThreadData(1, Float32)
                td_wmax[0] = (
                    win_raw if (lane_id < topk and valid_tok) else Float32(_NEG_INF)
                )
                tk_max = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_wmax, binary_op="max")
                )
                safe_tk_max = tk_max if valid_tok else Float32(0.0)
                td_wexp = coop.ThreadData(1, Float32)
                td_wexp[0] = (
                    exp(win_raw - safe_tk_max)
                    if (lane_id < topk and valid_tok)
                    else Float32(0.0)
                )
                tk_sum = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_wexp, binary_op="sum")
                )
                prob_unscaled = td_wexp[0] / (tk_sum + Float32(_ROUTER_EPS))
                if cutlass.const_expr(SAVE_INTERMEDIATE):
                    if valid_tok and lane_id < topk:
                        mInter[tok_global, win_eid] = prob_unscaled
            elif cutlass.const_expr(SCORE_MODE == "sigmoid"):
                td_wsum = coop.ThreadData(1, Float32)
                td_wsum[0] = win_raw if (lane_id < topk and valid_tok) else Float32(0.0)
                tk_sum = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_wsum, binary_op="sum")
                )
                if topk > 1:
                    prob_unscaled = win_raw / (tk_sum + Float32(_ROUTER_EPS))

            final_prob = scaling_factor * prob_unscaled

            if valid_tok:
                if cutlass.const_expr(COMPACT_OUTPUT):
                    if lane_id < topk:
                        mProbs[tok_global, lane_id] = _cvt_f32_to_out(
                            final_prob, PROB_DTYPE
                        )
                        mRoutingOut[tok_global, lane_id] = win_eid
                else:
                    # Zero dense [num_experts] row first, then scatter top-k winners
                    zero_p = _cvt_f32_to_out(Float32(0.0), PROB_DTYPE)
                    for i in cutlass.range_constexpr(ITEMS_PER_LANE):
                        e = lane_id + i * 32
                        if e < num_experts:
                            mProbs[tok_global, e] = zero_p
                            mRoutingOut[tok_global, e] = Uint8(0)
                    cute.arch.sync_warp()
                    if lane_id < topk:
                        mProbs[tok_global, win_eid] = _cvt_f32_to_out(
                            final_prob, PROB_DTYPE
                        )
                        mRoutingOut[tok_global, win_eid] = Uint8(1)

            # Stash winning expert IDs (or sentinel E_TIER) for shared histogram accumulation
            if lane_id < K_BUCKET:
                hist_bin = Int32(E_TIER)
                if valid_tok and lane_id < topk:
                    hist_bin = win_eid
                sSelectedEids[row_in_pass, lane_id] = hist_bin
            cute.arch.sync_warp()

    if USE_TCGEN05:
        AB_STAGES = 1
        N_MMA = 64 if E_TIER == 64 else 128
        NUM_N = E_TIER // N_MMA
        K_BLK = 64
        K_STEPS = K_BLK // 16
        K_VECS = K_BLK // 8
        A_VECS_PER_THREAD = (M_TILE * K_VECS) // BLOCK_THREADS
        B_VECS_PER_THREAD = (E_TIER * K_VECS) // BLOCK_THREADS
        TMEM_COLS = max(32, E_TIER // 2 if E_TIER == 512 else E_TIER)

        @cute.struct
        class _Tcgen05Shared:
            barrier: cutlass.Int64
            tmem_addr: cutlass.Int32

        @cute.jit
        def _load_gmem_tile_to_regs(
            tid: Int32,
            m_base: Int32,
            kt_idx: Int32,
            num_tokens: Int32,
            num_experts: Int32,
            hidden_size: Int32,
            mTokens: cute.Tensor,
            mWeight: cute.Tensor,
            rA: cute.Tensor,
            rB: cute.Tensor,
        ):
            k_off = kt_idx * K_BLK
            zero_val = IN_DTYPE(0.0)
            for v in cutlass.range_constexpr(A_VECS_PER_THREAD):
                vec_id = tid + v * BLOCK_THREADS
                r = vec_id // K_VECS
                cv = vec_id % K_VECS
                tok_r = m_base + r
                k_col = k_off + cv * 8
                rA_sub = cute.local_tile(rA, (1, 8), (v, 0))
                if tok_r < num_tokens and k_col < hidden_size:
                    gA_sub = cute.local_tile(mTokens, (1, 8), (tok_r, k_col // 8))
                    cute.autovec_copy(gA_sub, rA_sub)
                else:
                    rA_sub.fill(zero_val)

            for v in cutlass.range_constexpr(B_VECS_PER_THREAD):
                vec_id = tid + v * BLOCK_THREADS
                e_row = vec_id // K_VECS
                cv = vec_id % K_VECS
                k_col = k_off + cv * 8
                rB_sub = cute.local_tile(rB, (1, 8), (v, 0))
                if e_row < num_experts and k_col < hidden_size:
                    gB_sub = cute.local_tile(mWeight, (1, 8), (e_row, k_col // 8))
                    cute.autovec_copy(gB_sub, rB_sub)
                else:
                    rB_sub.fill(zero_val)

        @cute.jit
        def _store_regs_to_swizzled_smem(
            tid: Int32,
            rA: cute.Tensor,
            rB: cute.Tensor,
            sA: cute.Tensor,
            sB: cute.Tensor,
        ):
            for v in cutlass.range_constexpr(A_VECS_PER_THREAD):
                vec_id = tid + v * BLOCK_THREADS
                r = vec_id // K_VECS
                cv = vec_id % K_VECS
                ki = cv // 2
                cute.autovec_copy(
                    rA[v, None],
                    cute.local_tile(sA[(r, None), 0, ki, 0], (8,), (cv % 2,)),
                )

            for v in cutlass.range_constexpr(B_VECS_PER_THREAD):
                vec_id = tid + v * BLOCK_THREADS
                e_row = vec_id // K_VECS
                cv = vec_id % K_VECS
                ns = e_row // N_MMA
                r_in = e_row % N_MMA
                ki = cv // 2
                cute.autovec_copy(
                    rB[v, None],
                    cute.local_tile(sB[(r_in, None), ns, ki, 0], (8,), (cv % 2,)),
                )

        @cute.kernel
        def _tcgen05_router_kernel(
            mTokens: cute.Tensor,
            mWeight: cute.Tensor,
            mBias: cute.Tensor,
            mProbs: cute.Tensor,
            mRoutingOut: cute.Tensor,
            mTokensPerExpert: cute.Tensor,
            mInter: cute.Tensor,
            num_tokens: Int32,
            num_experts: Int32,
            hidden_size: Int32,
            topk: Int32,
            scaling_factor: Float32,
            mma: cute.TiledMma,
            a_lay: cute.ComposedLayout,
            b_lay: cute.ComposedLayout,
        ):
            tid, _, _ = cute.arch.thread_idx()
            cta_idx, _, _ = cute.arch.block_idx()
            warp_id = tid // 32
            lane_id = tid % 32
            warp_u = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            m_base = cta_idx * M_TILE

            smem = cutlass.memory.SmemAllocator()
            st = smem.allocate(_Tcgen05Shared)
            sA = smem.allocate_tensor(IN_DTYPE, a_lay.outer, 128, a_lay.inner)
            sB = smem.allocate_tensor(IN_DTYPE, b_lay.outer, 128, b_lay.inner)
            sLogits = smem.allocate_tensor(
                Float32,
                cute.make_layout(
                    (ROWS_PER_PASS, LOGIT_STRIDE), stride=(LOGIT_STRIDE, 1)
                ),
                16,
            )
            sWarpTopEids = smem.allocate_tensor(
                Int32, cute.make_layout((4, 32), stride=(32, 1)), 16
            )
            sSelectedEids = smem.allocate_tensor(
                Int32,
                cute.make_layout((ROWS_PER_PASS, K_BUCKET), stride=(K_BUCKET, 1)),
                16,
            )

            af = mma.make_fragment_A(sA)
            bf = mma.make_fragment_B(sB)
            cf = mma.make_fragment_C(mma.partition_shape_C((M_TILE, E_TIER)))

            tmem = cutlass.memory.TmemAllocator(
                st.tmem_addr.ptr,
                barrier_for_retrieve=pipeline.NamedBarrier(1, BLOCK_THREADS),
            )
            tmem.allocate(TMEM_COLS)
            if warp_u == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(st.barrier.ptr, 1)
            cute.arch.mbarrier_init_fence()
            tmem.wait_for_alloc()
            tptr = tmem.retrieve_ptr(Float32)
            acc = cute.make_tensor(tptr, cf.layout)
            tmem.relinquish_alloc_permit()

            rA = cute.make_rmem_tensor(
                cute.make_layout((A_VECS_PER_THREAD, 8), stride=(8, 1)), IN_DTYPE
            )
            rB = cute.make_rmem_tensor(
                cute.make_layout((B_VECS_PER_THREAD, 8), stride=(8, 1)), IN_DTYPE
            )

            phase = Int32(0)
            num_k_tiles = (hidden_size + K_BLK - 1) // K_BLK

            if num_k_tiles > 0:
                _load_gmem_tile_to_regs(
                    tid,
                    m_base,
                    Int32(0),
                    num_tokens,
                    num_experts,
                    hidden_size,
                    mTokens,
                    mWeight,
                    rA,
                    rB,
                )
                _store_regs_to_swizzled_smem(tid, rA, rB, sA, sB)

            for kt in range(num_k_tiles):
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

                if warp_u == 0:
                    for ki in cutlass.range_constexpr(K_STEPS):
                        mma.set(tcgen05.Field.ACCUMULATE, (kt > 0) or (ki > 0))
                        cute.gemm(
                            mma,
                            acc,
                            af[None, None, ki, 0],
                            bf[None, None, ki, 0],
                            acc,
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(st.barrier.ptr)

                next_kt = kt + 1
                if next_kt < num_k_tiles:
                    _load_gmem_tile_to_regs(
                        tid,
                        m_base,
                        next_kt,
                        num_tokens,
                        num_experts,
                        hidden_size,
                        mTokens,
                        mWeight,
                        rA,
                        rB,
                    )

                cute.arch.mbarrier_wait(st.barrier.ptr, phase)
                phase ^= 1
                cute.arch.sync_threads()

                if next_kt < num_k_tiles:
                    _store_regs_to_swizzled_smem(tid, rA, rB, sA, sB)

            # Epilogue: LDTM from TMEM -> sLogits -> coop warp Top-K + block histogram
            lc = tcgen05.make_tmem_copy(
                cute.make_copy_atom(
                    tcgen05.Ld16x32bx2Op(tcgen05.Repetition.x32), Float32
                ),
                acc[(None, None), 0, 0],
            )
            coords_all = mma.get_slice(0).partition_C(
                cute.make_identity_tensor((M_TILE, E_TIER))
            )

            block = coop.this_block()
            if cutlass.const_expr(USE_HIST_COMPOSITE):
                s_counts = coop.histogram_init(block, bins=HIST_BINS)
            else:
                hist_scratch = coop.TempStorage()
                acc_counts = coop.ThreadData(BINS_PER_THREAD, Int32)
                for b_idx in cutlass.range_constexpr(BINS_PER_THREAD):
                    acc_counts[b_idx] = Int32(0)

            for rp in cutlass.range_constexpr(NUM_ROW_PASSES):
                r_start = rp * ROWS_PER_PASS
                r_end = r_start + ROWS_PER_PASS
                for ns_idx in cutlass.range_constexpr(NUM_N):
                    ns_coord = (ns_idx % 2, ns_idx // 2) if E_TIER == 512 else ns_idx
                    src = lc.get_slice(tid).partition_S(acc[(None, None), 0, ns_coord])
                    dc = lc.get_slice(tid).partition_D(
                        coords_all[(None, None), 0, ns_idx]
                    )
                    regs = cute.make_rmem_tensor(dc.shape, Float32)
                    cute.copy(lc, src, regs)
                    for j in cutlass.range(cute.size(dc.shape), unroll_full=True):
                        r_c, col_c = dc[j]
                        if r_c >= r_start and r_c < r_end:
                            sLogits[r_c - r_start, col_c] = regs[j]
                cute.arch.sync_threads()

                _run_coop_router_pass(
                    warp_id,
                    lane_id,
                    m_base,
                    Int32(r_start),
                    num_tokens,
                    num_experts,
                    topk,
                    scaling_factor,
                    sLogits,
                    sWarpTopEids,
                    sSelectedEids,
                    mBias,
                    mProbs,
                    mRoutingOut,
                    mInter,
                )
                cute.arch.sync_threads()

                td_samples = coop.ThreadData(SAMPLES_PER_PASS_THREAD, Int32)
                for s_idx in cutlass.range_constexpr(SAMPLES_PER_PASS_THREAD):
                    flat = tid * SAMPLES_PER_PASS_THREAD + s_idx
                    sample_bin = Int32(E_TIER)
                    if cutlass.const_expr(
                        SAMPLES_PER_PASS_THREAD * BLOCK_THREADS == PASS_SAMPLES
                    ):
                        sample_bin = sSelectedEids[flat // K_BUCKET, flat % K_BUCKET]
                    else:
                        if flat < Int32(PASS_SAMPLES):
                            sample_bin = sSelectedEids[
                                flat // K_BUCKET, flat % K_BUCKET
                            ]
                    td_samples[s_idx] = sample_bin
                if cutlass.const_expr(USE_HIST_COMPOSITE):
                    coop.histogram_composite(block, td_samples, s_counts)
                else:
                    pass_counts = coop.histogram(
                        block,
                        td_samples,
                        bins=HIST_BINS,
                        bins_per_thread=BINS_PER_THREAD,
                        temp_storage=hist_scratch,
                    )
                    for b_idx in cutlass.range_constexpr(BINS_PER_THREAD):
                        acc_counts[b_idx] = acc_counts[b_idx] + pass_counts[b_idx]
                    cute.arch.sync_threads()

            cute.arch.fence_view_async_tmem_load()
            tmem.free(tptr)

            for b_idx in cutlass.range_constexpr(BINS_PER_THREAD):
                bin_id = tid + b_idx * BLOCK_THREADS
                if bin_id < num_experts:
                    if cutlass.const_expr(USE_HIST_COMPOSITE):
                        cnt = s_counts[bin_id]
                    else:
                        cnt = acc_counts[b_idx]
                    if cnt > 0:
                        _atomic_add_i32(mTokensPerExpert.iterator + bin_id, cnt)

        @cute.jit
        def _launch_tcgen05_router(
            mTokens: cute.Tensor,
            mWeight: cute.Tensor,
            mBias: cute.Tensor,
            mProbs: cute.Tensor,
            mRoutingOut: cute.Tensor,
            mTokensPerExpert: cute.Tensor,
            mInter: cute.Tensor,
            num_tokens: Int32,
            num_experts: Int32,
            hidden_size: Int32,
            topk: Int32,
            scaling_factor: Float32,
            stream: CUstream,
        ):
            grid_x = (num_tokens + M_TILE - 1) // M_TILE
            mma = cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    IN_DTYPE,
                    Float32,
                    (M_TILE, N_MMA, 16),
                    tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            )
            al = sm100_utils.make_smem_layout_a(
                mma, (M_TILE, E_TIER, K_BLK), IN_DTYPE, AB_STAGES
            )
            bl = sm100_utils.make_smem_layout_b(
                mma, (M_TILE, E_TIER, K_BLK), IN_DTYPE, AB_STAGES
            )
            _tcgen05_router_kernel(
                mTokens,
                mWeight,
                mBias,
                mProbs,
                mRoutingOut,
                mTokensPerExpert,
                mInter,
                num_tokens,
                num_experts,
                hidden_size,
                topk,
                scaling_factor,
                mma,
                al,
                bl,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[BLOCK_THREADS, 1, 1],
                stream=stream,
            )

        return _launch_tcgen05_router

    # Warp-level MMA Tensor Core fallback for SM 12.0 / SM 12.1 / SM 9.0
    STAGES_W = 2
    K_BLK_W = 64 if E_TIER <= 128 else 32
    K_VECS_W = K_BLK_W // 8
    SMEM_K_STRIDE = (
        K_BLK_W + 8
    )  # +16B padding prevents bank conflicts while keeping 16B alignment
    E_PASS_COLS = E_TIER if E_TIER <= 256 else 64
    NUM_E_PASSES = E_TIER // E_PASS_COLS
    N_SUBS_PER_PASS = E_PASS_COLS // 64
    A_VECS_W = (M_TILE * K_VECS_W) // BLOCK_THREADS
    B_VECS_W = (E_PASS_COLS * K_VECS_W) // BLOCK_THREADS

    @cute.jit
    def _prefetch_warp_mma_tile(
        tid: Int32,
        m_base: Int32,
        e_pass_base: Int32,
        kt_idx: Int32,
        stg: Int32,
        num_tokens: Int32,
        num_experts: Int32,
        hidden_size: Int32,
        a_base: Int64,
        b_base: Int64,
        sA: cute.Tensor,
        sB: cute.Tensor,
    ):
        k_off = kt_idx * K_BLK_W
        for v in cutlass.range_constexpr(A_VECS_W):
            vec_id = tid + v * BLOCK_THREADS
            r = vec_id // K_VECS_W
            cv = vec_id % K_VECS_W
            tok_r = m_base + r
            k_col = k_off + cv * 8
            s_sub = cute.local_tile(sA[None, None, stg], (1, 8), (r, cv))
            pred = (
                Int32(1) if (tok_r < num_tokens and k_col < hidden_size) else Int32(0)
            )
            g_addr = a_base + (
                Int64(tok_r) * Int64(hidden_size) + Int64(k_col)
            ) * Int64(2)
            _cp_async_16b_s2g(s_sub.iterator, g_addr, pred)

        for v in cutlass.range_constexpr(B_VECS_W):
            vec_id = tid + v * BLOCK_THREADS
            r = vec_id // K_VECS_W
            cv = vec_id % K_VECS_W
            e_row = e_pass_base + r
            k_col = k_off + cv * 8
            s_sub = cute.local_tile(sB[None, None, stg], (1, 8), (r, cv))
            pred = (
                Int32(1) if (e_row < num_experts and k_col < hidden_size) else Int32(0)
            )
            g_addr = b_base + (
                Int64(e_row) * Int64(hidden_size) + Int64(k_col)
            ) * Int64(2)
            _cp_async_16b_s2g(s_sub.iterator, g_addr, pred)

        _cp_async_commit()

    @cute.kernel
    def _warp_mma_router_kernel(
        mTokens: cute.Tensor,
        mWeight: cute.Tensor,
        mBias: cute.Tensor,
        mProbs: cute.Tensor,
        mRoutingOut: cute.Tensor,
        mTokensPerExpert: cute.Tensor,
        mInter: cute.Tensor,
        num_tokens: Int32,
        num_experts: Int32,
        hidden_size: Int32,
        topk: Int32,
        scaling_factor: Float32,
        mma: cute.TiledMma,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane_id = tid % 32
        m_base = cta_idx * M_TILE

        smem = cutlass.memory.SmemAllocator()
        sA = smem.allocate_tensor(
            IN_DTYPE,
            cute.make_layout(
                (M_TILE, K_BLK_W, STAGES_W),
                stride=(SMEM_K_STRIDE, 1, M_TILE * SMEM_K_STRIDE),
            ),
            16,
        )
        sB = smem.allocate_tensor(
            IN_DTYPE,
            cute.make_layout(
                (E_PASS_COLS, K_BLK_W, STAGES_W),
                stride=(SMEM_K_STRIDE, 1, E_PASS_COLS * SMEM_K_STRIDE),
            ),
            16,
        )
        sLogits = smem.allocate_tensor(
            Float32,
            cute.make_layout((M_TILE, LOGIT_STRIDE), stride=(LOGIT_STRIDE, 1)),
            16,
        )
        sWarpTopEids = smem.allocate_tensor(
            Int32, cute.make_layout((4, 32), stride=(32, 1)), 16
        )
        sSelectedEids = smem.allocate_tensor(
            Int32, cute.make_layout((M_TILE, K_BUCKET), stride=(K_BUCKET, 1)), 16
        )

        thr_mma = mma.get_slice(tid)
        tCrA = mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
        tCrB = mma.make_fragment_B(
            thr_mma.partition_B(
                cute.local_tile(sB[None, None, 0], (64, K_BLK_W), (0, 0))
            )
        )
        c_shape = thr_mma.partition_shape_C((M_TILE, 64))
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((M_TILE, 64)))

        a_base = Int64(mTokens.iterator.toint())
        b_base = Int64(mWeight.iterator.toint())
        num_k_tiles = (hidden_size + K_BLK_W - 1) // K_BLK_W

        for ep in cutlass.range_constexpr(NUM_E_PASSES):
            e_pass_base = Int32(ep * E_PASS_COLS)
            acc0 = mma.make_fragment_C(c_shape)
            acc0.fill(Float32(0.0))
            acc1 = mma.make_fragment_C(c_shape)
            acc1.fill(Float32(0.0))
            acc2 = mma.make_fragment_C(c_shape)
            acc2.fill(Float32(0.0))
            acc3 = mma.make_fragment_C(c_shape)
            acc3.fill(Float32(0.0))

            if num_k_tiles > 0:
                _prefetch_warp_mma_tile(
                    tid,
                    m_base,
                    e_pass_base,
                    Int32(0),
                    Int32(0),
                    num_tokens,
                    num_experts,
                    hidden_size,
                    a_base,
                    b_base,
                    sA,
                    sB,
                )

            for kt in range(num_k_tiles):
                cur_stage = kt % STAGES_W
                next_kt = kt + 1
                if next_kt < num_k_tiles:
                    _prefetch_warp_mma_tile(
                        tid,
                        m_base,
                        e_pass_base,
                        next_kt,
                        next_kt % STAGES_W,
                        num_tokens,
                        num_experts,
                        hidden_size,
                        a_base,
                        b_base,
                        sA,
                        sB,
                    )
                    _cp_async_wait_one()
                else:
                    _cp_async_wait_all()
                cute.arch.sync_threads()
                cute.autovec_copy(thr_mma.partition_A(sA[None, None, cur_stage]), tCrA)

                for ns in cutlass.range_constexpr(N_SUBS_PER_PASS):
                    sB_sub = cute.local_tile(
                        sB[None, None, cur_stage], (64, K_BLK_W), (ns, 0)
                    )
                    cute.autovec_copy(thr_mma.partition_B(sB_sub), tCrB)
                    if cutlass.const_expr(ns == 0):
                        cute.gemm(mma, acc0, tCrA, tCrB, acc0)
                    elif cutlass.const_expr(ns == 1):
                        cute.gemm(mma, acc1, tCrA, tCrB, acc1)
                    elif cutlass.const_expr(ns == 2):
                        cute.gemm(mma, acc2, tCrA, tCrB, acc2)
                    else:
                        cute.gemm(mma, acc3, tCrA, tCrB, acc3)
                cute.arch.sync_threads()

            # Write accumulated FP32 logits for this expert pass into sLogits
            for j in cutlass.range_constexpr(cute.size(c_shape)):
                r_c, col_c = tCcC[j]
                sLogits[r_c, ep * E_PASS_COLS + col_c] = acc0[j]
                if cutlass.const_expr(N_SUBS_PER_PASS > 1):
                    sLogits[r_c, ep * E_PASS_COLS + 64 + col_c] = acc1[j]
                if cutlass.const_expr(N_SUBS_PER_PASS > 2):
                    sLogits[r_c, ep * E_PASS_COLS + 128 + col_c] = acc2[j]
                if cutlass.const_expr(N_SUBS_PER_PASS > 3):
                    sLogits[r_c, ep * E_PASS_COLS + 192 + col_c] = acc3[j]
            cute.arch.sync_threads()

        _run_coop_router_pass(
            warp_id,
            lane_id,
            m_base,
            Int32(0),
            num_tokens,
            num_experts,
            topk,
            scaling_factor,
            sLogits,
            sWarpTopEids,
            sSelectedEids,
            mBias,
            mProbs,
            mRoutingOut,
            mInter,
        )
        cute.arch.sync_threads()

        block = coop.this_block()
        td_samples = coop.ThreadData(SAMPLES_PER_PASS_THREAD, Int32)
        for s_idx in cutlass.range_constexpr(SAMPLES_PER_PASS_THREAD):
            flat = tid * SAMPLES_PER_PASS_THREAD + s_idx
            td_samples[s_idx] = sSelectedEids[flat // K_BUCKET, flat % K_BUCKET]
        if cutlass.const_expr(USE_HIST_COMPOSITE):
            s_counts = coop.histogram_init(block, bins=HIST_BINS)
            coop.histogram_composite(block, td_samples, s_counts)
            for b_idx in cutlass.range_constexpr(BINS_PER_THREAD):
                bin_id = tid + b_idx * BLOCK_THREADS
                if bin_id < num_experts:
                    cnt = s_counts[bin_id]
                    if cnt > 0:
                        _atomic_add_i32(mTokensPerExpert.iterator + bin_id, cnt)
        else:
            tile_counts = coop.histogram(
                block, td_samples, bins=HIST_BINS, bins_per_thread=BINS_PER_THREAD
            )
            for b_idx in cutlass.range_constexpr(BINS_PER_THREAD):
                bin_id = tid + b_idx * BLOCK_THREADS
                if bin_id < num_experts:
                    cnt = tile_counts[b_idx]
                    if cnt > 0:
                        _atomic_add_i32(mTokensPerExpert.iterator + bin_id, cnt)

    @cute.jit
    def _launch_warp_mma_router(
        mTokens: cute.Tensor,
        mWeight: cute.Tensor,
        mBias: cute.Tensor,
        mProbs: cute.Tensor,
        mRoutingOut: cute.Tensor,
        mTokensPerExpert: cute.Tensor,
        mInter: cute.Tensor,
        num_tokens: Int32,
        num_experts: Int32,
        hidden_size: Int32,
        topk: Int32,
        scaling_factor: Float32,
        stream: CUstream,
    ):
        grid_x = (num_tokens + M_TILE - 1) // M_TILE
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(IN_DTYPE, Float32, (16, 8, 16)),
            cute.make_layout((2, 2, 1)),
            permutation_mnk=(M_TILE, 64, 16),
        )
        _warp_mma_router_kernel(
            mTokens,
            mWeight,
            mBias,
            mProbs,
            mRoutingOut,
            mTokensPerExpert,
            mInter,
            num_tokens,
            num_experts,
            hidden_size,
            topk,
            scaling_factor,
            mma,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[BLOCK_THREADS, 1, 1],
            stream=stream,
        )

    return _launch_warp_mma_router


@functools.lru_cache(maxsize=64)
def _get_compiled_fused_router_gemm_cached(
    in_dtype_str: str,
    prob_dtype_str: str,
    bias_dtype_str: str,
    e_tier: int,
    k_bucket: int,
    score_mode: str,
    has_bias: bool,
    compact_output: bool,
    save_intermediate: bool,
    use_tcgen05: bool,
    use_hist_composite: bool,
    arch_override: Optional[str] = None,
):
    IN_DTYPE = _DTYPE_MAP[in_dtype_str]
    PROB_DTYPE = _DTYPE_MAP[prob_dtype_str]
    BIAS_DTYPE = _DTYPE_MAP[bias_dtype_str]
    ROUTING_DTYPE = Int32 if compact_output else Uint8

    launcher = _build_fused_router_gemm_launcher(
        IN_DTYPE,
        PROB_DTYPE,
        e_tier,
        k_bucket,
        score_mode,
        has_bias,
        compact_output,
        save_intermediate,
        use_tcgen05,
        use_hist_composite,
    )

    n_tok = cute.sym_int()
    n_exp = cute.sym_int()
    h_dim = cute.sym_int()
    n_prob_cols = cute.sym_int()
    n_rout_cols = cute.sym_int()
    n_inter_rows = cute.sym_int()
    n_inter_cols = cute.sym_int()
    n_bias = cute.sym_int()

    compiled = cute.compile(
        launcher,
        _fake_2d(IN_DTYPE, (n_tok, h_dim), align=16),
        _fake_2d(IN_DTYPE, (n_exp, h_dim), align=16),
        _fake_1d(BIAS_DTYPE, n_bias, align=4),
        _fake_2d(PROB_DTYPE, (n_tok, n_prob_cols), align=4),
        _fake_2d(ROUTING_DTYPE, (n_tok, n_rout_cols), align=4),
        _fake_1d(Int32, n_exp, align=4),
        _fake_2d(Float32, (n_inter_rows, n_inter_cols), align=4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(1.0),
        CUstream(0),
        options=get_cute_compile_options(arch_override=arch_override),
    )
    return _unwrap_tvm_ffi(compiled)


def get_compiled_fused_router_gemm(
    in_dtype_str: str,
    prob_dtype_str: str,
    bias_dtype_str: str,
    e_tier: int,
    k_bucket: int,
    score_mode: str,
    has_bias: bool,
    compact_output: bool,
    save_intermediate: bool,
    use_tcgen05: bool,
    arch_override: Optional[str] = None,
    use_hist_composite: Optional[bool] = None,
):
    """Compile and cache the Tensor Core + cuda.coop.cutlass fused MoE router GEMM kernel."""
    use_hc = (
        bool(_HAS_HISTOGRAM_COMPOSITE)
        if use_hist_composite is None
        else bool(use_hist_composite)
    )
    return _get_compiled_fused_router_gemm_cached(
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
        use_hc,
        arch_override=arch_override,
    )


# =============================================================================
# 2. Small-Batch / Decode 1-CTA-per-Token Router with Block-Wide coop.topk_max_pairs
# =============================================================================


def _build_small_batch_router_topk_launcher(
    PROB_DTYPE: Type[cutlass.Numeric],
    E_TIER: int,
    SCORE_MODE: str,
    HAS_BIAS: bool,
    COMPACT_OUTPUT: bool,
):
    """Build 1-CTA-per-token decode router using block-wide coop.topk_max_pairs + coop.histogram."""
    BLOCK_THREADS = 128
    ITEMS_PER_THREAD = max(1, E_TIER // BLOCK_THREADS)
    HIST_BINS = E_TIER + 1
    BINS_PER_THREAD = (HIST_BINS + BLOCK_THREADS - 1) // BLOCK_THREADS

    @cute.kernel
    def _small_batch_router_kernel(
        mTokens: cute.Tensor,
        mWeight: cute.Tensor,
        mBias: cute.Tensor,
        mProbs: cute.Tensor,
        mRoutingOut: cute.Tensor,
        mTokensPerExpert: cute.Tensor,
        num_experts: Int32,
        hidden_size: Int32,
        topk: Int32,
        scaling_factor: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        tok_idx, _, _ = cute.arch.block_idx()
        warp_id = tid // 32
        lane_id = tid % 32

        smem = cutlass.memory.SmemAllocator()
        sRaw = smem.allocate_tensor(Float32, cute.make_layout((E_TIER,)), 16)
        sWinEids = smem.allocate_tensor(Int32, cute.make_layout((32,)), 16)
        sBcast = smem.allocate_tensor(Float32, cute.make_layout((2,)), 16)

        # Each warp computes dot products for experts assigned to warp_id + 4*g
        num_warps = BLOCK_THREADS // 32
        for e_step in range(warp_id, E_TIER, num_warps):
            dot = Float32(0.0)
            if e_step < num_experts:
                for k_idx in range(lane_id, hidden_size, 32):
                    dot = dot + Float32(mTokens[tok_idx, k_idx]) * Float32(
                        mWeight[e_step, k_idx]
                    )
            td_dot = coop.ThreadData(1, Float32)
            td_dot[0] = dot
            e_logit = coop.reduce(coop.this_warp(), td_dot, binary_op="sum")
            if lane_id == 0:
                sRaw[e_step] = e_logit
        cute.arch.sync_threads()

        # Block-wide score evaluation + coop.topk_max_pairs(coop.this_block())
        td_logits = coop.ThreadData(ITEMS_PER_THREAD, Float32)
        for i in cutlass.range_constexpr(ITEMS_PER_THREAD):
            e = tid * ITEMS_PER_THREAD + i
            val = Float32(_NEG_INF)
            if e < num_experts:
                val = sRaw[e]
            td_logits[i] = val

        td_sel = coop.ThreadData(ITEMS_PER_THREAD, Float32)
        td_eid = coop.ThreadData(ITEMS_PER_THREAD, Int32)

        if cutlass.const_expr(SCORE_MODE == "pre_softmax"):
            b_max_t0 = coop.reduce(coop.this_block(), td_logits, binary_op="max")
            if tid == 0:
                sBcast[0] = b_max_t0
            cute.arch.sync_threads()
            b_max = sBcast[0]
            td_exp = coop.ThreadData(ITEMS_PER_THREAD, Float32)
            for i in cutlass.range_constexpr(ITEMS_PER_THREAD):
                e = tid * ITEMS_PER_THREAD + i
                td_exp[i] = (
                    exp(td_logits[i] - b_max) if e < num_experts else Float32(0.0)
                )
            b_sum_t0 = coop.reduce(coop.this_block(), td_exp, binary_op="sum")
            if tid == 0:
                sBcast[1] = b_sum_t0
            cute.arch.sync_threads()
            b_sum = sBcast[1]
            inv_s = Float32(1.0) / (b_sum + Float32(_ROUTER_EPS))
            for i in cutlass.range_constexpr(ITEMS_PER_THREAD):
                e = tid * ITEMS_PER_THREAD + i
                raw_s = td_exp[i] * inv_s
                if e < E_TIER:
                    sRaw[e] = raw_s
                td_sel[i] = raw_s if e < num_experts else Float32(_NEG_INF)
                td_eid[i] = Int32(e)
        elif cutlass.const_expr(SCORE_MODE == "sigmoid"):
            for i in cutlass.range_constexpr(ITEMS_PER_THREAD):
                e = tid * ITEMS_PER_THREAD + i
                sel_v = Float32(_NEG_INF)
                if e < num_experts:
                    raw_s = sigmoid(td_logits[i])
                    sRaw[e] = raw_s
                    bv = (
                        Float32(mBias[e])
                        if cutlass.const_expr(HAS_BIAS)
                        else Float32(0.0)
                    )
                    sel_v = raw_s + bv
                td_eid[i] = Int32(e)
                td_sel[i] = sel_v
        else:
            for i in cutlass.range_constexpr(ITEMS_PER_THREAD):
                e = tid * ITEMS_PER_THREAD + i
                td_eid[i] = Int32(e)
                td_sel[i] = td_logits[i] if e < num_experts else Float32(_NEG_INF)

        cute.arch.sync_threads()
        sel_keys, sel_eids = coop.topk_max_pairs(
            coop.this_block(), td_sel, td_eid, k=topk
        )
        # Sort the selected k prefix into deterministic descending order
        _, sorted_e = coop.merge_sort_pairs(
            coop.this_block(),
            sel_keys,
            sel_eids,
            descending=True,
            valid_items=topk,
            oob_default=Float32(_NEG_INF),
        )
        for i in cutlass.range_constexpr(ITEMS_PER_THREAD):
            pos = tid * ITEMS_PER_THREAD + i
            if pos < topk:
                sWinEids[pos] = sorted_e[i]
        cute.arch.sync_threads()

        # Warp 0 normalizes and writes outputs for tok_idx
        if warp_id == 0:
            w_eid = sWinEids[lane_id] if lane_id < topk else Int32(0)
            w_raw = sRaw[w_eid] if lane_id < topk else Float32(0.0)
            prob_u = w_raw
            if cutlass.const_expr(SCORE_MODE == "post_softmax"):
                td_wm = coop.ThreadData(1, Float32)
                td_wm[0] = w_raw if lane_id < topk else Float32(_NEG_INF)
                m_tk = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_wm, binary_op="max")
                )
                td_we = coop.ThreadData(1, Float32)
                td_we[0] = exp(w_raw - m_tk) if lane_id < topk else Float32(0.0)
                s_tk = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_we, binary_op="sum")
                )
                prob_u = td_we[0] / (s_tk + Float32(_ROUTER_EPS))
            elif cutlass.const_expr(SCORE_MODE == "sigmoid"):
                td_ws = coop.ThreadData(1, Float32)
                td_ws[0] = w_raw if lane_id < topk else Float32(0.0)
                s_tk = _warp_bcast_lane0_f32(
                    coop.reduce(coop.this_warp(), td_ws, binary_op="sum")
                )
                if topk > 1:
                    prob_u = w_raw / (s_tk + Float32(_ROUTER_EPS))
            f_prob = scaling_factor * prob_u
            if cutlass.const_expr(COMPACT_OUTPUT):
                if lane_id < topk:
                    mProbs[tok_idx, lane_id] = _cvt_f32_to_out(f_prob, PROB_DTYPE)
                    mRoutingOut[tok_idx, lane_id] = w_eid
            else:
                zero_p = _cvt_f32_to_out(Float32(0.0), PROB_DTYPE)
                for e_off in range(lane_id, num_experts, 32):
                    mProbs[tok_idx, e_off] = zero_p
                    mRoutingOut[tok_idx, e_off] = Uint8(0)
                cute.arch.sync_warp()
                if lane_id < topk:
                    mProbs[tok_idx, w_eid] = _cvt_f32_to_out(f_prob, PROB_DTYPE)
                    mRoutingOut[tok_idx, w_eid] = Uint8(1)

        # Block-wide coop.histogram for tokens_per_expert
        td_h = coop.ThreadData(1, Int32)
        td_h[0] = sWinEids[tid] if tid < topk else Int32(E_TIER)
        counts = coop.histogram(
            coop.this_block(), td_h, bins=HIST_BINS, bins_per_thread=BINS_PER_THREAD
        )
        for b_idx in cutlass.range_constexpr(BINS_PER_THREAD):
            bin_id = tid + b_idx * BLOCK_THREADS
            if bin_id < num_experts:
                cnt = counts[b_idx]
                if cnt > 0:
                    _atomic_add_i32(mTokensPerExpert.iterator + bin_id, cnt)

    @cute.jit
    def _launch_small_batch(
        mTokens: cute.Tensor,
        mWeight: cute.Tensor,
        mBias: cute.Tensor,
        mProbs: cute.Tensor,
        mRoutingOut: cute.Tensor,
        mTokensPerExpert: cute.Tensor,
        num_tokens: Int32,
        num_experts: Int32,
        hidden_size: Int32,
        topk: Int32,
        scaling_factor: Float32,
        stream: CUstream,
    ):
        _small_batch_router_kernel(
            mTokens,
            mWeight,
            mBias,
            mProbs,
            mRoutingOut,
            mTokensPerExpert,
            num_experts,
            hidden_size,
            topk,
            scaling_factor,
        ).launch(
            grid=[num_tokens, 1, 1],
            block=[BLOCK_THREADS, 1, 1],
            stream=stream,
        )

    return _launch_small_batch


@functools.lru_cache(maxsize=64)
def get_compiled_small_batch_router_topk(
    in_dtype_str: str,
    prob_dtype_str: str,
    bias_dtype_str: str,
    e_tier: int,
    score_mode: str,
    has_bias: bool,
    compact_output: bool,
    arch_override: Optional[str] = None,
):
    """Compile and cache the 1-CTA-per-token coop.topk_max_pairs + coop.histogram decode router."""
    IN_DTYPE = _DTYPE_MAP[in_dtype_str]
    PROB_DTYPE = _DTYPE_MAP[prob_dtype_str]
    BIAS_DTYPE = _DTYPE_MAP[bias_dtype_str]
    ROUTING_DTYPE = Int32 if compact_output else Uint8

    launcher = _build_small_batch_router_topk_launcher(
        PROB_DTYPE,
        e_tier,
        score_mode,
        has_bias,
        compact_output,
    )

    n_tok = cute.sym_int()
    n_exp = cute.sym_int()
    h_dim = cute.sym_int()
    n_prob_cols = cute.sym_int()
    n_rout_cols = cute.sym_int()
    n_bias = cute.sym_int()

    compiled = cute.compile(
        launcher,
        _fake_2d(IN_DTYPE, (n_tok, h_dim), align=16),
        _fake_2d(IN_DTYPE, (n_exp, h_dim), align=16),
        _fake_1d(BIAS_DTYPE, n_bias, align=4),
        _fake_2d(PROB_DTYPE, (n_tok, n_prob_cols), align=4),
        _fake_2d(ROUTING_DTYPE, (n_tok, n_rout_cols), align=4),
        _fake_1d(Int32, n_exp, align=4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(1.0),
        CUstream(0),
        options=get_cute_compile_options(arch_override=arch_override),
    )
    return _unwrap_tvm_ffi(compiled)
