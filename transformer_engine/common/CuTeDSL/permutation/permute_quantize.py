# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused MoE token permutation, gap-only padding, MXFP8 quantization, and cooperative unpermute."""

# Local @cute.struct classes are shared-memory storage descriptors, and CuTeDSL AST
# lowering requires explicit branches instead of Python min().
# pylint: disable=missing-class-docstring,consider-using-min-builtin

import functools
from typing import Type

import cutlass
from cutlass import cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module
import cuda.coop.cutlass as coop

from transformer_engine.common.CuTeDSL.coop_utils import get_cute_compile_options

from transformer_engine.common.CuTeDSL.utils import (
    abs_max_x2_bf16,
    abs_max_x2_f16,
    cvt_f32x2_to_bf16x2,
    exp2f_rcp,
    fabs_f32,
    is_packed16,
    pack_f32x2,
    to_f32_bf16,
    to_f32_f16,
    x2_hi_to_f32_bf16,
    x2_hi_to_f32_f16,
    x2_lo_to_f32_bf16,
    x2_lo_to_f32_f16,
)
from transformer_engine.common.CuTeDSL.utils_fp8 import (
    cvt_f32_to_fp8e8m0fnu,
    mul_f32x2_cvt_f32x4_to_fp8x4,
    mul_f32x2_cvt_packed16x4_to_fp8x4,
)

MXFP8_BLOCK_SIZE = 32
FP8E4M3_MAX_NORM_RCP = 1.0 / 448.0
FP8E5M2_MAX_NORM_RCP = 1.0 / 57344.0

_DTYPE_MAP = {
    "float32": cutlass.Float32,
    "bfloat16": cutlass.BFloat16,
    "float16": cutlass.Float16,
    "uint8": cutlass.Uint8,
    "int32": cutlass.Int32,
    "int64": cutlass.Int64,
}

_FP8_DTYPE_MAP = {
    "Float8E4M3": cutlass.Float8E4M3FN,
    "Float8E5M2": cutlass.Float8E5M2,
}


def _unwrap_tvm_ffi(compiled):
    native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
    return native if native is not None else compiled


def _fake_1d(dtype, size_sym, align: int = 4):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        (size_sym,),
        stride_order=(0,),
        memspace=cutlass.AddressSpace.gmem,
        assumed_align=align,
    )


def _fake_2d(dtype, shape_syms, align: int = 4):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape_syms,
        stride_order=(1, 0),
        memspace=cutlass.AddressSpace.gmem,
        assumed_align=align,
    )


@cute.jit
def _cvt_f32_to_bf16(val: Float32) -> cutlass.BFloat16:
    bits = cute.arch.inline_ptx(
        "cvt.rn.bf16.f32 {$w0}, {$r0};",
        write_only_types=[Uint16],
        read_only_args=[val],
    )
    return bits.bitcast(cutlass.BFloat16)


@cute.jit
def _cvt_f32_to_f16(val: Float32) -> cutlass.Float16:
    bits = cute.arch.inline_ptx(
        "cvt.rn.f16.f32 {$w0}, {$r0};",
        write_only_types=[Uint16],
        read_only_args=[val],
    )
    return bits.bitcast(cutlass.Float16)


@cute.jit
def _cvt_f32x2_to_f16x2(lo: Float32, hi: Float32) -> Int32:
    return cute.arch.inline_ptx(
        "cvt.rn.f16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[hi, lo],
    )


@cute.jit
def _ld_global_lu_v4_u32(addr: Int64):
    """Issue a 128-bit streaming global load (ld.global.lu.v4.u32)."""
    return cute.arch.inline_ptx(
        "ld.global.lu.v4.u32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32],
        read_only_args=[addr],
    )


@cute.jit
def _st_global_v4_u32(addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32):
    """Issue a 128-bit vectorized global store (st.global.v4.u32)."""
    cute.arch.inline_ptx(
        "st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        write_only_types=[],
        read_only_args=[addr, v0, v1, v2, v3],
    )


@cute.jit
def _to_f32(val, DTYPE: cutlass.Constexpr[Type[cutlass.Numeric]]) -> Float32:
    if cutlass.const_expr(DTYPE is cutlass.BFloat16):
        return to_f32_bf16(val)
    if cutlass.const_expr(DTYPE is cutlass.Float16):
        return to_f32_f16(val)
    return Float32(val)


@cute.jit
def _from_f32(val: Float32, DTYPE: cutlass.Constexpr[Type[cutlass.Numeric]]):
    if cutlass.const_expr(DTYPE is cutlass.BFloat16):
        return _cvt_f32_to_bf16(val)
    if cutlass.const_expr(DTYPE is cutlass.Float16):
        return _cvt_f32_to_f16(val)
    return val


@cute.jit
def _mxfp8_scale_offset(
    row: Int32,
    scale_col: Int32,
    padded_scale_cols: Int32,
    SWIZZLED: cutlass.Constexpr[bool],
) -> Int64:
    """Compute byte offset in MXFP8 rowwise_scale_inv (compact or 128x4 GEMM-swizzled)."""
    if cutlass.const_expr(SWIZZLED):
        num_tiles_sc = padded_scale_cols >> Int32(2)
        return (
            Int64(row >> Int32(7)) * Int64(num_tiles_sc * Int32(512))
            + Int64(scale_col >> Int32(2)) * Int64(512)
            + Int64((row & Int32(31)) * Int32(16))
            + Int64(((row >> Int32(5)) & Int32(3)) * Int32(4))
            + Int64(scale_col & Int32(3))
        )
    return Int64(row) * Int64(padded_scale_cols) + Int64(scale_col)


# ======================================================================================
# 1. Gap-Only Expert Padding Zero-Fill Kernel
# ======================================================================================

_GAP_BLOCKS_Y = 8


def _build_zero_padding_gaps_launcher(
    PROBS_DTYPE: Type[cutlass.Numeric],
    WITH_PROBS: bool,
    WITH_SCALE: bool,
    ALIGNED_16B: bool,
):
    """Zero only the padding gap rows between experts using (mBase, mTotalValid, mPadOffsets)."""
    BLOCK = 256

    @cute.kernel
    def _zero_gaps_kernel(
        mOutBytes: cute.Tensor,
        mScaleOutBytes: cute.Tensor,
        mPermProbs: cute.Tensor,
        mBase: cute.Tensor,
        mTotalValid: cute.Tensor,
        mPadOffsets: cute.Tensor,
        num_experts: Int32,
        num_ctas: Int32,
        num_out_tokens: Int32,
        row_bytes: Int32,
        scale_row_bytes: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        e_idx, gap_worker, _ = cute.arch.block_idx()

        # Valid region of expert e ends at V_{e+1} + pad_offsets[e]; next valid starts at
        # V_{e+1} + pad_offsets[e+1] (or num_out_tokens for the final expert).
        v_next = Int32(0)
        if e_idx + Int32(1) < num_experts:
            v_next = mBase[(e_idx + Int32(1)) * num_ctas]
        else:
            v_next = mTotalValid[0]
            if v_next > num_out_tokens:
                v_next = num_out_tokens

        pad_cur = Int32(mPadOffsets[e_idx])
        gap_start = v_next + pad_cur
        gap_end = num_out_tokens
        if e_idx + Int32(1) < num_experts:
            gap_end = v_next + Int32(mPadOffsets[e_idx + Int32(1)])
        if gap_end > num_out_tokens:
            gap_end = num_out_tokens

        num_vec4 = row_bytes >> Int32(4)

        dst_row = gap_start + gap_worker
        base_addr = mOutBytes.iterator.toint()
        while dst_row < gap_end:
            row_base = Int64(dst_row) * Int64(row_bytes)
            if cutlass.const_expr(ALIGNED_16B):
                v = tidx
                while v < num_vec4:
                    _st_global_v4_u32(
                        base_addr + row_base + Int64(v) * Int64(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    v = v + Int32(BLOCK)
            else:
                b = tidx
                while b < row_bytes:
                    mOutBytes[row_base + Int64(b)] = Uint8(0)
                    b = b + Int32(BLOCK)

            if cutlass.const_expr(WITH_SCALE):
                sb = tidx
                s_base = Int64(dst_row) * Int64(scale_row_bytes)
                while sb < scale_row_bytes:
                    mScaleOutBytes[s_base + Int64(sb)] = Uint8(0)
                    sb = sb + Int32(BLOCK)

            if cutlass.const_expr(WITH_PROBS):
                if tidx == Int32(0):
                    mPermProbs[dst_row] = _from_f32(Float32(0.0), PROBS_DTYPE)

            dst_row = dst_row + Int32(_GAP_BLOCKS_Y)

        # Also handle any leading padding before expert 0 if pad_offsets[0] > 0.
        if e_idx == Int32(0):
            lead_end = Int32(mPadOffsets[0])
            if lead_end > num_out_tokens:
                lead_end = num_out_tokens
            lead_row = gap_worker
            while lead_row < lead_end:
                row_base = Int64(lead_row) * Int64(row_bytes)
                b = tidx
                while b < row_bytes:
                    mOutBytes[row_base + Int64(b)] = Uint8(0)
                    b = b + Int32(BLOCK)
                if cutlass.const_expr(WITH_SCALE):
                    sb = tidx
                    s_base = Int64(lead_row) * Int64(scale_row_bytes)
                    while sb < scale_row_bytes:
                        mScaleOutBytes[s_base + Int64(sb)] = Uint8(0)
                        sb = sb + Int32(BLOCK)
                if cutlass.const_expr(WITH_PROBS):
                    if tidx == Int32(0):
                        mPermProbs[lead_row] = _from_f32(Float32(0.0), PROBS_DTYPE)
                lead_row = lead_row + Int32(_GAP_BLOCKS_Y)

    @cute.jit
    def _launch(
        mOutBytes: cute.Tensor,
        mScaleOutBytes: cute.Tensor,
        mPermProbs: cute.Tensor,
        mBase: cute.Tensor,
        mTotalValid: cute.Tensor,
        mPadOffsets: cute.Tensor,
        num_experts: Int32,
        num_ctas: Int32,
        num_out_tokens: Int32,
        row_bytes: Int32,
        scale_row_bytes: Int32,
        stream: CUstream,
    ):
        _zero_gaps_kernel(
            mOutBytes,
            mScaleOutBytes,
            mPermProbs,
            mBase,
            mTotalValid,
            mPadOffsets,
            num_experts,
            num_ctas,
            num_out_tokens,
            row_bytes,
            scale_row_bytes,
        ).launch(grid=(num_experts, _GAP_BLOCKS_Y, 1), block=BLOCK, stream=stream)

    return _launch


@functools.lru_cache(maxsize=16)
def get_compiled_zero_padding_gaps(
    pad_dtype_str: str,
    probs_dtype_str: str,
    with_probs: bool,
    with_scale: bool,
    aligned_16b: bool,
):
    """Compile and cache the gap-only expert padding zero-fill kernel."""
    pad_dtype = _DTYPE_MAP[pad_dtype_str]
    probs_dtype = _DTYPE_MAP[probs_dtype_str]
    launcher = _build_zero_padding_gaps_launcher(probs_dtype, with_probs, with_scale, aligned_16b)
    out_align = 16 if aligned_16b else 1
    compiled = cute.compile(
        launcher,
        _fake_1d(Uint8, cute.sym_int64(), out_align),
        _fake_1d(Uint8, cute.sym_int64(), 1),
        _fake_1d(probs_dtype, cute.sym_int32(), 4),
        _fake_1d(Int32, cute.sym_int32(), 4),
        _fake_1d(Int32, cute.sym_int32(), 4),
        _fake_1d(pad_dtype, cute.sym_int32(), 4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


# ======================================================================================
# 2. Fused Token Permute + Block-Scaled MXFP8 Rowwise Quantization Kernel
# ======================================================================================


def _build_permute_quantize_mxfp8_launcher(
    IN_DTYPE: Type[cutlass.Numeric],
    FP8_DTYPE_STR: str,
    PROBS_DTYPE: Type[cutlass.Numeric],
    IS_INDEX_MAP: bool,
    WITH_PROBS: bool,
    WITH_PAD: bool,
    SWIZZLED_SCALES: bool,
):
    """Build fused high-precision -> permuted (& padded) MXFP8 rowwise quantization kernel."""
    BLOCK = 128  # 128 threads * 32 elements = 4096 hidden columns per CTA tile
    ROUTE_CHUNK = 32
    FP8_DTYPE = _FP8_DTYPE_MAP[FP8_DTYPE_STR]
    MAX_NORM_RCP = FP8E4M3_MAX_NORM_RCP if FP8_DTYPE_STR == "Float8E4M3" else FP8E5M2_MAX_NORM_RCP
    PACKED16 = is_packed16(IN_DTYPE)

    @cute.kernel
    def _permute_quantize_mxfp8_kernel(
        mX: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mProbs: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mOutU8: cute.Tensor,
        mScaleU8: cute.Tensor,
        mPermProbs: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        num_scale_cols: Int32,
        padded_scale_cols: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok_idx, col_tile, _ = cute.arch.block_idx()

        @cute.struct
        class SharedStorage:
            dst_rows: cute.struct.Align[cute.struct.MemRange[Int32, ROUTE_CHUNK], 16]
            zero_flags: cute.struct.Align[cute.struct.MemRange[Int32, ROUTE_CHUNK], 16]

        storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
        s_dst = storage.dst_rows.get_tensor(cute.make_layout((ROUTE_CHUNK,)))
        s_zero = storage.zero_flags.get_tensor(cute.make_layout((ROUTE_CHUNK,)))

        n_routed = Int32(0)
        if cutlass.const_expr(IS_INDEX_MAP):
            n_routed = num_experts_or_topk
        else:
            n_routed = mRowIdMap[tok_idx, Int32(2) * num_experts_or_topk]

        if n_routed > Int32(0):
            scale_col = col_tile * Int32(BLOCK) + tidx

            rO_u32 = cute.make_rmem_tensor((MXFP8_BLOCK_SIZE // 4,), dtype=Uint32)
            rZ_u32 = cute.make_rmem_tensor((MXFP8_BLOCK_SIZE // 4,), dtype=Uint32)
            for i in cutlass.range_constexpr(MXFP8_BLOCK_SIZE // 4):
                rO_u32[i] = Uint32(0)
                rZ_u32[i] = Uint32(0)
            scale_byte = Uint8(0)

            # Quantize the 32-element MXFP8 block ONCE in registers for this source token.
            if scale_col < num_scale_cols:
                src_base = (Int64(tok_idx) * Int64(num_scale_cols) + Int64(scale_col)) * Int64(
                    MXFP8_BLOCK_SIZE
                )
                gX_block = cute.make_tensor(
                    mX.iterator + src_base,
                    cute.make_layout((MXFP8_BLOCK_SIZE,)),
                )
                rX = cute.make_rmem_tensor((MXFP8_BLOCK_SIZE,), dtype=IN_DTYPE)
                cute.autovec_copy(gX_block, rX)

                if cutlass.const_expr(PACKED16):
                    abs_max_x2 = abs_max_x2_f16 if IN_DTYPE is cutlass.Float16 else abs_max_x2_bf16
                    x2_lo_to_f32 = (
                        x2_lo_to_f32_f16 if IN_DTYPE is cutlass.Float16 else x2_lo_to_f32_bf16
                    )
                    x2_hi_to_f32 = (
                        x2_hi_to_f32_f16 if IN_DTYPE is cutlass.Float16 else x2_hi_to_f32_bf16
                    )
                    mul_cvt4 = mul_f32x2_cvt_packed16x4_to_fp8x4(IN_DTYPE, FP8_DTYPE)
                    rX_i32 = cute.make_tensor(
                        cute.recast_ptr(rX.iterator, dtype=Int32),
                        cute.make_layout((MXFP8_BLOCK_SIZE // 2,)),
                    )
                    amax_2x = rX_i32[0]
                    for i in cutlass.range_constexpr(1, MXFP8_BLOCK_SIZE // 2):
                        amax_2x = abs_max_x2(amax_2x, rX_i32[i])
                    amax = cute.arch.fmax(
                        fabs_f32(x2_lo_to_f32(amax_2x)),
                        fabs_f32(x2_hi_to_f32(amax_2x)),
                    )
                    biased_exp = cvt_f32_to_fp8e8m0fnu(amax * Float32(MAX_NORM_RCP))
                    scale_byte = biased_exp.bitcast(Uint8)
                    inv_scale = exp2f_rcp(biased_exp)
                    scale_2x = pack_f32x2(inv_scale, inv_scale)
                    for i in cutlass.range_constexpr(MXFP8_BLOCK_SIZE // 4):
                        rO_u32[i] = mul_cvt4(rX_i32[2 * i], rX_i32[2 * i + 1], scale_2x)
                else:
                    mul_cvt4_f32 = mul_f32x2_cvt_f32x4_to_fp8x4(FP8_DTYPE)
                    amax = fabs_f32(rX[0])
                    for i in cutlass.range_constexpr(1, MXFP8_BLOCK_SIZE):
                        amax = cute.arch.fmax(amax, fabs_f32(rX[i]))
                    biased_exp = cvt_f32_to_fp8e8m0fnu(amax * Float32(MAX_NORM_RCP))
                    scale_byte = biased_exp.bitcast(Uint8)
                    inv_scale = exp2f_rcp(biased_exp)
                    scale_2x = pack_f32x2(inv_scale, inv_scale)
                    for i in cutlass.range_constexpr(MXFP8_BLOCK_SIZE // 4):
                        rO_u32[i] = mul_cvt4_f32(
                            rX[4 * i],
                            rX[4 * i + 1],
                            rX[4 * i + 2],
                            rX[4 * i + 3],
                            scale_2x,
                        )

            # Scatter the pre-quantized 32B FP8 chunk + 1B E8M0 scale to all routed experts.
            r_base = Int32(0)
            while r_base < n_routed:
                chunk_len = n_routed - r_base
                if chunk_len > Int32(ROUTE_CHUNK):
                    chunk_len = Int32(ROUTE_CHUNK)

                if tidx < chunk_len:
                    r_idx = r_base + tidx
                    dst = Int32(-1)
                    is_zero_prob = Int32(0)
                    if cutlass.const_expr(IS_INDEX_MAP):
                        dst = mRowIdMap[r_idx * num_tokens + tok_idx]
                        if cutlass.const_expr(WITH_PROBS):
                            if dst >= Int32(0):
                                p_val = mProbs[tok_idx, r_idx]
                                if col_tile == Int32(0):
                                    mPermProbs[dst] = p_val
                                if _to_f32(p_val, PROBS_DTYPE) == Float32(0.0):
                                    is_zero_prob = Int32(1)
                    else:
                        dst = mRowIdMap[tok_idx, r_idx]
                        exp_id = Int32(0)
                        if cutlass.const_expr(WITH_PAD or WITH_PROBS):
                            exp_id = mRowIdMap[tok_idx, num_experts_or_topk + r_idx]
                        if cutlass.const_expr(WITH_PAD):
                            dst = dst + Int32(mPadOffsets[exp_id])
                        if cutlass.const_expr(WITH_PROBS):
                            p_val = mProbs[tok_idx, exp_id]
                            if col_tile == Int32(0):
                                mPermProbs[dst] = p_val
                            if _to_f32(p_val, PROBS_DTYPE) == Float32(0.0):
                                is_zero_prob = Int32(1)
                    s_dst[tidx] = dst
                    s_zero[tidx] = is_zero_prob

                cute.arch.sync_threads()

                out_u32_base = cute.recast_ptr(mOutU8.iterator, dtype=Uint32)
                j = Int32(0)
                while j < chunk_len:
                    dst_row = s_dst[j]
                    if dst_row >= Int32(0):
                        zero_slot = s_zero[j]
                        if scale_col < num_scale_cols:
                            dst_u32_off = (
                                Int64(dst_row) * Int64(num_scale_cols) + Int64(scale_col)
                            ) * Int64(MXFP8_BLOCK_SIZE // 4)
                            gO_u32 = cute.make_tensor(
                                out_u32_base + dst_u32_off,
                                cute.make_layout((MXFP8_BLOCK_SIZE // 4,)),
                            )
                            if cutlass.const_expr(WITH_PROBS):
                                if zero_slot != Int32(0):
                                    cute.autovec_copy(rZ_u32, gO_u32)
                                else:
                                    cute.autovec_copy(rO_u32, gO_u32)
                            else:
                                cute.autovec_copy(rO_u32, gO_u32)

                        if scale_col < padded_scale_cols:
                            s_off = _mxfp8_scale_offset(
                                dst_row, scale_col, padded_scale_cols, SWIZZLED_SCALES
                            )
                            out_sb = scale_byte
                            if cutlass.const_expr(WITH_PROBS):
                                if zero_slot != Int32(0):
                                    out_sb = Uint8(0)
                            mScaleU8[s_off] = out_sb
                    j = j + Int32(1)

                cute.arch.sync_threads()
                r_base = r_base + Int32(ROUTE_CHUNK)

    @cute.jit
    def _launch(
        mX: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mProbs: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mOutU8: cute.Tensor,
        mScaleU8: cute.Tensor,
        mPermProbs: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        _hidden_size: Int32,
        num_scale_cols: Int32,
        padded_scale_cols: Int32,
        grid_y: Int32,
        stream: CUstream,
    ):
        _permute_quantize_mxfp8_kernel(
            mX,
            mRowIdMap,
            mProbs,
            mPadOffsets,
            mOutU8,
            mScaleU8,
            mPermProbs,
            num_tokens,
            num_experts_or_topk,
            num_scale_cols,
            padded_scale_cols,
        ).launch(grid=(num_tokens, grid_y, 1), block=BLOCK, stream=stream)

    return _launch


@functools.lru_cache(maxsize=32)
def get_compiled_permute_quantize_mxfp8(
    in_dtype_str: str,
    fp8_dtype_str: str,
    probs_dtype_str: str,
    pad_dtype_str: str,
    is_index_map: bool,
    with_probs: bool,
    with_pad: bool,
    swizzled_scales: bool,
):
    """Compile and cache the fused permute + MXFP8 rowwise quantization kernel."""
    in_dtype = _DTYPE_MAP[in_dtype_str]
    probs_dtype = _DTYPE_MAP[probs_dtype_str]
    pad_dtype = _DTYPE_MAP[pad_dtype_str]
    launcher = _build_permute_quantize_mxfp8_launcher(
        in_dtype,
        fp8_dtype_str,
        probs_dtype,
        is_index_map,
        with_probs,
        with_pad,
        swizzled_scales,
    )
    h_sym = cute.sym_int32(divisibility=32)
    rm_fake = (
        _fake_1d(Int32, cute.sym_int32(), 4)
        if is_index_map
        else _fake_2d(Int32, (cute.sym_int32(), cute.sym_int32()), 4)
    )
    compiled = cute.compile(
        launcher,
        _fake_2d(in_dtype, (cute.sym_int32(), h_sym), 16),
        rm_fake,
        _fake_2d(probs_dtype, (cute.sym_int32(), cute.sym_int32()), 4),
        _fake_1d(pad_dtype, cute.sym_int32(), 4),
        _fake_1d(Uint8, cute.sym_int64(), 16),
        _fake_1d(Uint8, cute.sym_int64(), 4),
        _fake_1d(probs_dtype, cute.sym_int32(), 4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


# ======================================================================================
# 3. High-Throughput Vectorized Token Permute Kernel (BF16 / FP16 / FP32 / FP8 + Scale)
# ======================================================================================


def _build_permute_tokens_launcher(
    PROBS_DTYPE: Type[cutlass.Numeric],
    IS_INDEX_MAP: bool,
    WITH_PROBS: bool,
    WITH_SCALE: bool,
    WITH_PAD: bool,
    ALIGNED_16B: bool,
):
    """Vectorized token scatter operating on raw row bytes (works for all element types)."""
    BLOCK = 256
    ROUTE_CHUNK = 32

    @cute.kernel
    def _permute_tokens_kernel(
        mInBytes: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mProbs: cute.Tensor,
        mScaleInBytes: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mOutBytes: cute.Tensor,
        mScaleOutBytes: cute.Tensor,
        mPermProbs: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        row_bytes: Int32,
        scale_row_bytes: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok_idx, byte_tile, _ = cute.arch.block_idx()

        @cute.struct
        class SharedStorage:
            dst_rows: cute.struct.Align[cute.struct.MemRange[Int32, ROUTE_CHUNK], 16]
            zero_flags: cute.struct.Align[cute.struct.MemRange[Int32, ROUTE_CHUNK], 16]

        storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
        s_dst = storage.dst_rows.get_tensor(cute.make_layout((ROUTE_CHUNK,)))
        s_zero = storage.zero_flags.get_tensor(cute.make_layout((ROUTE_CHUNK,)))

        n_routed = Int32(0)
        if cutlass.const_expr(IS_INDEX_MAP):
            n_routed = num_experts_or_topk
        else:
            n_routed = mRowIdMap[tok_idx, Int32(2) * num_experts_or_topk]

        if n_routed > Int32(0):
            vec4_col = byte_tile * Int32(BLOCK) + tidx
            num_vec4 = row_bytes >> Int32(4)
            byte_off = vec4_col * Int32(16)
            in_base_addr = mInBytes.iterator.toint()
            out_base_addr = mOutBytes.iterator.toint()
            d0 = Uint32(0)
            d1 = Uint32(0)
            d2 = Uint32(0)
            d3 = Uint32(0)
            r_data_u8 = cute.make_rmem_tensor((16,), dtype=Uint8)
            for i in cutlass.range_constexpr(16):
                r_data_u8[i] = Uint8(0)

            if cutlass.const_expr(ALIGNED_16B):
                if vec4_col < num_vec4:
                    d0, d1, d2, d3 = _ld_global_lu_v4_u32(
                        in_base_addr + Int64(tok_idx) * Int64(row_bytes) + Int64(byte_off)
                    )
            else:
                src_row_base = Int64(tok_idx) * Int64(row_bytes)
                for i in cutlass.range_constexpr(16):
                    c_b = byte_off + Int32(i)
                    if c_b < row_bytes:
                        r_data_u8[i] = mInBytes[src_row_base + Int64(c_b)]

            r_base = Int32(0)
            while r_base < n_routed:
                chunk_len = n_routed - r_base
                if chunk_len > Int32(ROUTE_CHUNK):
                    chunk_len = Int32(ROUTE_CHUNK)

                if tidx < chunk_len:
                    r_idx = r_base + tidx
                    dst = Int32(-1)
                    is_zero = Int32(0)
                    if cutlass.const_expr(IS_INDEX_MAP):
                        dst = mRowIdMap[r_idx * num_tokens + tok_idx]
                        if cutlass.const_expr(WITH_PROBS):
                            if dst >= Int32(0):
                                p_val = mProbs[tok_idx, r_idx]
                                if byte_tile == Int32(0):
                                    mPermProbs[dst] = p_val
                                if _to_f32(p_val, PROBS_DTYPE) == Float32(0.0):
                                    is_zero = Int32(1)
                    else:
                        dst = mRowIdMap[tok_idx, r_idx]
                        exp_id = Int32(0)
                        if cutlass.const_expr(WITH_PAD or WITH_PROBS):
                            exp_id = mRowIdMap[tok_idx, num_experts_or_topk + r_idx]
                        if cutlass.const_expr(WITH_PAD):
                            dst = dst + Int32(mPadOffsets[exp_id])
                        if cutlass.const_expr(WITH_PROBS):
                            p_val = mProbs[tok_idx, exp_id]
                            if byte_tile == Int32(0):
                                mPermProbs[dst] = p_val
                            if _to_f32(p_val, PROBS_DTYPE) == Float32(0.0):
                                is_zero = Int32(1)
                    s_dst[tidx] = dst
                    s_zero[tidx] = is_zero

                cute.arch.sync_threads()

                j = Int32(0)
                while j < chunk_len:
                    dst_row = s_dst[j]
                    if dst_row >= Int32(0):
                        z_flag = s_zero[j]
                        if cutlass.const_expr(ALIGNED_16B):
                            if vec4_col < num_vec4:
                                dst_addr = (
                                    out_base_addr
                                    + Int64(dst_row) * Int64(row_bytes)
                                    + Int64(byte_off)
                                )
                                if cutlass.const_expr(WITH_PROBS):
                                    if z_flag != Int32(0):
                                        _st_global_v4_u32(
                                            dst_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                                        )
                                    else:
                                        _st_global_v4_u32(dst_addr, d0, d1, d2, d3)
                                else:
                                    _st_global_v4_u32(dst_addr, d0, d1, d2, d3)
                        else:
                            dst_row_base = Int64(dst_row) * Int64(row_bytes)
                            for i in cutlass.range_constexpr(16):
                                c_b = byte_off + Int32(i)
                                if c_b < row_bytes:
                                    val_b = r_data_u8[i]
                                    if cutlass.const_expr(WITH_PROBS):
                                        if z_flag != Int32(0):
                                            val_b = Uint8(0)
                                    mOutBytes[dst_row_base + Int64(c_b)] = val_b

                        if cutlass.const_expr(WITH_SCALE):
                            if byte_tile == Int32(0):
                                sb = tidx
                                s_in_base = Int64(tok_idx) * Int64(scale_row_bytes)
                                s_out_base = Int64(dst_row) * Int64(scale_row_bytes)
                                while sb < scale_row_bytes:
                                    mScaleOutBytes[s_out_base + Int64(sb)] = mScaleInBytes[
                                        s_in_base + Int64(sb)
                                    ]
                                    sb = sb + Int32(BLOCK)
                    j = j + Int32(1)

                cute.arch.sync_threads()
                r_base = r_base + Int32(ROUTE_CHUNK)

    @cute.jit
    def _launch(
        mInBytes: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mProbs: cute.Tensor,
        mScaleInBytes: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mOutBytes: cute.Tensor,
        mScaleOutBytes: cute.Tensor,
        mPermProbs: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        row_bytes: Int32,
        scale_row_bytes: Int32,
        grid_y: Int32,
        stream: CUstream,
    ):
        _permute_tokens_kernel(
            mInBytes,
            mRowIdMap,
            mProbs,
            mScaleInBytes,
            mPadOffsets,
            mOutBytes,
            mScaleOutBytes,
            mPermProbs,
            num_tokens,
            num_experts_or_topk,
            row_bytes,
            scale_row_bytes,
        ).launch(grid=(num_tokens, grid_y, 1), block=BLOCK, stream=stream)

    return _launch


@functools.lru_cache(maxsize=32)
def get_compiled_permute_tokens(
    probs_dtype_str: str,
    pad_dtype_str: str,
    is_index_map: bool,
    with_probs: bool,
    with_scale: bool,
    with_pad: bool,
    aligned_16b: bool,
):
    """Compile and cache the vectorized token permutation kernel."""
    probs_dtype = _DTYPE_MAP[probs_dtype_str]
    pad_dtype = _DTYPE_MAP[pad_dtype_str]
    launcher = _build_permute_tokens_launcher(
        probs_dtype, is_index_map, with_probs, with_scale, with_pad, aligned_16b
    )
    align_b = 16 if aligned_16b else 1
    rm_fake = (
        _fake_1d(Int32, cute.sym_int32(), 4)
        if is_index_map
        else _fake_2d(Int32, (cute.sym_int32(), cute.sym_int32()), 4)
    )
    compiled = cute.compile(
        launcher,
        _fake_1d(Uint8, cute.sym_int64(), align_b),
        rm_fake,
        _fake_2d(probs_dtype, (cute.sym_int32(), cute.sym_int32()), 4),
        _fake_1d(Uint8, cute.sym_int64(), 1),
        _fake_1d(pad_dtype, cute.sym_int32(), 4),
        _fake_1d(Uint8, cute.sym_int64(), align_b),
        _fake_1d(Uint8, cute.sym_int64(), 1),
        _fake_1d(probs_dtype, cute.sym_int32(), 4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


# ======================================================================================
# 4. Vectorized Unpermute Forward (& Permute Backward) Kernel
# ======================================================================================


def _build_unpermute_fwd_launcher(
    DTYPE: Type[cutlass.Numeric],
    PROBS_DTYPE: Type[cutlass.Numeric],
    IS_INDEX_MAP: bool,
    WITH_MERGING_PROBS: bool,
    UNPERMUTE_PROBS: bool,
    WITH_PAD: bool,
    ALIGNED_VEC: bool,
):
    """Vectorized token gather + FP32 weighted merge across routed experts."""
    BLOCK = 256
    VEC = (8 if is_packed16(DTYPE) else 4) if ALIGNED_VEC else 1
    ROUTE_CHUNK = 32

    @cute.kernel
    def _unpermute_fwd_kernel(
        mIn: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mMergingProbs: cute.Tensor,
        mPermProbs: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mOut: cute.Tensor,
        mUnpermProbs: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        hidden_size: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok_idx, col_tile, _ = cute.arch.block_idx()

        @cute.struct
        class SharedStorage:
            src_rows: cute.struct.Align[cute.struct.MemRange[Int32, ROUTE_CHUNK], 16]
            weights: cute.struct.Align[cute.struct.MemRange[Float32, ROUTE_CHUNK], 16]

        storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
        s_src = storage.src_rows.get_tensor(cute.make_layout((ROUTE_CHUNK,)))
        s_w = storage.weights.get_tensor(cute.make_layout((ROUTE_CHUNK,)))

        if cutlass.const_expr(UNPERMUTE_PROBS and not IS_INDEX_MAP):
            if col_tile == Int32(0):
                e_z = tidx
                while e_z < num_experts_or_topk:
                    mUnpermProbs[tok_idx, e_z] = _from_f32(Float32(0.0), PROBS_DTYPE)
                    e_z = e_z + Int32(BLOCK)
                cute.arch.sync_threads()

        n_routed = Int32(0)
        if cutlass.const_expr(IS_INDEX_MAP):
            n_routed = num_experts_or_topk
        else:
            n_routed = mRowIdMap[tok_idx, Int32(2) * num_experts_or_topk]

        vec_col = col_tile * Int32(BLOCK) + tidx
        num_vecs = hidden_size // Int32(VEC)
        col = vec_col * Int32(VEC)
        r_acc = cute.make_rmem_tensor((VEC,), dtype=Float32)
        for i in cutlass.range_constexpr(VEC):
            r_acc[i] = Float32(0.0)

        r_base = Int32(0)
        while r_base < n_routed:
            chunk_len = n_routed - r_base
            if chunk_len > Int32(ROUTE_CHUNK):
                chunk_len = Int32(ROUTE_CHUNK)

            if tidx < chunk_len:
                r_idx = r_base + tidx
                src = Int32(-1)
                w_val = Float32(1.0)
                if cutlass.const_expr(IS_INDEX_MAP):
                    src = mRowIdMap[r_idx * num_tokens + tok_idx]
                    if cutlass.const_expr(WITH_MERGING_PROBS):
                        w_val = _to_f32(mMergingProbs[tok_idx, r_idx], PROBS_DTYPE)
                else:
                    src = mRowIdMap[tok_idx, r_idx]
                    exp_id = Int32(0)
                    if cutlass.const_expr(WITH_PAD or WITH_MERGING_PROBS or UNPERMUTE_PROBS):
                        exp_id = mRowIdMap[tok_idx, num_experts_or_topk + r_idx]
                    if cutlass.const_expr(WITH_PAD):
                        src = src + Int32(mPadOffsets[exp_id])
                    if cutlass.const_expr(WITH_MERGING_PROBS):
                        w_val = _to_f32(mMergingProbs[tok_idx, exp_id], PROBS_DTYPE)
                    if cutlass.const_expr(UNPERMUTE_PROBS):
                        if col_tile == Int32(0):
                            mUnpermProbs[tok_idx, exp_id] = mPermProbs[src]
                s_src[tidx] = src
                s_w[tidx] = w_val

            cute.arch.sync_threads()

            if vec_col < num_vecs:
                j = Int32(0)
                while j < chunk_len:
                    src_row = s_src[j]
                    if src_row >= Int32(0):
                        w_f32 = s_w[j]
                        r_in = cute.make_rmem_tensor((VEC,), dtype=DTYPE)
                        if cutlass.const_expr(ALIGNED_VEC):
                            src_off = (Int64(src_row) * Int64(num_vecs) + Int64(vec_col)) * Int64(
                                VEC
                            )
                            g_in = cute.make_tensor(
                                mIn.iterator + src_off, cute.make_layout((VEC,))
                            )
                            cute.autovec_copy(g_in, r_in)
                        else:
                            r_in[0] = mIn[Int64(src_row) * Int64(hidden_size) + Int64(col)]
                        for i in cutlass.range_constexpr(VEC):
                            v_f32 = _to_f32(r_in[i], DTYPE)
                            if cutlass.const_expr(WITH_MERGING_PROBS):
                                v_f32 = v_f32 * w_f32
                            r_acc[i] = r_acc[i] + v_f32
                    j = j + Int32(1)

            cute.arch.sync_threads()
            r_base = r_base + Int32(ROUTE_CHUNK)

        if vec_col < num_vecs:
            r_out = cute.make_rmem_tensor((VEC,), dtype=DTYPE)
            for i in cutlass.range_constexpr(VEC):
                r_out[i] = _from_f32(r_acc[i], DTYPE)
            if cutlass.const_expr(ALIGNED_VEC):
                dst_off = (Int64(tok_idx) * Int64(num_vecs) + Int64(vec_col)) * Int64(VEC)
                g_out = cute.make_tensor(mOut.iterator + dst_off, cute.make_layout((VEC,)))
                cute.autovec_copy(r_out, g_out)
            else:
                mOut[Int64(tok_idx) * Int64(hidden_size) + Int64(col)] = r_out[0]

    @cute.jit
    def _launch(
        mIn: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mMergingProbs: cute.Tensor,
        mPermProbs: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mOut: cute.Tensor,
        mUnpermProbs: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        hidden_size: Int32,
        grid_y: Int32,
        stream: CUstream,
    ):
        _unpermute_fwd_kernel(
            mIn,
            mRowIdMap,
            mMergingProbs,
            mPermProbs,
            mPadOffsets,
            mOut,
            mUnpermProbs,
            num_tokens,
            num_experts_or_topk,
            hidden_size,
        ).launch(grid=(num_tokens, grid_y, 1), block=BLOCK, stream=stream)

    return _launch


@functools.lru_cache(maxsize=32)
def get_compiled_unpermute_fwd(
    dtype_str: str,
    probs_dtype_str: str,
    pad_dtype_str: str,
    is_index_map: bool,
    with_merging_probs: bool,
    unpermute_probs: bool,
    with_pad: bool,
    aligned_vec: bool,
):
    """Compile and cache the vectorized unpermute forward kernel."""
    dtype = _DTYPE_MAP[dtype_str]
    probs_dtype = _DTYPE_MAP[probs_dtype_str]
    pad_dtype = _DTYPE_MAP[pad_dtype_str]
    launcher = _build_unpermute_fwd_launcher(
        dtype,
        probs_dtype,
        is_index_map,
        with_merging_probs,
        unpermute_probs,
        with_pad,
        aligned_vec,
    )
    align_el = 16 if aligned_vec else 2
    rm_fake = (
        _fake_1d(Int32, cute.sym_int32(), 4)
        if is_index_map
        else _fake_2d(Int32, (cute.sym_int32(), cute.sym_int32()), 4)
    )
    compiled = cute.compile(
        launcher,
        _fake_1d(dtype, cute.sym_int64(), align_el),
        rm_fake,
        _fake_2d(probs_dtype, (cute.sym_int32(), cute.sym_int32()), 4),
        _fake_1d(probs_dtype, cute.sym_int32(), 4),
        _fake_1d(pad_dtype, cute.sym_int32(), 4),
        _fake_1d(dtype, cute.sym_int64(), align_el),
        _fake_2d(probs_dtype, (cute.sym_int32(), cute.sym_int32()), 4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


# ======================================================================================
# 5. Cooperative Batched-Reduce Unpermute Backward with Probs (coop.reduce_batched)
# ======================================================================================


def select_k_bucket(k_hint: int) -> int:
    """Bucket routed expert count into a compile-time batch size <= 32 for coop.reduce_batched."""
    if k_hint <= 2:
        return 2
    if k_hint <= 4:
        return 4
    if k_hint <= 8:
        return 8
    if k_hint <= 16:
        return 16
    return 32


def _build_unpermute_bwd_with_probs_launcher(
    DTYPE: Type[cutlass.Numeric],
    PROBS_DTYPE: Type[cutlass.Numeric],
    PROB_GRAD_DTYPE: Type[cutlass.Numeric],
    IS_INDEX_MAP: bool,
    WITH_PAD: bool,
    ALIGNED_VEC: bool,
    K_BUCKET: int,
):
    """2-warp cooperative unpermute backward using coop.reduce_batched + 128-bit streaming loads."""
    BLOCK = 64
    WARPS = BLOCK // 32
    VEC = (8 if is_packed16(DTYPE) else 4) if ALIGNED_VEC else 1
    PACKED16 = is_packed16(DTYPE)

    @cute.kernel
    def _unpermute_bwd_with_probs_kernel(
        mGradOut: cute.Tensor,
        mFwdIn: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mProbs: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mActGrad: cute.Tensor,
        mProbsGrad: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        hidden_size: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok_idx, _, _ = cute.arch.block_idx()
        warp = coop.this_warp()
        warp_id = tidx // Int32(32)
        lane = tidx & Int32(31)

        @cute.struct
        class SharedStorage:
            dst_rows: cute.struct.Align[cute.struct.MemRange[Int32, K_BUCKET], 16]
            exp_ids: cute.struct.Align[cute.struct.MemRange[Int32, K_BUCKET], 16]
            probs: cute.struct.Align[cute.struct.MemRange[Float32, K_BUCKET], 16]
            warp_sums: cute.struct.Align[cute.struct.MemRange[Float32, WARPS * K_BUCKET], 16]

        storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
        s_dst = storage.dst_rows.get_tensor(cute.make_layout((K_BUCKET,)))
        s_exp = storage.exp_ids.get_tensor(cute.make_layout((K_BUCKET,)))
        s_prob = storage.probs.get_tensor(cute.make_layout((K_BUCKET,)))
        s_warp_sums = storage.warp_sums.get_tensor(
            cute.make_layout((WARPS, K_BUCKET), stride=(K_BUCKET, 1))
        )

        if cutlass.const_expr(not IS_INDEX_MAP):
            e_z = tidx
            while e_z < num_experts_or_topk:
                mProbsGrad[tok_idx, e_z] = _from_f32(Float32(0.0), PROB_GRAD_DTYPE)
                e_z = e_z + Int32(BLOCK)
            cute.arch.sync_threads()

        n_routed = Int32(0)
        if cutlass.const_expr(IS_INDEX_MAP):
            n_routed = num_experts_or_topk
        else:
            n_routed = mRowIdMap[tok_idx, Int32(2) * num_experts_or_topk]

        dy_base_addr = mGradOut.iterator.toint()
        x_base_addr = mFwdIn.iterator.toint()
        dx_base_addr = mActGrad.iterator.toint()
        elem_bytes = Int64(2 if PACKED16 else 4)
        row_bytes_i64 = Int64(hidden_size) * elem_bytes

        k_base = Int32(0)
        while k_base < n_routed:
            chunk_k = n_routed - k_base
            if chunk_k > Int32(K_BUCKET):
                chunk_k = Int32(K_BUCKET)

            if tidx < Int32(K_BUCKET):
                dst_val = Int32(-1)
                exp_val = Int32(0)
                prob_val = Float32(0.0)
                if tidx < chunk_k:
                    r_idx = k_base + tidx
                    if cutlass.const_expr(IS_INDEX_MAP):
                        dst_val = mRowIdMap[r_idx * num_tokens + tok_idx]
                        exp_val = r_idx
                        prob_val = _to_f32(mProbs[tok_idx, r_idx], PROBS_DTYPE)
                    else:
                        dst_val = mRowIdMap[tok_idx, r_idx]
                        exp_val = mRowIdMap[tok_idx, num_experts_or_topk + r_idx]
                        if cutlass.const_expr(WITH_PAD):
                            dst_val = dst_val + Int32(mPadOffsets[exp_val])
                        prob_val = _to_f32(mProbs[tok_idx, exp_val], PROBS_DTYPE)
                s_dst[tidx] = dst_val
                s_exp[tidx] = exp_val
                s_prob[tidx] = prob_val

            cute.arch.sync_threads()

            # Register accumulator bridged to coop.ThreadData for batched warp reduction.
            r_accum = cute.make_rmem_tensor((K_BUCKET,), dtype=Float32)
            for k in cutlass.range_constexpr(K_BUCKET):
                r_accum[k] = Float32(0.0)

            num_vecs = hidden_size // Int32(VEC)
            vec_col = tidx
            while vec_col < num_vecs:
                if cutlass.const_expr(ALIGNED_VEC):
                    col_byte_off = Int64(vec_col) * Int64(16)
                    dy0, dy1, dy2, dy3 = _ld_global_lu_v4_u32(
                        dy_base_addr + Int64(tok_idx) * row_bytes_i64 + col_byte_off
                    )
                    r_dy_f32 = cute.make_rmem_tensor((VEC,), dtype=Float32)
                    if cutlass.const_expr(PACKED16):
                        x2_lo = x2_lo_to_f32_f16 if DTYPE is cutlass.Float16 else x2_lo_to_f32_bf16
                        x2_hi = x2_hi_to_f32_f16 if DTYPE is cutlass.Float16 else x2_hi_to_f32_bf16
                        cvt_x2 = (
                            _cvt_f32x2_to_f16x2 if DTYPE is cutlass.Float16 else cvt_f32x2_to_bf16x2
                        )
                        r_dy_f32[0] = x2_lo(dy0.bitcast(Int32))
                        r_dy_f32[1] = x2_hi(dy0.bitcast(Int32))
                        r_dy_f32[2] = x2_lo(dy1.bitcast(Int32))
                        r_dy_f32[3] = x2_hi(dy1.bitcast(Int32))
                        r_dy_f32[4] = x2_lo(dy2.bitcast(Int32))
                        r_dy_f32[5] = x2_hi(dy2.bitcast(Int32))
                        r_dy_f32[6] = x2_lo(dy3.bitcast(Int32))
                        r_dy_f32[7] = x2_hi(dy3.bitcast(Int32))

                        for k in cutlass.range_constexpr(K_BUCKET):
                            dst_k = s_dst[k]
                            if dst_k >= Int32(0):
                                p_k = s_prob[k]
                                dst_byte_off = Int64(dst_k) * row_bytes_i64 + col_byte_off
                                x0, x1, x2, x3 = _ld_global_lu_v4_u32(x_base_addr + dst_byte_off)
                                dx0 = cvt_x2(r_dy_f32[0] * p_k, r_dy_f32[1] * p_k).bitcast(Uint32)
                                dx1 = cvt_x2(r_dy_f32[2] * p_k, r_dy_f32[3] * p_k).bitcast(Uint32)
                                dx2 = cvt_x2(r_dy_f32[4] * p_k, r_dy_f32[5] * p_k).bitcast(Uint32)
                                dx3 = cvt_x2(r_dy_f32[6] * p_k, r_dy_f32[7] * p_k).bitcast(Uint32)
                                _st_global_v4_u32(dx_base_addr + dst_byte_off, dx0, dx1, dx2, dx3)

                                dot_part = (
                                    r_dy_f32[0] * x2_lo(x0.bitcast(Int32))
                                    + r_dy_f32[1] * x2_hi(x0.bitcast(Int32))
                                    + r_dy_f32[2] * x2_lo(x1.bitcast(Int32))
                                    + r_dy_f32[3] * x2_hi(x1.bitcast(Int32))
                                    + r_dy_f32[4] * x2_lo(x2.bitcast(Int32))
                                    + r_dy_f32[5] * x2_hi(x2.bitcast(Int32))
                                    + r_dy_f32[6] * x2_lo(x3.bitcast(Int32))
                                    + r_dy_f32[7] * x2_hi(x3.bitcast(Int32))
                                )
                                r_accum[k] = r_accum[k] + dot_part
                    else:
                        r_dy_f32[0] = dy0.bitcast(Float32)
                        r_dy_f32[1] = dy1.bitcast(Float32)
                        r_dy_f32[2] = dy2.bitcast(Float32)
                        r_dy_f32[3] = dy3.bitcast(Float32)

                        for k in cutlass.range_constexpr(K_BUCKET):
                            dst_k = s_dst[k]
                            if dst_k >= Int32(0):
                                p_k = s_prob[k]
                                dst_byte_off = Int64(dst_k) * row_bytes_i64 + col_byte_off
                                x0, x1, x2, x3 = _ld_global_lu_v4_u32(x_base_addr + dst_byte_off)
                                _st_global_v4_u32(
                                    dx_base_addr + dst_byte_off,
                                    (r_dy_f32[0] * p_k).bitcast(Uint32),
                                    (r_dy_f32[1] * p_k).bitcast(Uint32),
                                    (r_dy_f32[2] * p_k).bitcast(Uint32),
                                    (r_dy_f32[3] * p_k).bitcast(Uint32),
                                )
                                dot_part = (
                                    r_dy_f32[0] * x0.bitcast(Float32)
                                    + r_dy_f32[1] * x1.bitcast(Float32)
                                    + r_dy_f32[2] * x2.bitcast(Float32)
                                    + r_dy_f32[3] * x3.bitcast(Float32)
                                )
                                r_accum[k] = r_accum[k] + dot_part
                else:
                    dy_s = _to_f32(
                        mGradOut[Int64(tok_idx) * Int64(hidden_size) + Int64(vec_col)], DTYPE
                    )
                    for k in cutlass.range_constexpr(K_BUCKET):
                        dst_k = s_dst[k]
                        if dst_k >= Int32(0):
                            p_k = s_prob[k]
                            s_off = Int64(dst_k) * Int64(hidden_size) + Int64(vec_col)
                            x_s = _to_f32(mFwdIn[s_off], DTYPE)
                            mActGrad[s_off] = _from_f32(dy_s * p_k, DTYPE)
                            r_accum[k] = r_accum[k] + dy_s * x_s

                vec_col = vec_col + Int32(BLOCK)

            # Cooperative batched warp reduction: all K_BUCKET <= 32 dot products reduced at once!
            td_accum = coop.ThreadData.from_register_tensor(r_accum)
            td_warp = coop.reduce_batched(warp, td_accum, binary_op="sum")
            r_warp = cute.make_rmem_tensor((1,), dtype=Float32)
            r_warp.store(td_warp.to_tensor_ssa(like=r_warp))

            if lane < Int32(K_BUCKET):
                s_warp_sums[warp_id, lane] = r_warp[0]

            cute.arch.sync_threads()

            if warp_id == Int32(0) and lane < chunk_k:
                total_dot = Float32(0.0)
                for w in cutlass.range_constexpr(WARPS):
                    total_dot = total_dot + s_warp_sums[w, lane]
                exp_out = s_exp[lane]
                mProbsGrad[tok_idx, exp_out] = _from_f32(total_dot, PROB_GRAD_DTYPE)

            cute.arch.sync_threads()
            k_base = k_base + Int32(K_BUCKET)

    @cute.jit
    def _launch(
        mGradOut: cute.Tensor,
        mFwdIn: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mProbs: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mActGrad: cute.Tensor,
        mProbsGrad: cute.Tensor,
        num_tokens: Int32,
        num_experts_or_topk: Int32,
        hidden_size: Int32,
        stream: CUstream,
    ):
        _unpermute_bwd_with_probs_kernel(
            mGradOut,
            mFwdIn,
            mRowIdMap,
            mProbs,
            mPadOffsets,
            mActGrad,
            mProbsGrad,
            num_tokens,
            num_experts_or_topk,
            hidden_size,
        ).launch(grid=(num_tokens, 1, 1), block=BLOCK, stream=stream)

    return _launch


@functools.lru_cache(maxsize=32)
def get_compiled_unpermute_bwd_with_probs(
    dtype_str: str,
    probs_dtype_str: str,
    prob_grad_dtype_str: str,
    pad_dtype_str: str,
    is_index_map: bool,
    with_pad: bool,
    aligned_vec: bool,
    k_bucket: int,
):
    """Compile and cache the cooperative batched-reduce unpermute backward kernel."""
    dtype = _DTYPE_MAP[dtype_str]
    probs_dtype = _DTYPE_MAP[probs_dtype_str]
    prob_grad_dtype = _DTYPE_MAP[prob_grad_dtype_str]
    pad_dtype = _DTYPE_MAP[pad_dtype_str]
    launcher = _build_unpermute_bwd_with_probs_launcher(
        dtype,
        probs_dtype,
        prob_grad_dtype,
        is_index_map,
        with_pad,
        aligned_vec,
        k_bucket,
    )
    align_el = 16 if aligned_vec else 2
    rm_fake = (
        _fake_1d(Int32, cute.sym_int32(), 4)
        if is_index_map
        else _fake_2d(Int32, (cute.sym_int32(), cute.sym_int32()), 4)
    )
    compiled = cute.compile(
        launcher,
        _fake_1d(dtype, cute.sym_int64(), align_el),
        _fake_1d(dtype, cute.sym_int64(), align_el),
        rm_fake,
        _fake_2d(probs_dtype, (cute.sym_int32(), cute.sym_int32()), 4),
        _fake_1d(pad_dtype, cute.sym_int32(), 4),
        _fake_1d(dtype, cute.sym_int64(), align_el),
        _fake_2d(prob_grad_dtype, (cute.sym_int32(), cute.sym_int32()), 4),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)
