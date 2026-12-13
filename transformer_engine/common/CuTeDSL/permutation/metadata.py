# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Cooperative MoE routing metadata and aligned offset scan kernels using cuda.coop.cutlass."""

# Local @cute.struct classes are shared-memory storage descriptors, and CuTeDSL AST
# lowering requires explicit comparisons and branches instead of Python min()/chained ops.
# pylint: disable=missing-class-docstring,consider-using-min-builtin,chained-comparison

import functools
from typing import Type

import cutlass
from cutlass import cute
from cutlass import Int32, Int64, Uint8, Uint32, Uint64
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module
import cuda.coop.cutlass as coop

from transformer_engine.common.CuTeDSL.coop_utils import get_cute_compile_options

_HAS_HISTOGRAM_COMPOSITE = hasattr(coop, "histogram_init") and hasattr(
    coop, "histogram_composite"
)


def _unwrap_tvm_ffi(compiled):
    """Extract the underlying TVM-FFI callable to avoid Python wrapper overhead at launch."""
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
def _popc_u64(val: Uint64) -> Int32:
    """Count set bits in a 64-bit unsigned integer via PTX popc.b64."""
    return cute.arch.inline_ptx(
        "popc.b64 {$w0}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[val],
    )


@cute.jit
def _atomic_or_one_i32(ptr: cute.Pointer):
    """Set an int32 flag in global memory to non-zero."""
    cute.arch.inline_ptx(
        "{ .reg .s32 old; atom.global.or.b32 old, [{$r0}], 1; }",
        write_only_types=[],
        read_only_args=[ptr.toint()],
    )


# ======================================================================================
# 1. Cooperative Global Exclusive Scan over Multi-Tile Int32 Histograms
# ======================================================================================

_SCAN_BLOCK = 256
_SCAN_IPT = 4
_SCAN_TILE = _SCAN_BLOCK * _SCAN_IPT


@cute.kernel
def _block_exclusive_scan_multi_tile_kernel(
    mIn: cute.Tensor,
    mOut: cute.Tensor,
    mTotalOut: cute.Tensor,
    total_items: Int32,
    TOTAL_SLOT: cutlass.Constexpr[int],
):
    """Single-CTA multi-tile exclusive prefix sum using coop.load / coop.exclusive_scan."""
    tidx, _, _ = cute.arch.thread_idx()
    block = coop.this_block()
    num_full_tiles = total_items // Int32(_SCAN_TILE)
    rem_items = total_items - num_full_tiles * Int32(_SCAN_TILE)

    running_total = Int32(0)
    for tile in cutlass.range(num_full_tiles):
        offset = tile * Int32(_SCAN_TILE)
        vals = coop.load(block, mIn.iterator, items_per_thread=_SCAN_IPT, offset=offset)
        tile_agg = coop.ThreadData(1, dtype=Int32)
        sums = coop.exclusive_scan(
            block, vals, initial_value=running_total, aggregate_output=tile_agg
        )
        coop.store(block, mOut.iterator, sums, offset=offset)
        running_total = running_total + tile_agg[0]

    if rem_items > Int32(0):
        offset = num_full_tiles * Int32(_SCAN_TILE)
        vals = coop.load(
            block,
            mIn.iterator,
            items_per_thread=_SCAN_IPT,
            offset=offset,
            valid_items=rem_items,
            oob_default=0,
        )
        tile_agg = coop.ThreadData(1, dtype=Int32)
        sums = coop.exclusive_scan(
            block, vals, initial_value=running_total, aggregate_output=tile_agg
        )
        coop.store(block, mOut.iterator, sums, offset=offset, valid_items=rem_items)
        running_total = running_total + tile_agg[0]

    if tidx == Int32(0):
        mTotalOut[TOTAL_SLOT] = running_total


@cute.jit
def _launch_block_exclusive_scan_multi_tile(
    mIn: cute.Tensor,
    mOut: cute.Tensor,
    mTotalOut: cute.Tensor,
    total_items: Int32,
    stream: CUstream,
):
    _block_exclusive_scan_multi_tile_kernel(
        mIn, mOut, mTotalOut, total_items, 0
    ).launch(grid=(1, 1, 1), block=_SCAN_BLOCK, stream=stream)


@functools.lru_cache(maxsize=4)
def get_compiled_exclusive_scan():
    """Compile and cache the multi-tile cooperative exclusive scan kernel."""
    n_sym = cute.sym_int32()
    t_sym = cute.sym_int32()
    compiled = cute.compile(
        _launch_block_exclusive_scan_multi_tile,
        _fake_1d(Int32, n_sym, 4),
        _fake_1d(Int32, n_sym, 4),
        _fake_1d(Int32, t_sym, 4),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


# ======================================================================================
# 2. Cooperative Aligned Expert Padding Offset Scan
# ======================================================================================


def _build_aligned_pad_offsets_launcher():
    """Build a single-CTA cooperative aligned padding scan for up to 1024 experts."""
    BLOCK = 256
    IPT = 4

    @cute.kernel
    def _aligned_pad_offsets_kernel(
        mCounts: cute.Tensor,
        mTargetCounts: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mValidStarts: cute.Tensor,
        mSummary: cute.Tensor,
        num_experts: Int32,
        align_size: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block = coop.this_block()

        r_counts = cute.make_rmem_tensor((IPT,), dtype=Int32)
        r_targets = cute.make_rmem_tensor((IPT,), dtype=Int32)
        r_pad_lens = cute.make_rmem_tensor((IPT,), dtype=Int32)

        for i in cutlass.range_constexpr(IPT):
            e = tidx * Int32(IPT) + Int32(i)
            c = Int32(0)
            t = Int32(0)
            if e < num_experts:
                c = Int32(mCounts[e])
                t = ((c + align_size - Int32(1)) // align_size) * align_size
            r_counts[i] = c
            r_targets[i] = t
            r_pad_lens[i] = t - c

        td_counts = coop.ThreadData.from_register_tensor(r_counts)
        td_targets = coop.ThreadData.from_register_tensor(r_targets)
        td_pad_lens = coop.ThreadData.from_register_tensor(r_pad_lens)

        scratch = coop.TempStorage(auto_sync=True)
        total_valid_agg = coop.ThreadData(1, dtype=Int32)
        total_target_agg = coop.ThreadData(1, dtype=Int32)
        total_pad_agg = coop.ThreadData(1, dtype=Int32)

        td_valid_starts = coop.exclusive_sum(
            block, td_counts, aggregate_output=total_valid_agg, temp_storage=scratch
        )
        _td_target_starts = coop.exclusive_sum(
            block, td_targets, aggregate_output=total_target_agg, temp_storage=scratch
        )
        td_pad_offsets = coop.exclusive_sum(
            block, td_pad_lens, aggregate_output=total_pad_agg, temp_storage=scratch
        )

        r_valid_starts = cute.make_rmem_tensor((IPT,), dtype=Int32)
        r_pad_offsets = cute.make_rmem_tensor((IPT,), dtype=Int32)
        r_valid_starts.store(td_valid_starts.to_tensor_ssa(like=r_valid_starts))
        r_pad_offsets.store(td_pad_offsets.to_tensor_ssa(like=r_pad_offsets))

        for i in cutlass.range_constexpr(IPT):
            e = tidx * Int32(IPT) + Int32(i)
            if e < num_experts:
                mTargetCounts[e] = Int64(r_targets[i])
                mPadOffsets[e] = Int64(r_pad_offsets[i])
                mValidStarts[e] = r_valid_starts[i]

        if tidx == Int32(0):
            mSummary[0] = total_target_agg[0]
            mSummary[1] = total_pad_agg[0]
            mSummary[2] = total_valid_agg[0]

    @cute.jit
    def _launch(
        mCounts: cute.Tensor,
        mTargetCounts: cute.Tensor,
        mPadOffsets: cute.Tensor,
        mValidStarts: cute.Tensor,
        mSummary: cute.Tensor,
        num_experts: Int32,
        align_size: Int32,
        stream: CUstream,
    ):
        _aligned_pad_offsets_kernel(
            mCounts,
            mTargetCounts,
            mPadOffsets,
            mValidStarts,
            mSummary,
            num_experts,
            align_size,
        ).launch(grid=(1, 1, 1), block=BLOCK, stream=stream)

    return _launch


@functools.lru_cache(maxsize=8)
def get_compiled_aligned_pad_offsets(counts_dtype_str: str):
    """Compile and cache the cooperative aligned padding offset scan."""
    dtype_map = {"int32": Int32, "int64": Int64}
    counts_dtype = dtype_map[counts_dtype_str]
    launcher = _build_aligned_pad_offsets_launcher()
    e_sym = cute.sym_int32()
    s_sym = cute.sym_int32()
    compiled = cute.compile(
        launcher,
        _fake_1d(counts_dtype, e_sym, 4),
        _fake_1d(Int64, e_sym, 8),
        _fake_1d(Int64, e_sym, 8),
        _fake_1d(Int32, e_sym, 4),
        _fake_1d(Int32, s_sym, 4),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


# ======================================================================================
# 3. Cooperative Index-Map Metadata (map_type="index")
# ======================================================================================

# Single-CTA path for N_routes <= 8192: 1 launch using coop.load + 32-bit coop.radix_sort_pairs.
_IDX_SINGLE_BLOCK = 512
_IDX_SINGLE_IPT = 16
_IDX_SINGLE_TILE = _IDX_SINGLE_BLOCK * _IDX_SINGLE_IPT  # 8192
_IDX_MAX_EXPERT = (
    1024  # multi-CTA bins 0..1023 for non-negative experts, 1024 for -1, 1025 for OOB
)


@cute.kernel
def _index_row_id_map_single_cta_kernel(
    mIndices: cute.Tensor,
    mRowIdMap: cute.Tensor,
    mOverflow: cute.Tensor,
    num_tokens: Int32,
    top_k: Int32,
    num_routes: Int32,
    num_out_tokens: Int32,
):
    """Single-CTA cooperative index-map builder for num_routes <= 8192.

    Sorts full-width unsigned 32-bit keys identically to native
    ``nvte_device_radix_sort_pairs`` so arbitrary non-negative expert IDs,
    large positive capacity-drop sentinels, and negative EP rank-mask sentinels
    (e.g. ``-1 == 0xFFFFFFFF``) preserve exact ordering without overflow.
    """
    _ = mOverflow
    tidx, _, _ = cute.arch.thread_idx()
    block = coop.this_block()

    raw_keys = coop.load(
        block,
        mIndices.iterator,
        items_per_thread=_IDX_SINGLE_IPT,
        valid_items=num_routes,
        oob_default=-1,
    )

    r_raw = cute.make_rmem_tensor((_IDX_SINGLE_IPT,), dtype=Int32)
    r_raw.store(raw_keys.to_tensor_ssa(like=r_raw))

    r_ukeys = cute.make_rmem_tensor((_IDX_SINGLE_IPT,), dtype=Uint32)
    r_routes = cute.make_rmem_tensor((_IDX_SINGLE_IPT,), dtype=Int32)

    for i in cutlass.range_constexpr(_IDX_SINGLE_IPT):
        route_idx = tidx * Int32(_IDX_SINGLE_IPT) + Int32(i)
        r_routes[i] = route_idx
        if route_idx < num_routes:
            r_ukeys[i] = Uint32(r_raw[i])
        else:
            # Stable radix sort keeps valid routes (route_idx < num_routes,
            # including valid -1 == 0xFFFFFFFF) strictly ahead of OOB padding.
            r_ukeys[i] = Uint32(0xFFFFFFFF)

    td_ukeys = coop.ThreadData.from_register_tensor(r_ukeys)
    td_routes = coop.ThreadData.from_register_tensor(r_routes)

    _sorted_keys, sorted_routes = coop.radix_sort_pairs(
        block, td_ukeys, td_routes, begin_bit=0, end_bit=32
    )

    r_sorted_routes = cute.make_rmem_tensor((_IDX_SINGLE_IPT,), dtype=Int32)
    r_sorted_routes.store(sorted_routes.to_tensor_ssa(like=r_sorted_routes))

    for i in cutlass.range_constexpr(_IDX_SINGLE_IPT):
        sorted_pos = tidx * Int32(_IDX_SINGLE_IPT) + Int32(i)
        if sorted_pos < num_routes:
            src_route = r_sorted_routes[i]
            src_token = src_route // top_k
            src_k = src_route - src_token * top_k
            dst_val = sorted_pos
            if sorted_pos >= num_out_tokens:
                dst_val = Int32(-1)
            mRowIdMap[src_k * num_tokens + src_token] = dst_val


@cute.jit
def _launch_index_row_id_map_single_cta(
    mIndices: cute.Tensor,
    mRowIdMap: cute.Tensor,
    mOverflow: cute.Tensor,
    num_tokens: Int32,
    top_k: Int32,
    num_routes: Int32,
    num_out_tokens: Int32,
    stream: CUstream,
):
    _index_row_id_map_single_cta_kernel(
        mIndices, mRowIdMap, mOverflow, num_tokens, top_k, num_routes, num_out_tokens
    ).launch(grid=(1, 1, 1), block=_IDX_SINGLE_BLOCK, stream=stream)


@functools.lru_cache(maxsize=2)
def get_compiled_index_single_cta():
    """Compile and cache the single-CTA cooperative index-map kernel."""
    r_sym = cute.sym_int32()
    o_sym = cute.sym_int32()
    compiled = cute.compile(
        _launch_index_row_id_map_single_cta,
        _fake_1d(Int32, r_sym, 4),
        _fake_1d(Int32, r_sym, 4),
        _fake_1d(Int32, o_sym, 4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


# Multi-CTA 8-bit single-pass coop.radix_rank_keys path (for <= 254 experts + -1 + OOB)
_IDX_RANK8_BLOCK = 64
_IDX_RANK8_IPT = 16
_IDX_RANK8_TILE = _IDX_RANK8_BLOCK * _IDX_RANK8_IPT  # 1024
_IDX_RANK8_BINS = 256  # 0..253 valid experts, 254 for -1, 255 for OOB


@cute.kernel
def _index_stage1_radix_rank8_kernel(
    mIndices: cute.Tensor,
    mHist: cute.Tensor,
    mIntraRank: cute.Tensor,
    mBinOut: cute.Tensor,
    mOverflow: cute.Tensor,
    num_routes: Int32,
    num_ctas: Int32,
):
    """Multi-CTA Stage 1 using 8-bit coop.radix_rank_keys with exclusive_digit_prefix."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    block = coop.this_block()

    @cute.struct
    class SharedStorage:
        prefix: cute.struct.Align[cute.struct.MemRange[Int32, _IDX_RANK8_BINS + 1], 16]

    storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
    s_prefix = storage.prefix.get_tensor(cute.make_layout((_IDX_RANK8_BINS + 1,)))

    tile_offset = bidx * Int32(_IDX_RANK8_TILE)
    rem = num_routes - tile_offset
    valid = Int32(_IDX_RANK8_TILE)
    if rem < valid:
        valid = rem

    raw_keys = coop.load(
        block,
        mIndices.iterator,
        items_per_thread=_IDX_RANK8_IPT,
        offset=tile_offset,
        valid_items=valid,
        oob_default=-2,
    )
    r_raw = cute.make_rmem_tensor((_IDX_RANK8_IPT,), dtype=Int32)
    r_raw.store(raw_keys.to_tensor_ssa(like=r_raw))

    r_bins = cute.make_rmem_tensor((_IDX_RANK8_IPT,), dtype=Uint32)
    had_overflow = Int32(0)
    for i in cutlass.range_constexpr(_IDX_RANK8_IPT):
        local_pos = tidx * Int32(_IDX_RANK8_IPT) + Int32(i)
        if local_pos < valid:
            k = r_raw[i]
            if k >= Int32(0) and k < Int32(254):
                r_bins[i] = Uint32(k)
            elif k < Int32(0):
                r_bins[i] = Uint32(254)
            else:
                had_overflow = Int32(1)
                r_bins[i] = Uint32(254)
        else:
            r_bins[i] = Uint32(255)

    if had_overflow != Int32(0):
        _atomic_or_one_i32(mOverflow.iterator)

    td_bins = coop.ThreadData.from_register_tensor(r_bins)
    digit_prefixes = coop.ThreadData(4, dtype=Int32)  # 256 / 64 = 4 digits per thread
    td_ranks = coop.radix_rank_keys(
        block, td_bins, radix_bits=8, exclusive_digit_prefix=digit_prefixes
    )

    r_prefixes = cute.make_rmem_tensor((4,), dtype=Int32)
    r_prefixes.store(digit_prefixes.to_tensor_ssa(like=r_prefixes))
    for j in cutlass.range_constexpr(4):
        s_prefix[tidx * Int32(4) + Int32(j)] = r_prefixes[j]
    if tidx == Int32(0):
        s_prefix[_IDX_RANK8_BINS] = Int32(_IDX_RANK8_TILE)
    cute.arch.sync_threads()

    # Store expert-major histogram counts for bins 0..254 (bin 255 is OOB sentinel).
    for j in cutlass.range_constexpr(4):
        b = tidx * Int32(4) + Int32(j)
        if b < Int32(255):
            mHist[b * num_ctas + bidx] = s_prefix[b + Int32(1)] - s_prefix[b]

    r_ranks = cute.make_rmem_tensor((_IDX_RANK8_IPT,), dtype=Int32)
    r_ranks.store(td_ranks.to_tensor_ssa(like=r_ranks))
    r_intra = cute.make_rmem_tensor((_IDX_RANK8_IPT,), dtype=Int32)
    r_bin_i32 = cute.make_rmem_tensor((_IDX_RANK8_IPT,), dtype=Int32)
    for i in cutlass.range_constexpr(_IDX_RANK8_IPT):
        b_i32 = Int32(r_bins[i])
        r_bin_i32[i] = b_i32
        r_intra[i] = r_ranks[i] - s_prefix[b_i32]

    td_intra = coop.ThreadData.from_register_tensor(r_intra)
    td_bin_i32 = coop.ThreadData.from_register_tensor(r_bin_i32)
    coop.store(
        block, mIntraRank.iterator, td_intra, offset=tile_offset, valid_items=valid
    )
    coop.store(
        block, mBinOut.iterator, td_bin_i32, offset=tile_offset, valid_items=valid
    )


@cute.kernel
def _index_stage3_scatter_rank8_kernel(
    mIntraRank: cute.Tensor,
    mBinOut: cute.Tensor,
    mBase: cute.Tensor,
    mRowIdMap: cute.Tensor,
    num_tokens: Int32,
    top_k: Int32,
    num_routes: Int32,
    num_out_tokens: Int32,
    num_ctas: Int32,
):
    """Scatter final destination rows for the 8-bit coop.radix_rank_keys path."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    @cute.struct
    class SharedStorage:
        base: cute.struct.Align[cute.struct.MemRange[Int32, 256], 16]

    storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
    s_base = storage.base.get_tensor(cute.make_layout((256,)))

    if tidx < Int32(255):
        s_base[tidx] = mBase[tidx * num_ctas + bidx]
    cute.arch.sync_threads()

    tile_offset = bidx * Int32(_IDX_RANK8_TILE)
    for step in cutlass.range_constexpr(4):  # 256 threads * 4 = 1024 items
        route_idx = tile_offset + Int32(step * 256) + tidx
        if route_idx < num_routes:
            b = mBinOut[route_idx]
            global_pos = s_base[b] + mIntraRank[route_idx]
            src_token = route_idx // top_k
            src_k = route_idx - src_token * top_k
            dst_val = global_pos
            if global_pos >= num_out_tokens:
                dst_val = Int32(-1)
            mRowIdMap[src_k * num_tokens + src_token] = dst_val


# Multi-CTA 11-bit coop.histogram + coop.radix_sort_pairs path (<=1024 experts: 0..1023 + -1)
_IDX_MULTI_BLOCK = 256
_IDX_MULTI_IPT = 8
_IDX_MULTI_TILE = _IDX_MULTI_BLOCK * _IDX_MULTI_IPT  # 2048
_IDX_MULTI_ACTIVE_BINS = 1025  # 0..1023 experts, 1024 for -1
_IDX_MULTI_HIST_BINS = 1026  # +1 sentinel bin (1025) for tail OOB items
_IDX_MULTI_BPT = (_IDX_MULTI_HIST_BINS + _IDX_MULTI_BLOCK - 1) // _IDX_MULTI_BLOCK  # 5


@cute.kernel
def _index_stage1_hist_sort11_kernel(
    mIndices: cute.Tensor,
    mHist: cute.Tensor,
    mSortedRoute: cute.Tensor,
    mSortedPack: cute.Tensor,
    mOverflow: cute.Tensor,
    num_routes: Int32,
    num_ctas: Int32,
    USE_HIST_COMPOSITE: cutlass.Constexpr[bool],
):
    """Multi-CTA Stage 1 using coop histogram (bins=1026) + 11-bit radix_sort_pairs."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    block = coop.this_block()

    @cute.struct
    class SharedStorage:
        counts: cute.struct.Align[cute.struct.MemRange[Int32, _IDX_MULTI_HIST_BINS], 16]
        prefix: cute.struct.Align[
            cute.struct.MemRange[Int32, _IDX_MULTI_ACTIVE_BINS], 16
        ]

    storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
    s_counts = storage.counts.get_tensor(cute.make_layout((_IDX_MULTI_HIST_BINS,)))
    s_prefix = storage.prefix.get_tensor(cute.make_layout((_IDX_MULTI_ACTIVE_BINS,)))
    if cutlass.const_expr(USE_HIST_COMPOSITE):
        coop.histogram_init(block, s_counts)

    tile_offset = bidx * Int32(_IDX_MULTI_TILE)
    rem = num_routes - tile_offset
    valid = Int32(_IDX_MULTI_TILE)
    if rem < valid:
        valid = rem

    raw_keys = coop.load(
        block,
        mIndices.iterator,
        items_per_thread=_IDX_MULTI_IPT,
        offset=tile_offset,
        valid_items=valid,
        oob_default=-2,
    )
    r_raw = cute.make_rmem_tensor((_IDX_MULTI_IPT,), dtype=Int32)
    r_raw.store(raw_keys.to_tensor_ssa(like=r_raw))

    r_bins = cute.make_rmem_tensor((_IDX_MULTI_IPT,), dtype=Uint32)
    r_routes = cute.make_rmem_tensor((_IDX_MULTI_IPT,), dtype=Int32)
    had_overflow = Int32(0)

    for i in cutlass.range_constexpr(_IDX_MULTI_IPT):
        local_pos = tidx * Int32(_IDX_MULTI_IPT) + Int32(i)
        r_routes[i] = tile_offset + local_pos
        if local_pos < valid:
            k = r_raw[i]
            if k >= Int32(0) and k < Int32(_IDX_MAX_EXPERT):
                r_bins[i] = Uint32(k)
            elif k == Int32(-1):
                r_bins[i] = Uint32(_IDX_MAX_EXPERT)
            else:
                had_overflow = Int32(1)
                r_bins[i] = Uint32(_IDX_MAX_EXPERT)
        else:
            # Sentinel bin 1025 absorbs all padded OOB items per coop.histogram contract.
            r_bins[i] = Uint32(_IDX_MULTI_ACTIVE_BINS)

    if had_overflow != Int32(0):
        _atomic_or_one_i32(mOverflow.iterator)

    td_bins = coop.ThreadData.from_register_tensor(r_bins)
    td_routes = coop.ThreadData.from_register_tensor(r_routes)

    if cutlass.const_expr(USE_HIST_COMPOSITE):
        coop.histogram_composite(block, td_bins, s_counts)
    else:
        tile_c = coop.histogram(
            block,
            td_bins,
            bins=_IDX_MULTI_HIST_BINS,
            bins_per_thread=_IDX_MULTI_BPT,
            algorithm="atomic",
        )
        for j in cutlass.range_constexpr(_IDX_MULTI_BPT):
            b_s = tidx + Int32(j * _IDX_MULTI_BLOCK)
            if b_s < Int32(_IDX_MULTI_HIST_BINS):
                s_counts[b_s] = tile_c[j]
        cute.arch.sync_threads()

    for j in cutlass.range_constexpr(_IDX_MULTI_BPT):
        b = tidx + Int32(j * _IDX_MULTI_BLOCK)
        if b < Int32(_IDX_MULTI_ACTIVE_BINS):
            mHist[b * num_ctas + bidx] = s_counts[b]

    # Compute blocked intra-CTA bin prefix sum so s_pos - s_prefix[b] gives exact intra-CTA rank.
    r_blk_counts = cute.make_rmem_tensor((_IDX_MULTI_BPT,), dtype=Int32)
    for j in cutlass.range_constexpr(_IDX_MULTI_BPT):
        b_blk = tidx * Int32(_IDX_MULTI_BPT) + Int32(j)
        c_val = Int32(0)
        if b_blk < Int32(_IDX_MULTI_ACTIVE_BINS):
            c_val = s_counts[b_blk]
        r_blk_counts[j] = c_val
    td_blk_counts = coop.ThreadData.from_register_tensor(r_blk_counts)
    td_blk_prefix = coop.exclusive_sum(block, td_blk_counts)
    r_blk_prefix = cute.make_rmem_tensor((_IDX_MULTI_BPT,), dtype=Int32)
    r_blk_prefix.store(td_blk_prefix.to_tensor_ssa(like=r_blk_prefix))
    for j in cutlass.range_constexpr(_IDX_MULTI_BPT):
        b_blk = tidx * Int32(_IDX_MULTI_BPT) + Int32(j)
        if b_blk < Int32(_IDX_MULTI_ACTIVE_BINS):
            s_prefix[b_blk] = r_blk_prefix[j]
    cute.arch.sync_threads()

    sorted_bins, sorted_routes = coop.radix_sort_pairs(
        block, td_bins, td_routes, begin_bit=0, end_bit=11
    )
    r_sbins = cute.make_rmem_tensor((_IDX_MULTI_IPT,), dtype=Uint32)
    r_sroutes = cute.make_rmem_tensor((_IDX_MULTI_IPT,), dtype=Int32)
    r_sbins.store(sorted_bins.to_tensor_ssa(like=r_sbins))
    r_sroutes.store(sorted_routes.to_tensor_ssa(like=r_sroutes))

    r_pack = cute.make_rmem_tensor((_IDX_MULTI_IPT,), dtype=Int32)
    for i in cutlass.range_constexpr(_IDX_MULTI_IPT):
        s_pos = tidx * Int32(_IDX_MULTI_IPT) + Int32(i)
        b_i32 = Int32(r_sbins[i])
        intra = Int32(0)
        if s_pos < valid and b_i32 < Int32(_IDX_MULTI_ACTIVE_BINS):
            intra = s_pos - s_prefix[b_i32]
        # Pack (bin << 16) | intra_offset (intra < 2048, bin <= 1024).
        r_pack[i] = (b_i32 << Int32(16)) | (intra & Int32(0xFFFF))

    td_pack = coop.ThreadData.from_register_tensor(r_pack)
    coop.store(
        block,
        mSortedRoute.iterator,
        sorted_routes,
        offset=tile_offset,
        valid_items=valid,
    )
    coop.store(
        block, mSortedPack.iterator, td_pack, offset=tile_offset, valid_items=valid
    )


@cute.kernel
def _index_stage3_scatter_sort11_kernel(
    mSortedRoute: cute.Tensor,
    mSortedPack: cute.Tensor,
    mBase: cute.Tensor,
    mRowIdMap: cute.Tensor,
    num_tokens: Int32,
    top_k: Int32,
    num_routes: Int32,
    num_out_tokens: Int32,
    num_ctas: Int32,
):
    """Scatter final destination rows for the 11-bit coop.histogram + radix_sort_pairs path."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    @cute.struct
    class SharedStorage:
        base: cute.struct.Align[cute.struct.MemRange[Int32, _IDX_MULTI_ACTIVE_BINS], 16]

    storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
    s_base = storage.base.get_tensor(cute.make_layout((_IDX_MULTI_ACTIVE_BINS,)))

    for j in cutlass.range_constexpr(_IDX_MULTI_BPT):
        b = tidx + Int32(j * _IDX_MULTI_BLOCK)
        if b < Int32(_IDX_MULTI_ACTIVE_BINS):
            s_base[b] = mBase[b * num_ctas + bidx]
    cute.arch.sync_threads()

    tile_offset = bidx * Int32(_IDX_MULTI_TILE)
    for step in cutlass.range_constexpr(_IDX_MULTI_IPT):
        pos = tile_offset + Int32(step * _IDX_MULTI_BLOCK) + tidx
        if pos < num_routes:
            pack = mSortedPack[pos]
            src_route = mSortedRoute[pos]
            b = pack >> Int32(16)
            intra = pack & Int32(0xFFFF)
            global_pos = s_base[b] + intra
            src_token = src_route // top_k
            src_k = src_route - src_token * top_k
            dst_val = global_pos
            if global_pos >= num_out_tokens:
                dst_val = Int32(-1)
            mRowIdMap[src_k * num_tokens + src_token] = dst_val


@cute.jit
def _launch_index_multi_rank8(
    mIndices: cute.Tensor,
    mRowIdMap: cute.Tensor,
    mHist: cute.Tensor,
    mBase: cute.Tensor,
    mIntraRank: cute.Tensor,
    mBinOut: cute.Tensor,
    mOverflow: cute.Tensor,
    num_tokens: Int32,
    top_k: Int32,
    num_routes: Int32,
    num_out_tokens: Int32,
    num_ctas: Int32,
    stream: CUstream,
):
    _index_stage1_radix_rank8_kernel(
        mIndices, mHist, mIntraRank, mBinOut, mOverflow, num_routes, num_ctas
    ).launch(grid=(num_ctas, 1, 1), block=_IDX_RANK8_BLOCK, stream=stream)
    _block_exclusive_scan_multi_tile_kernel(
        mHist, mBase, mOverflow, Int32(255) * num_ctas, 1
    ).launch(grid=(1, 1, 1), block=_SCAN_BLOCK, stream=stream)
    _index_stage3_scatter_rank8_kernel(
        mIntraRank,
        mBinOut,
        mBase,
        mRowIdMap,
        num_tokens,
        top_k,
        num_routes,
        num_out_tokens,
        num_ctas,
    ).launch(grid=(num_ctas, 1, 1), block=256, stream=stream)


def _build_index_multi_sort11_launcher(use_hist_composite: bool):
    @cute.jit
    def _launch_index_multi_sort11(
        mIndices: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mHist: cute.Tensor,
        mBase: cute.Tensor,
        mSortedRoute: cute.Tensor,
        mSortedPack: cute.Tensor,
        mOverflow: cute.Tensor,
        num_tokens: Int32,
        top_k: Int32,
        num_routes: Int32,
        num_out_tokens: Int32,
        num_ctas: Int32,
        stream: CUstream,
    ):
        _index_stage1_hist_sort11_kernel(
            mIndices,
            mHist,
            mSortedRoute,
            mSortedPack,
            mOverflow,
            num_routes,
            num_ctas,
            use_hist_composite,
        ).launch(grid=(num_ctas, 1, 1), block=_IDX_MULTI_BLOCK, stream=stream)
        _block_exclusive_scan_multi_tile_kernel(
            mHist, mBase, mOverflow, Int32(_IDX_MULTI_ACTIVE_BINS) * num_ctas, 1
        ).launch(grid=(1, 1, 1), block=_SCAN_BLOCK, stream=stream)
        _index_stage3_scatter_sort11_kernel(
            mSortedRoute,
            mSortedPack,
            mBase,
            mRowIdMap,
            num_tokens,
            top_k,
            num_routes,
            num_out_tokens,
            num_ctas,
        ).launch(grid=(num_ctas, 1, 1), block=_IDX_MULTI_BLOCK, stream=stream)

    return _launch_index_multi_sort11


@functools.lru_cache(maxsize=8)
def _get_compiled_index_multi_cta_cached(use_rank8: bool, use_hist_composite: bool):
    r_sym = cute.sym_int32()
    h_sym = cute.sym_int32()
    o_sym = cute.sym_int32()
    launcher = (
        _launch_index_multi_rank8
        if use_rank8
        else _build_index_multi_sort11_launcher(use_hist_composite)
    )
    compiled = cute.compile(
        launcher,
        _fake_1d(Int32, r_sym, 4),
        _fake_1d(Int32, r_sym, 4),
        _fake_1d(Int32, h_sym, 4),
        _fake_1d(Int32, h_sym, 4),
        _fake_1d(Int32, r_sym, 4),
        _fake_1d(Int32, r_sym, 4),
        _fake_1d(Int32, o_sym, 4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)


def get_compiled_index_multi_cta(
    use_rank8: bool = False,
    use_hist_composite: bool | None = None,
):
    """Compile and cache the multi-CTA cooperative index-map pipeline."""
    use_hc = (
        bool(_HAS_HISTOGRAM_COMPOSITE)
        if use_hist_composite is None
        else bool(use_hist_composite)
    )
    return _get_compiled_index_multi_cta_cached(bool(use_rank8), use_hc)


# ======================================================================================
# 4. Cooperative Mask-Map Metadata (map_type="mask", up to 1024 experts)
# ======================================================================================


def mask_expert_tier(num_experts: int) -> int:
    """Bucket num_experts into a compile-time power-of-two capacity <= 1024."""
    for tier in (32, 64, 128, 256, 512, 1024):
        if num_experts <= tier:
            return tier
    return 0


def mask_tokens_per_cta(e_tier: int) -> int:
    """Choose tokens per CTA so shared memory stays <= 32 KB across all expert tiers."""
    return 32 if e_tier > 512 else 64


def _build_mask_row_id_map_launcher(
    MASK_DTYPE: Type[cutlass.Numeric],
    E_TIER: int,
):
    """Build the 3-stage cooperative mask-map row_id_map pipeline for (MASK_DTYPE, E_TIER)."""
    BLOCK = 256
    WARPS = BLOCK // 32
    TOK_TILE = mask_tokens_per_cta(E_TIER)  # 64 (or 32 for E_TIER == 1024)
    EXPERTS_PER_THREAD = max(1, (E_TIER + BLOCK - 1) // BLOCK)
    WARP_CHUNKS = E_TIER // 32
    TOK_PER_WARP = TOK_TILE // WARPS

    @cute.kernel
    def _mask_stage1_pack_bitmask_kernel(
        mRoutingMap: cute.Tensor,
        mBitmask: cute.Tensor,
        mHist: cute.Tensor,
        num_tokens: Int32,
        num_experts: Int32,
        num_ctas: Int32,
    ):
        """Coalesced load of routing_map[T, E] -> per-expert 64-token bitmasks + counts."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        @cute.struct
        class SharedStorage:
            tile: cute.struct.Align[cute.struct.MemRange[Uint8, TOK_TILE * E_TIER], 16]

        storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
        s_tile = storage.tile.get_tensor(
            cute.make_layout((TOK_TILE, E_TIER), stride=(E_TIER, 1))
        )

        tok_start = bidx * Int32(TOK_TILE)
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        t_loc = warp_id
        while t_loc < Int32(TOK_TILE):
            t_glb = tok_start + t_loc
            e_col = lane
            if t_glb < num_tokens:
                while e_col < num_experts:
                    val_u8 = Uint8(0)
                    if mRoutingMap[t_glb, e_col] != MASK_DTYPE(0):
                        val_u8 = Uint8(1)
                    s_tile[t_loc, e_col] = val_u8
                    e_col = e_col + Int32(32)
            else:
                while e_col < num_experts:
                    s_tile[t_loc, e_col] = Uint8(0)
                    e_col = e_col + Int32(32)
            t_loc = t_loc + Int32(WARPS)

        cute.arch.sync_threads()

        for j in cutlass.range_constexpr(EXPERTS_PER_THREAD):
            e = tidx + Int32(j * BLOCK)
            if e < num_experts:
                mask_u64 = Uint64(0)
                for t_loc in cutlass.range(TOK_TILE, unroll_full=True):
                    if s_tile[t_loc, e] != Uint8(0):
                        mask_u64 = mask_u64 | (Uint64(1) << Uint64(t_loc))
                slot = e * num_ctas + bidx
                mBitmask[slot] = mask_u64
                mHist[slot] = _popc_u64(mask_u64)

    @cute.kernel
    def _mask_stage3_emit_row_id_map_kernel(
        mBitmask: cute.Tensor,
        mBase: cute.Tensor,
        mRowIdMap: cute.Tensor,
        num_tokens: Int32,
        num_experts: Int32,
        num_out_tokens: Int32,
        num_ctas: Int32,
    ):
        """Compact active routed experts per token via coop.reduce + coop.exclusive_scan."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = coop.this_warp()
        warp_id = tidx // Int32(32)
        lane = tidx & Int32(31)

        @cute.struct
        class SharedStorage:
            bitmask: cute.struct.Align[cute.struct.MemRange[Uint64, E_TIER], 16]
            base: cute.struct.Align[cute.struct.MemRange[Int32, E_TIER], 16]

        storage = cutlass.memory.SmemAllocator().allocate(SharedStorage)
        s_bitmask = storage.bitmask.get_tensor(cute.make_layout((E_TIER,)))
        s_base = storage.base.get_tensor(cute.make_layout((E_TIER,)))

        for j in cutlass.range_constexpr(EXPERTS_PER_THREAD):
            e = tidx + Int32(j * BLOCK)
            if e < num_experts:
                slot = e * num_ctas + bidx
                s_bitmask[e] = mBitmask[slot]
                s_base[e] = mBase[slot]
            elif e < Int32(E_TIER):
                s_bitmask[e] = Uint64(0)
                s_base[e] = Int32(0)

        cute.arch.sync_threads()

        tok_start = bidx * Int32(TOK_TILE)
        for step in cutlass.range_constexpr(TOK_PER_WARP):
            t_loc = warp_id * Int32(TOK_PER_WARP) + Int32(step)
            t_glb = tok_start + t_loc
            if t_glb < num_tokens:
                tok_bit = Uint64(1) << Uint64(t_loc)
                prefix_mask = tok_bit - Uint64(1)

                # Pass 1 in SMEM: count kept routes for this token using warp coop.reduce.
                n_routed = Int32(0)
                for c in cutlass.range_constexpr(WARP_CHUNKS):
                    e = Int32(c * 32) + lane
                    valid_i32 = Int32(0)
                    if e < num_experts:
                        bm = s_bitmask[e]
                        if (bm & tok_bit) != Uint64(0):
                            dst = s_base[e] + _popc_u64(bm & prefix_mask)
                            if dst < num_out_tokens:
                                valid_i32 = Int32(1)
                    chunk_sum = coop.reduce(warp, valid_i32, binary_op="sum")
                    # coop.reduce returns the total on lane 0; broadcast via warp exclusive_scanagg
                    # or shfl_sync. Using cute.arch.shuffle_sync_i32 broadcasts lane 0 cleanly.
                    n_routed = n_routed + cute.arch.shuffle_sync(chunk_sum, Int32(0))

                if lane == Int32(0):
                    mRowIdMap[t_glb, Int32(2) * num_experts] = n_routed

                # Pass 2 in SMEM: compact via warp coop.exclusive_scan and write descending slots.
                if n_routed > Int32(0):
                    running_rank = Int32(0)
                    for c in cutlass.range_constexpr(WARP_CHUNKS):
                        e = Int32(c * 32) + lane
                        valid_i32 = Int32(0)
                        dst = Int32(-1)
                        if e < num_experts:
                            bm = s_bitmask[e]
                            if (bm & tok_bit) != Uint64(0):
                                cand_dst = s_base[e] + _popc_u64(bm & prefix_mask)
                                if cand_dst < num_out_tokens:
                                    valid_i32 = Int32(1)
                                    dst = cand_dst
                        step_agg = coop.ThreadData(1, dtype=Int32)
                        rank = coop.exclusive_scan(
                            warp,
                            valid_i32,
                            initial_value=running_rank,
                            aggregate_output=step_agg,
                        )
                        if valid_i32 != Int32(0):
                            out_slot = n_routed - Int32(1) - rank
                            mRowIdMap[t_glb, out_slot] = dst
                            mRowIdMap[t_glb, num_experts + out_slot] = e
                        running_rank = running_rank + step_agg[0]

    @cute.jit
    def _launch(
        mRoutingMap: cute.Tensor,
        mRowIdMap: cute.Tensor,
        mBitmask: cute.Tensor,
        mHist: cute.Tensor,
        mBase: cute.Tensor,
        mTotalValid: cute.Tensor,
        num_tokens: Int32,
        num_experts: Int32,
        num_out_tokens: Int32,
        num_ctas: Int32,
        stream: CUstream,
    ):
        _mask_stage1_pack_bitmask_kernel(
            mRoutingMap, mBitmask, mHist, num_tokens, num_experts, num_ctas
        ).launch(grid=(num_ctas, 1, 1), block=BLOCK, stream=stream)
        _block_exclusive_scan_multi_tile_kernel(
            mHist, mBase, mTotalValid, num_experts * num_ctas, 0
        ).launch(grid=(1, 1, 1), block=_SCAN_BLOCK, stream=stream)
        _mask_stage3_emit_row_id_map_kernel(
            mBitmask,
            mBase,
            mRowIdMap,
            num_tokens,
            num_experts,
            num_out_tokens,
            num_ctas,
        ).launch(grid=(num_ctas, 1, 1), block=BLOCK, stream=stream)

    return _launch


@functools.lru_cache(maxsize=24)
def get_compiled_mask_row_id_map(mask_dtype_str: str, e_tier: int):
    """Compile and cache the cooperative mask-map row_id_map pipeline."""
    dtype_map = {"uint8": Uint8, "int32": Int32, "int64": Int64}
    mask_dtype = dtype_map[mask_dtype_str]
    launcher = _build_mask_row_id_map_launcher(mask_dtype, e_tier)

    t_sym = cute.sym_int32()
    e_sym = cute.sym_int32()
    rm_cols_sym = cute.sym_int32()
    ws_sym = cute.sym_int32()
    tot_sym = cute.sym_int32()

    compiled = cute.compile(
        launcher,
        _fake_2d(mask_dtype, (t_sym, e_sym), 1),
        _fake_2d(Int32, (t_sym, rm_cols_sym), 4),
        _fake_1d(Uint64, ws_sym, 8),
        _fake_1d(Int32, ws_sym, 4),
        _fake_1d(Int32, ws_sym, 4),
        _fake_1d(Int32, tot_sym, 4),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=get_cute_compile_options(),
    )
    return _unwrap_tvm_ffi(compiled)
