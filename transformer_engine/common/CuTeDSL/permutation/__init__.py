# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Cooperative MoE permutation and fused MXFP8 quantization kernels in CuTeDSL."""

from transformer_engine.common.CuTeDSL.permutation.metadata import (
    get_compiled_aligned_pad_offsets,
    get_compiled_exclusive_scan,
    get_compiled_index_multi_cta,
    get_compiled_index_single_cta,
    get_compiled_mask_row_id_map,
    mask_expert_tier,
    mask_tokens_per_cta,
)
from transformer_engine.common.CuTeDSL.permutation.permute_quantize import (
    MXFP8_BLOCK_SIZE,
    get_compiled_permute_quantize_mxfp8,
    get_compiled_permute_tokens,
    get_compiled_unpermute_bwd_with_probs,
    get_compiled_unpermute_fwd,
    get_compiled_zero_padding_gaps,
    select_k_bucket,
)

__all__ = [
    "MXFP8_BLOCK_SIZE",
    "get_compiled_aligned_pad_offsets",
    "get_compiled_exclusive_scan",
    "get_compiled_index_multi_cta",
    "get_compiled_index_single_cta",
    "get_compiled_mask_row_id_map",
    "get_compiled_permute_quantize_mxfp8",
    "get_compiled_permute_tokens",
    "get_compiled_unpermute_bwd_with_probs",
    "get_compiled_unpermute_fwd",
    "get_compiled_zero_padding_gaps",
    "mask_expert_tier",
    "mask_tokens_per_cta",
    "select_k_bucket",
]
