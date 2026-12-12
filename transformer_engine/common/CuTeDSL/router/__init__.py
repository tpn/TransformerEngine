# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""CuTeDSL fused Tensor Core MoE router GEMM + cooperative Top-K and histogram kernels."""

from .fused_router_gemm import (
    get_compiled_fused_router_gemm,
    get_compiled_small_batch_router_topk,
    router_expert_tier,
    router_k_bucket,
)

__all__ = [
    "get_compiled_fused_router_gemm",
    "get_compiled_small_batch_router_topk",
    "router_expert_tier",
    "router_k_bucket",
]
