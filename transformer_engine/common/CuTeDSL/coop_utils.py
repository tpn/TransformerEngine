# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Runtime capability checks and configuration gating for cuda.coop.cutlass in CuTeDSL."""

import ctypes
import functools
from importlib.metadata import PackageNotFoundError, version
import logging
import os
from typing import Optional, Tuple, Union

from packaging.version import Version

logger = logging.getLogger("transformer_engine.cutedsl.coop")

# Process-local override used by tests and benchmarks to toggle cuda.coop.cutlass
# without restarting Python. None defers to environment and toolchain checks.
_COOP_CUTLASS_ENABLED_OVERRIDE: Optional[bool] = None

# Toolchain bounds required by cuda-coop-cutlass 0.1.x:
#   nvidia-cutlass-dsl[cu13]>=4.9.0.dev1,<5 and CUDA 13 (13.1-13.4 NVRTC/nvJitLink).
#   Note: nvidia-cutlass-dsl 4.9.x embeds NVVM/nvJitLink 13.4, so NVRTC > 13.4 LTO-IR
#   containers must fall back cleanly until cutlass-dsl ships NVVM >= 13.5.
_MIN_CUTLASS_DSL_VERSION = Version("4.9.0.dev1")
_MAX_CUTLASS_DSL_VERSION = Version("5.0.0")
_SUPPORTED_CUDA_MAJOR = 13
_MIN_SUPPORTED_NVRTC_MINOR = 1
_MAX_SUPPORTED_NVRTC_MINOR = 4


def set_coop_cutlass_enabled(enabled: Optional[bool]) -> None:
    """Override whether cuda.coop.cutlass CuTeDSL kernels are enabled.

    Pass ``True`` or ``False`` to force enable/disable (provided toolchain requirements
    are met when enabling), or ``None`` to restore default environment-driven gating.
    """
    global _COOP_CUTLASS_ENABLED_OVERRIDE
    _COOP_CUTLASS_ENABLED_OVERRIDE = enabled


def get_coop_cutlass_enabled_override() -> Optional[bool]:
    """Return the active runtime override set via :func:`set_coop_cutlass_enabled`."""
    return _COOP_CUTLASS_ENABLED_OVERRIDE


def _query_nvrtc_version() -> Optional[Tuple[int, int]]:  # pylint: disable=c-extension-no-member
    """Return the active NVRTC (major, minor) version, or None if unavailable."""
    try:
        from cuda.bindings import nvrtc  # pylint: disable=import-outside-toplevel

        err, major, minor = nvrtc.nvrtcVersion()
        if int(err) != 0:
            return None
        return (int(major), int(minor))
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    try:
        lib = ctypes.CDLL("libnvrtc.so")
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        if lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) == 0:
            return (int(major.value), int(minor.value))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return None


@functools.lru_cache(maxsize=1)
def _check_coop_toolchain() -> Tuple[bool, str]:
    """Check static package and CUDA 13 toolchain requirements for cuda.coop.cutlass."""
    try:
        import cutlass  # pylint: disable=import-outside-toplevel,unused-import
        import tvm_ffi  # pylint: disable=import-outside-toplevel,unused-import
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return (
            False,
            f"CuTeDSL dependencies (nvidia-cutlass-dsl / apache-tvm-ffi) unavailable: {exc}",
        )

    try:
        dsl_ver = Version(version("nvidia-cutlass-dsl"))
    except PackageNotFoundError:
        return False, "Package 'nvidia-cutlass-dsl' is not installed."

    if not _MIN_CUTLASS_DSL_VERSION <= dsl_ver < _MAX_CUTLASS_DSL_VERSION:
        return (
            False,
            "cuda.coop.cutlass requires nvidia-cutlass-dsl>=4.9.0.dev1,<5, " f"found {dsl_ver}.",
        )

    try:
        import cuda.coop.cutlass as _coop  # pylint: disable=import-outside-toplevel,unused-import
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return False, f"Optional package 'cuda-coop-cutlass' is not available: {exc}"

    nvrtc_ver = _query_nvrtc_version()
    if nvrtc_ver is None:
        return False, "Could not query CUDA NVRTC version required by cuda.coop.cutlass."

    major, minor = nvrtc_ver
    if (
        major != _SUPPORTED_CUDA_MAJOR
        or not _MIN_SUPPORTED_NVRTC_MINOR <= minor <= _MAX_SUPPORTED_NVRTC_MINOR
    ):
        return (
            False,
            "cuda.coop.cutlass requires CUDA 13 (NVRTC 13.1-13.4), "
            f"found NVRTC {major}.{minor}.",
        )

    return True, ""


def is_coop_cutlass_available(
    return_reason: bool = False,
) -> Union[bool, Tuple[bool, str]]:
    """Return whether cuda.coop.cutlass CuTeDSL kernels can be used in the current process."""
    if _COOP_CUTLASS_ENABLED_OVERRIDE is False:
        reason = "Disabled via set_coop_cutlass_enabled(False)."
        return (False, reason) if return_reason else False

    if _COOP_CUTLASS_ENABLED_OVERRIDE is None:
        if os.environ.get("NVTE_ENABLE_CUTEDSL_BACKEND", "1") == "0":
            reason = "Disabled via NVTE_ENABLE_CUTEDSL_BACKEND=0."
            return (False, reason) if return_reason else False
        if os.environ.get("NVTE_ENABLE_COOP_CUTLASS", "1") == "0":
            reason = "Disabled via NVTE_ENABLE_COOP_CUTLASS=0."
            return (False, reason) if return_reason else False

    ok, reason = _check_coop_toolchain()
    if not ok:
        return (False, reason) if return_reason else False

    return (True, "") if return_reason else True


def report_coop_fallback(reason: str) -> None:
    """Log or raise a diagnostic if an active cuda.coop.cutlass kernel dispatch falls back."""
    if os.environ.get("NVTE_REPORT_COOP_FALLBACK", "") == "ERROR":
        raise RuntimeError(f"Unexpected cuda.coop.cutlass CuTeDSL fallback: {reason}")
    policy = os.environ.get("NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN", "")
    if policy == "WARN":
        logger.warning("Falling back from cuda.coop.cutlass CuTeDSL kernel: %s", reason)
    else:
        logger.debug("Falling back from cuda.coop.cutlass CuTeDSL kernel: %s", reason)


def get_device_compute_capability() -> Optional[Tuple[int, int]]:
    """Query the active CUDA device (major, minor) compute capability without framework imports."""
    try:
        from cutlass.base_dsl.runtime import (
            cuda as cuda_runtime,
        )  # pylint: disable=import-outside-toplevel

        major, minor = cuda_runtime.get_compute_capability_major_minor()
        if major is not None and minor is not None:
            return (int(major), int(minor))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return None


def has_tcgen05_tmem(cc: Optional[Tuple[int, int]] = None) -> bool:
    """Return whether the target device supports tcgen05 MMA + TMEM.

    Supported on datacenter Blackwell (SM 10.0 B200/GB200, SM 10.3 B300/GB300),
    Vera Rubin (SM 10.7 GR100 / VR NVL72, via ``sm_107a`` on NVRTC >= 13.4 or
    family-portable ``sm_103f`` on NVRTC 13.1-13.3), and SM 11.0 (Thor).
    Consumer/workstation Blackwell (SM 12.0 / SM 12.1) uses ``warp.MmaF16BF16Op``
    Tensor Cores instead.
    """
    if cc is None:
        cc = get_device_compute_capability()
    if cc is None:
        return False
    major, minor = cc
    if major == 10 and minor in (0, 3, 7):
        return True
    return major == 11 and minor == 0


def get_cute_compile_options(arch_override: Optional[str] = None) -> str:
    """Return ``cute.compile`` options with family-target compatibility for newer SMs.

    When running on Vera Rubin (SM 10.7) with an older CUDA 13.1-13.3 NVRTC wheel
    (such as ``torch+cu132``) that predates ``compute_107a``, automatically targets
    the forward-compatible ``sm_103f`` family architecture so ``tcgen05`` + ``TMEM``
    and cooperative kernels compile and execute natively.
    """
    if arch_override:
        return f"--enable-tvm-ffi --gpu-arch {arch_override}"
    cc = get_device_compute_capability()
    if cc is not None and cc[0] == 10 and cc[1] >= 7:
        nvrtc_ver = _query_nvrtc_version()
        if nvrtc_ver is not None and nvrtc_ver < (13, 4):
            return "--enable-tvm-ffi --gpu-arch sm_103f"
    return "--enable-tvm-ffi"
