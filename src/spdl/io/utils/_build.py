# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


# Each function imports `_spdl_core` when called, so that importing this
# module loads no extension.

__all__ = [
    "built_with_cuda",
    "built_with_nvcodec",
    "built_with_nvjpeg",
    "built_with_rocm",
]


def built_with_cuda() -> bool:
    """Check if SPDL is compiled with CUDA support.

    It loads neither the CUDA extension nor the CUDA runtime.

    Returns:
        True if SPDL is compiled with CUDA support.
    """
    from spdl.io.lib import _spdl_core

    return _spdl_core.built_with_cuda()


def built_with_nvcodec() -> bool:
    """Check if SPDL is compiled with NVCODEC support.

    It loads neither the CUDA extension nor the CUDA runtime.

    Returns:
        True if SPDL is compiled with NVCODEC support.
    """
    from spdl.io.lib import _spdl_core

    return _spdl_core.built_with_nvcodec()


def built_with_nvjpeg() -> bool:
    """Check if SPDL is compiled with NVJPEG support.

    It loads neither the CUDA extension nor the CUDA runtime.

    Returns:
        True if SPDL is compiled with NVJPEG support.
    """
    from spdl.io.lib import _spdl_core

    return _spdl_core.built_with_nvjpeg()


def built_with_rocm() -> bool:
    """Check if SPDL is compiled with ROCm support.

    It loads neither the ROCm extension nor the HIP runtime.

    Returns:
        True if SPDL is compiled with ROCm support.

    .. versionadded:: 0.10.0
    """
    from spdl.io.lib import _spdl_core

    return _spdl_core.built_with_rocm()
