# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Implements the core I/O functionalities.

Please refer to :doc:`../io/index` for in-depth explanation of this module.
"""

# NOTE
# 1. When exposing new Python functions/classes, simply add them in the `__all__`
#    attributes of submodules then update `__init__.pyi`.
# 2. If exposing new C++ class at the top-level, update the list of APIs
#    in `__getattr__` function.

from . import (
    _array,
    _composite,
    _config,
    _convert,
    _core,
    _cuda_jpeg_decoders,
    _cuda_video_decoders,
    _fuse,
    _image_encoding,
    _nvdec_decoder,
    _preprocessing,
    _rocm,
    _sampling,
    _tar,
    _transfer,
    _wav,
)

_mods = [
    # High-level APIs first
    _composite,
    _image_encoding,
    _sampling,
    _wav,
    _tar,
    _array,
    # Low-level APIs
    _core,
    _cuda_video_decoders,
    _cuda_jpeg_decoders,
    _nvdec_decoder,
    _convert,
    _fuse,
    _preprocessing,
    _transfer,
    _config,
    _rocm,
]


_LIBSPDL_ITEMS = [
    "CPUStorage",
    "CPUBuffer",
    "AudioCodec",
    "VideoCodec",
    "ImageCodec",
    "AudioPackets",
    "VideoPackets",
    "ImagePackets",
    "AudioFrames",
    "VideoFrames",
    "ImageFrames",
    "AudioEncoder",
    "VideoEncoder",
    "AudioDecoder",
    "VideoDecoder",
    "FilterGraph",
    "DemuxConfig",
    "DecodeConfig",
    "DecodersStats",
    "FramesMetadata",
    "VideoEncodeConfig",
    "AudioEncodeConfig",
]

_LIBSPDL_CORE_ITEMS = [
    "ChainedBuffer",
    "FileWriter",
    "Writer",
]

_LIBSPDL_WAV_ITEMS = [
    "WAVHeader",
]

_LIBSPDL_CUDA_ITEMS = [
    "CUDABuffer",
    "CUDAConfig",
    "NvDecUnsupportedStreamError",
]

_LIBSPDL_ROCM_ITEMS = [
    "ROCmBuffer",
    "ROCmConfig",
    "RocDecUnsupportedStreamError",
]

_LIBSPDL_WEBP_ITEMS = [
    "WebPEncodeConfig",
]


__all__: list[str] = (
    [item for m in _mods for item in m.__all__ if not item.startswith("_")]
    + _LIBSPDL_ITEMS
    + _LIBSPDL_CORE_ITEMS
    + _LIBSPDL_WAV_ITEMS
    + _LIBSPDL_CUDA_ITEMS
    + _LIBSPDL_ROCM_ITEMS
    + _LIBSPDL_WEBP_ITEMS
)


def __dir__() -> list[str]:
    return __all__.copy()


def __getattr__(name: str) -> object:
    """Resolve deprecated aliases and lazily import module contents."""
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("spdl.io")
        except PackageNotFoundError:
            return "unknown"

    if name == "transfer_tensor":
        import warnings

        warnings.warn(
            "transfer_tensor is deprecated; use transfer_tensor_h2d instead.",
            FutureWarning,
            stacklevel=2,
        )
        return _transfer.transfer_tensor_h2d

    # Lazy loading of C++ extension classes from _libspdl
    if name in _LIBSPDL_ITEMS:
        from . import lib

        disabled = lib._LG.disabled
        lib._LG.disabled = True
        try:
            attr = getattr(lib._libspdl, name)
            return attr
        except RuntimeError:

            class _placeholder:
                def __init__(self, *_args: object, **_kwargs: object) -> None:
                    raise RuntimeError(
                        f"Failed to load `_libspdl.{name}`. Is FFmpeg available?"
                    )

            return _placeholder

        finally:
            lib._LG.disabled = disabled

    # C++ classes of _spdl_core, which does not need FFmpeg
    if name in _LIBSPDL_CORE_ITEMS:
        from .lib import _spdl_core

        return getattr(_spdl_core, name)

    # Lazy loading of C++ extension classes from _libspdl_wav
    if name in _LIBSPDL_WAV_ITEMS:
        from .lib import _wav

        return getattr(_wav, name)

    # Lazy loading of C++ extension classes from _libspdl_cuda
    if name in _LIBSPDL_CUDA_ITEMS:
        from . import lib

        disabled = lib._LG.disabled
        lib._LG.disabled = True
        try:
            from .lib import _libspdl_cuda

            attr = getattr(_libspdl_cuda, name)
            return attr
        except RuntimeError:

            class _placeholder:
                def __init__(self, *_args: object, **_kwargs: object) -> None:
                    raise RuntimeError(
                        f"Failed to load `_libspdl_cuda.{name}`. "
                        "Is CUDA runtime available?"
                    )

            return _placeholder

        finally:
            lib._LG.disabled = disabled

    # Lazy loading of C++ extension classes from _libspdl_rocm
    if name in _LIBSPDL_ROCM_ITEMS:
        from . import lib

        disabled = lib._LG.disabled
        lib._LG.disabled = True
        try:
            from .lib import _libspdl_rocm

            return getattr(_libspdl_rocm, name)
        except RuntimeError:
            if name == "RocDecUnsupportedStreamError":
                # Usable in `except` clauses; nothing raises it.
                class _placeholder_error(Exception):
                    pass

                return _placeholder_error

            class _placeholder:
                def __init__(self, *_args: object, **_kwargs: object) -> None:
                    raise RuntimeError(
                        f"Failed to load `_libspdl_rocm.{name}`. "
                        "Is SPDL built with ROCm, and is the HIP runtime available?"
                    )

            return _placeholder

        finally:
            lib._LG.disabled = disabled

    # Lazy loading of C++ extension classes from _spdl_webp
    if name in _LIBSPDL_WEBP_ITEMS:
        try:
            from ._image_encoding import _get_webp_ext

            return getattr(_get_webp_ext(), name)
        except RuntimeError as e:
            error = str(e)

            class _placeholder_webp:
                def __init__(self, *_args: object, **_kwargs: object) -> None:
                    raise RuntimeError(error)

            return _placeholder_webp

    for mod in _mods:
        if name in mod.__all__:
            attr = getattr(mod, name)
            # Later accesses find it in the namespace of the module.
            globals()[name] = attr
            return attr

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
