# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decode still WebP images with libwebp, for :py:func:`spdl.io.load_image`."""

__all__ = ["load_webp", "uses_libwebp"]

import logging
import os
import threading
from types import ModuleType
from typing import TYPE_CHECKING

from . import _core, _fuse
from ._common import _check_no_overlap

if TYPE_CHECKING:
    from .lib._spdl_core import CPUBuffer, CPUStorage


_LG: logging.Logger = logging.getLogger(__name__)

# The extension, once it is loaded, or `False` when it cannot be loaded.
_EXT: list[ModuleType | bool] = []
_LOCK = threading.Lock()


def _get_ext() -> ModuleType | None:
    if not _EXT:
        with _LOCK:
            if not _EXT:
                _EXT.append(_load_ext())
    ext = _EXT[0]
    return ext if isinstance(ext, ModuleType) else None


def _load_ext() -> ModuleType | bool:
    if os.environ.get("SPDL_USE_LIBWEBP") == "0":
        return False
    from .lib import _import_libspdl_webp

    try:
        return _import_libspdl_webp()
    except ImportError:
        _LG.debug("libwebp is not available. FFmpeg decodes WebP.", exc_info=True)
        return False


def _read(src: object) -> memoryview | None:
    """The bytes of a source that can be a WebP image, without copying them
    when they are in memory."""
    match src:
        case bytes() | bytearray():
            return memoryview(src)
        case memoryview():
            return memoryview(src) if src.c_contiguous and src.itemsize == 1 else None
        case str() | os.PathLike():
            path = os.fspath(src)
            if not isinstance(path, str) or not path.lower().endswith(".webp"):
                return None
            try:
                with open(path, "rb") as f:
                    return memoryview(f.read())
            except OSError:
                # FFmpeg opens the path and reports the error.
                return None
        case _ if hasattr(src, "__array_interface__"):
            # A NumPy array of the encoded bytes.
            try:
                view = memoryview(src)  # type: ignore[arg-type]
            except TypeError:
                return None
            return view if view.c_contiguous and view.itemsize == 1 else None
        case _:
            return None


def _is_webp(data: memoryview) -> bool:
    return len(data) >= 16 and data[0:4] == b"RIFF" and data[8:12] == b"WEBP"


def uses_libwebp(src: object) -> bool:
    """Whether ``src`` looks like a WebP image that libwebp can decode: the
    RIFF/WEBP signature (or a ``.webp`` path), and the extension is
    available. `load_webp` makes the full check.

    It runs for each call of the fused `load_image`, so the check of a
    ``bytes`` source that is not WebP is one slice and one comparison.
    """
    if type(src) is bytes:
        if src[8:12] != b"WEBP":
            return False
    elif isinstance(src, str | os.PathLike):
        path = os.fspath(src)
        if not isinstance(path, str) or not path.lower().endswith(".webp"):
            return False
    else:
        data = _read(src)
        if data is None or not _is_webp(data):
            return False
    return _get_ext() is not None


def load_webp(
    src: object, storage: "CPUStorage | memoryview | None"
) -> "CPUBuffer | None":
    """Decode ``src`` to RGB24 with libwebp, when it is a still WebP image.

    Returns ``None`` when libwebp does not decode the source: the extension
    is not available or ``SPDL_USE_LIBWEBP=0``, the source is not a WebP
    image in memory (or a path ending with ``.webp``), or it is animated, or
    libwebp fails. Then FFmpeg decodes it, and reports the errors as before.
    """
    if _fuse._is_symbol(src) or _fuse._is_symbol(storage):
        return None
    data = _read(src)
    if data is None or not _is_webp(data) or (ext := _get_ext()) is None:
        return None
    info = ext.get_webp_info(data)
    if info is None or info[3]:
        return None
    _check_no_overlap([src], storage)
    try:
        return ext.decode_webp_rgb24(data, storage=_core._resolve_storage(storage))
    except RuntimeError:
        _LG.debug("libwebp failed to decode the image.", exc_info=True)
        return None
