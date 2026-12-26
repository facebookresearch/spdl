# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Encode images to bytes in memory, and save them to files."""

__all__ = ["encode_image", "encode_images", "save_images"]

import os
from collections.abc import Sequence
from types import ModuleType
from typing import Literal, overload, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._convert import ArrayInterface
    from .lib._spdl_webp import (  # pyrefly: ignore [missing-import]
        WebPEncodeConfig,
    )

    Array = NDArray[np.uint8] | ArrayInterface
else:
    Array = object


def _get_webp_ext() -> ModuleType:
    from .lib import _import_libspdl_webp

    try:
        return _import_libspdl_webp()
    except ImportError as e:
        raise RuntimeError(
            "WebP encoding needs libwebp, but SPDL is not built with it "
            f"(the extension `_spdl_webp` cannot be loaded: {e})."
        ) from e


def _webp_config(encode_config: "WebPEncodeConfig | None") -> "WebPEncodeConfig":
    ext = _get_webp_ext()
    if encode_config is None:
        return ext.WebPEncodeConfig()
    if not isinstance(encode_config, ext.WebPEncodeConfig):
        raise TypeError(
            "`encode_config` must be a `WebPEncodeConfig` (see "
            f"`spdl.io.webp_encode_config`). Found: {type(encode_config)}"
        )
    return encode_config


def _as_uint8(data: object, ndim: int) -> np.ndarray:
    """A C-contiguous array of `uint8` (a view when it is one already)."""
    arr = np.asarray(data)
    if arr.dtype != np.uint8:
        raise ValueError(f"The data type must be uint8. Found: {arr.dtype}")
    if arr.ndim != ndim:
        shape = "(N, height, width, C)" if ndim == 4 else "(height, width, C)"
        raise ValueError(f"The shape must be {shape}. Found: {arr.shape}")
    return np.ascontiguousarray(arr)


def _check_format(format: str) -> None:
    if format != "webp":
        raise ValueError(
            f'Unsupported format: "{format}". The supported format is "webp".'
        )


def encode_image(
    data: "Array",
    format: str = "webp",
    *,
    encode_config: "WebPEncodeConfig | None" = None,
) -> bytes:
    """Encode an image to bytes in memory.

    The function releases the GIL while it encodes, and keeps no state, so
    many threads can call it at the same time. To encode many images, use
    :py:func:`encode_images`, which uses a thread pool of its own.

    Args:
        data: The image. An array of 8-bit unsigned integers in CPU memory,
            of shape ``(height, width, 3)`` (RGB) or ``(height, width, 4)``
            (RGBA). NumPy arrays, PyTorch tensors and other objects that
            NumPy can view as an array are accepted. An array that is not
            C-contiguous is copied.
        format: The output format. ``"webp"``.
        encode_config: The configuration of the encoder, from
            :py:func:`webp_encode_config`. The default encodes without loss,
            as fast as possible.

    Returns:
        The encoded image.

    Raises:
        RuntimeError: If SPDL is built without libwebp.

    Example:

        .. code-block:: python

           frame = np.zeros((144, 320, 3), dtype=np.uint8)
           data = spdl.io.encode_image(frame, "webp")
           # `load_image` decodes it back to the same values.
           decoded = spdl.io.to_numpy(spdl.io.load_image(data))

    .. versionadded:: 0.10.0
    """
    _check_format(format)
    config = _webp_config(encode_config)
    return _get_webp_ext().encode_webp(_as_uint8(data, 3), config=config)


@overload
def encode_images(
    frames: "Array | Sequence[Array]",
    format: str = "webp",
    *,
    encode_config: "WebPEncodeConfig | None" = None,
    num_threads: int | None = None,
    packed: Literal[False] = False,
) -> list[bytes]: ...


@overload
def encode_images(
    frames: "Array | Sequence[Array]",
    format: str = "webp",
    *,
    encode_config: "WebPEncodeConfig | None" = None,
    num_threads: int | None = None,
    packed: Literal[True],
) -> "tuple[bytes, NDArray[np.int64]]": ...


def encode_images(
    frames: "Array | Sequence[Array]",
    format: str = "webp",
    *,
    encode_config: "WebPEncodeConfig | None" = None,
    num_threads: int | None = None,
    packed: bool = False,
) -> "list[bytes] | tuple[bytes, NDArray[np.int64]]":
    """Encode many images to bytes in memory, on a thread pool.

    The function releases the GIL once, and encodes the images on native
    threads. The threads are created for the call.

    Args:
        frames: The images. One array of shape ``(N, height, width, C)``, or
            a sequence of arrays of shape ``(height, width, C)``, where ``C``
            is 3 (RGB) or 4 (RGBA), of 8-bit unsigned integers in CPU memory.
            In a sequence, the images can have different sizes.
        format: The output format. ``"webp"``.
        encode_config: See :py:func:`encode_image`.
        num_threads: The number of threads. The default is the number of
            CPUs. It is capped by the number of images.
        packed: If ``True``, the encoded images are returned in one ``bytes``
            object, one after another, with an array of offsets: image ``i``
            is ``data[offsets[i]:offsets[i + 1]]``.

    Returns:
        A list of the encoded images, in the order of ``frames``. With
        ``packed=True``, a tuple of the encoded images in one ``bytes`` object
        and the offsets (a NumPy array of ``int64`` with ``N + 1`` values).

    Raises:
        RuntimeError: If SPDL is built without libwebp.

    Example:

        .. code-block:: python

           frames = np.zeros((64, 144, 320, 3), dtype=np.uint8)
           data, offsets = spdl.io.encode_images(frames, "webp", packed=True)
           image_3 = data[offsets[3] : offsets[4]]

    .. versionadded:: 0.10.0
    """
    _check_format(format)
    if num_threads is not None and num_threads <= 0:
        raise ValueError(f"`num_threads` must be positive. Found: {num_threads}")
    config = _webp_config(encode_config)
    if isinstance(frames, Sequence) and not hasattr(frames, "__array_interface__"):
        images = [_as_uint8(f, 3) for f in frames]
    else:
        images = _as_uint8(frames, 4)
    return _get_webp_ext().encode_webp_batch(
        images,
        config=config,
        num_threads=num_threads or 0,
        packed=packed,
    )


def _is_webp_path(path: "str | os.PathLike[str]") -> bool:
    return os.fspath(path).lower().endswith(".webp")


def _save_webp(
    path: "str | os.PathLike[str]",
    data: object,
    channels: int,
    encode_config: "WebPEncodeConfig | None",
) -> None:
    """Encode one image to WebP and write it (`save_image` for `.webp`)."""
    arr = _as_uint8(data, 3)
    if arr.shape[2] != channels:
        raise ValueError(
            f"The shape must be (height, width, {channels}). Found: {arr.shape}"
        )
    encoded = encode_image(arr, "webp", encode_config=encode_config)
    with open(path, "wb") as f:
        f.write(encoded)


def save_images(
    paths: "Sequence[str | os.PathLike[str]]",
    frames: "Array | Sequence[Array]",
    *,
    encode_config: "WebPEncodeConfig | None" = None,
    num_threads: int | None = None,
) -> None:
    """Encode many images and write each to a file, on a thread pool.

    The function releases the GIL once. Native threads encode the images and
    write the files. The threads are created for the call.

    The format is WebP: every path must end with ``.webp``.

    Args:
        paths: The output files, one for each image. Existing files are
            overwritten.
        frames: The images. See :py:func:`encode_images`.
        encode_config: See :py:func:`encode_image`.
        num_threads: The number of threads. The default is the number of
            CPUs. It is capped by the number of images.

    Raises:
        ValueError: If a path does not end with ``.webp``, or the numbers of
            paths and images differ.
        RuntimeError: If an image cannot be encoded or written (the message
            names the path), or if SPDL is built without libwebp. The first
            error stops the work; the files that were written before it stay.

    Example:

        .. code-block:: python

           frames = np.zeros((64, 144, 320, 3), dtype=np.uint8)
           paths = [f"frames/{i:05d}.webp" for i in range(len(frames))]
           spdl.io.save_images(paths, frames)

    .. versionadded:: 0.10.0
    """
    paths = list(paths)
    for path in paths:
        if not _is_webp_path(path):
            raise ValueError(
                "`save_images` saves WebP images: every path must end with "
                f'".webp". Found: "{os.fspath(path)}"'
            )
    if num_threads is not None and num_threads <= 0:
        raise ValueError(f"`num_threads` must be positive. Found: {num_threads}")
    config = _webp_config(encode_config)
    if isinstance(frames, Sequence) and not hasattr(frames, "__array_interface__"):
        images = [_as_uint8(f, 3) for f in frames]
        num_images = len(images)
    else:
        images = _as_uint8(frames, 4)
        num_images = images.shape[0]
    if num_images != len(paths):
        raise ValueError(
            f"The numbers of paths ({len(paths)}) and images ({num_images}) differ."
        )
    _get_webp_ext().save_webp_batch(
        [os.fsdecode(p) for p in paths],
        images,
        config=config,
        num_threads=num_threads or 0,
    )
