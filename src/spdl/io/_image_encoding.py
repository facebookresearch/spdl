# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Encode images to bytes in memory, and save them to files."""

__all__ = ["encode_webp_image", "save_webp_image", "encode_png_image", "save_png_image"]

import os
from collections.abc import Sequence
from types import ModuleType
from typing import cast, Literal, overload, Protocol, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._convert import ArrayInterface

    Array = NDArray[np.uint8] | ArrayInterface
else:
    Array = object

Path = str | os.PathLike[str]


class Writable(Protocol):
    """An object that encoded data can be written to, such as
    :py:class:`spdl.io.ChainedBuffer`, :py:class:`spdl.io.FileWriter`,
    :py:class:`io.BytesIO` or a file opened in binary mode."""

    def write(self, data: bytes, /) -> object:
        """Write ``data``."""
        ...


def _get_webp_ext() -> ModuleType:
    from .lib import _import_libspdl_webp

    try:
        return _import_libspdl_webp()
    except ImportError as e:
        raise RuntimeError(
            "WebP encoding needs libwebp, but SPDL is not built with it "
            f"(the extension `_spdl_webp` cannot be loaded: {e})."
        ) from e


def _as_uint8(data: object, ndim: int) -> np.ndarray:
    """A C-contiguous array of `uint8` (a view when it is one already)."""
    arr = np.asarray(data)
    if arr.dtype != np.uint8:
        raise ValueError(f"The data type must be uint8. Found: {arr.dtype}")
    if arr.ndim != ndim:
        shape = "(N, height, width, C)" if ndim == 4 else "(height, width, C)"
        raise ValueError(f"The shape must be {shape}. Found: {arr.shape}")
    return np.ascontiguousarray(arr)


def _images(data: object) -> "tuple[bool, np.ndarray | list[np.ndarray]]":
    """Split `data` into (is_batch, images) for the encoders: one image of shape
    (height, width, C); or a batch, as an array (N, height, width, C) or a list
    of arrays (height, width, C)."""
    if isinstance(data, Sequence) and not hasattr(data, "__array_interface__"):
        return True, [_as_uint8(d, 3) for d in data]
    arr = np.asarray(data)
    if arr.ndim == 4:
        return True, _as_uint8(arr, 4)
    return False, _as_uint8(arr, 3)


def _png_images(data: object) -> "tuple[bool, np.ndarray | list[np.ndarray]]":
    """`_images` for PNG, where an image can also be 2-D (gray)."""

    def image(d: object) -> np.ndarray:
        arr = np.asarray(d)
        return _as_uint8(arr[..., None] if arr.ndim == 2 else arr, 3)

    if isinstance(data, Sequence) and not hasattr(data, "__array_interface__"):
        return True, [image(d) for d in data]
    arr = np.asarray(data)
    if arr.ndim == 4:
        return True, _as_uint8(arr, 4)
    return False, image(arr)


def _check_single(is_batch: bool, num_threads: int | None, packed: bool) -> None:
    if is_batch:
        if num_threads is not None and num_threads <= 0:
            raise ValueError(f"`num_threads` must be positive. Found: {num_threads}")
        return
    if num_threads is not None or packed:
        raise ValueError(
            "`num_threads` and `packed` apply to a batch of images only (an "
            "array of shape (N, height, width, C), or a list of arrays)."
        )


def _num_images(images: "np.ndarray | list[np.ndarray]") -> int:
    return len(images) if isinstance(images, list) else images.shape[0]


def _paths(path: "Path | Sequence[Path]") -> "list[str] | None":
    """The paths as strings, or `None` for one path."""
    if isinstance(path, (str, os.PathLike)):
        return None
    return [os.fsdecode(p) for p in path]


@overload
def encode_webp_image(
    data: "Sequence[Array]",
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: None = None,
) -> list[bytes]: ...


@overload
def encode_webp_image(
    data: "Array | Sequence[Array]",
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
    num_threads: int | None = None,
    packed: Literal[True],
    out: None = None,
) -> "tuple[bytes, NDArray[np.int64]]": ...


@overload
def encode_webp_image(
    data: "Array",
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: None = None,
) -> bytes | list[bytes]: ...


@overload
def encode_webp_image(
    data: "Sequence[Array]",
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: Writable,
) -> "NDArray[np.int64]": ...


@overload
def encode_webp_image(
    data: "Array",
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: Writable,
) -> "int | NDArray[np.int64]": ...


def encode_webp_image(
    data: "Array | Sequence[Array]",
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
    num_threads: int | None = None,
    packed: bool = False,
    out: "Writable | None" = None,
) -> "bytes | list[bytes] | tuple[bytes, NDArray[np.int64]] | int | NDArray[np.int64]":
    """Encode an image, or a batch of images, to WebP in memory or to ``out``.

    The function releases the GIL while it encodes, and keeps no state, so
    many threads can call it at the same time. A batch is encoded on native
    threads, with one release of the GIL. The threads are created for the
    call.

    Args:
        data: One image, or a batch of images, of 8-bit unsigned integers in
            CPU memory.

            - One image: an array of shape ``(height, width, 3)`` (RGB) or
              ``(height, width, 4)`` (RGBA).
            - A batch: an array of shape ``(N, height, width, C)``, or a
              sequence of arrays of shape ``(height, width, C)``, which can
              have different sizes.

            NumPy arrays, PyTorch tensors and other objects that NumPy can
            view as an array are accepted. An array that is not C-contiguous
            is copied.
        lossless: Encode without loss. If ``False``, the lossy format is
            used.
        quality: The quality of lossy encoding, from 0 to 100. The default is
            90. For lossless encoding, it must be ``None``.
        effort: How much CPU time the encoder spends to make the output
            smaller. For lossless encoding, from 0 to 9 (the default is 0,
            the fastest). For lossy encoding, from 0 to 6 (the default is 4).

            For smaller lossless output, use 2: on rendered frames, the
            output is within about 4% of the output of 6, at about twice the
            speed of 6. The output of 0 is about 20% larger than that of 6,
            and it is encoded about 4 times as fast.
        num_threads: A batch only. The number of threads. The default is the
            number of CPUs. It is capped by the number of images.
        packed: A batch only. If ``True``, the encoded images are returned in
            one ``bytes`` object, one after another, with an array of
            offsets: image ``i`` is ``data[offsets[i]:offsets[i + 1]]``.
        out: Where the encoded data goes. If given, the data is written to it
            in pieces as the encoder makes them, and is not collected into one
            ``bytes`` object. A batch is written one image after another, in
            the order of ``data``.

            - An SPDL writer (:py:class:`spdl.io.ChainedBuffer`,
              :py:class:`spdl.io.FileWriter`) is written in native code,
              without the GIL. :py:class:`spdl.io.ChainedBuffer` is the
              recommended destination for many images in memory.
            - Another object with a ``write`` method (such as
              :py:class:`io.BytesIO` or a file opened in binary mode) is
              called on the calling thread with the GIL, with each piece as a
              ``bytes`` object (a copy, which ``write`` can keep). The encoder
              runs without the GIL between the calls.

            An exception of ``write`` stops the encoding and is raised.

    Returns:
        For one image, the encoded image; with ``out``, the number of bytes
        written. For a batch, a list of the encoded images in the order of
        ``data``; with ``packed=True``, a tuple of the encoded images in one
        ``bytes`` object and the offsets (a NumPy array of ``int64`` with
        ``N + 1`` values); with ``out``, the offsets of the images in the
        data written to ``out`` (from the first byte written).

    Raises:
        ValueError: If an argument is not valid, for example ``quality`` for
            lossless encoding, ``num_threads`` or ``packed`` for one image,
            or ``packed`` with ``out``.
        RuntimeError: If SPDL is built without libwebp.

    Example:

        .. code-block:: python

           frames = np.zeros((64, 144, 320, 3), dtype=np.uint8)

           # One image. `load_image` decodes it back to the same values.
           data = spdl.io.encode_webp_image(frames[0])

           # A batch, packed in one `bytes` object.
           data, offsets = spdl.io.encode_webp_image(frames, packed=True)
           image_3 = data[offsets[3] : offsets[4]]

           # A batch, written to a buffer that the caller owns.
           buf = spdl.io.ChainedBuffer()
           offsets = spdl.io.encode_webp_image(frames, out=buf)

    .. versionadded:: 0.10.0
    """
    is_batch, images = _images(data)
    _check_single(is_batch, num_threads, packed)
    ext = _get_webp_ext()
    options = {"lossless": lossless, "quality": quality, "effort": effort}
    if not is_batch:
        return ext.encode_webp(images, **options, out=out)
    return ext.encode_webp_batch(
        images, **options, num_threads=num_threads or 0, packed=packed, out=out
    )


def save_webp_image(
    path: "Path | Sequence[Path]",
    data: "Array | Sequence[Array]",
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
    num_threads: int | None = None,
) -> None:
    """Encode an image, or a batch of images, to WebP and write the files.

    For a batch, native threads encode the images and write the files, with
    one release of the GIL. The threads are created for the call.

    Each file is written through a :py:class:`spdl.io.FileWriter` with its
    default, direct writes, which do not fill the page cache. For buffered
    writes, give ``out=spdl.io.FileWriter(path, direct=False)`` to
    :py:func:`encode_webp_image`.

    Args:
        path: The output file, or for a batch, a sequence of output files,
            one for each image. Existing files are overwritten.
        data: One image, or a batch of images. See
            :py:func:`encode_webp_image`.
        lossless: See :py:func:`encode_webp_image`.
        quality: See :py:func:`encode_webp_image`.
        effort: See :py:func:`encode_webp_image`.
        num_threads: A batch only. The number of threads. The default is the
            number of CPUs. It is capped by the number of images.

    Raises:
        ValueError: If an argument is not valid, if one path is given for a
            batch (or several for one image), or if the numbers of paths and
            images differ.
        RuntimeError: If an image cannot be encoded or written (the message
            names the path, and the partial file is removed), or if SPDL is
            built without libwebp. In a batch, the first error stops the work;
            the files that were written before it stay.

    Example:

        .. code-block:: python

           frames = np.zeros((64, 144, 320, 3), dtype=np.uint8)
           spdl.io.save_webp_image("frame.webp", frames[0])

           paths = [f"frames/{i:05d}.webp" for i in range(len(frames))]
           spdl.io.save_webp_image(paths, frames)

    .. versionadded:: 0.10.0
    """
    paths, images, num_threads = _save_args(path, _images(data), num_threads)
    _get_webp_ext().save_webp_batch(
        paths,
        images,
        lossless=lossless,
        quality=quality,
        effort=effort,
        num_threads=num_threads,
    )


def _save_args(
    path: "Path | Sequence[Path]",
    split: "tuple[bool, np.ndarray | list[np.ndarray]]",
    num_threads: int | None,
) -> "tuple[list[str], np.ndarray | list[np.ndarray], int]":
    """Check the arguments of `save_*_image`, and return them as a batch for
    the native function: (paths, images, num_threads)."""
    paths = _paths(path)
    is_batch, images = split
    _check_single(is_batch, num_threads, False)
    if is_batch != (paths is not None):
        raise ValueError(
            "Give one path for one image, and a sequence of paths for a batch "
            "of images."
        )
    if paths is None:
        return [os.fsdecode(cast(Path, path))], cast(np.ndarray, images)[None], 1
    if len(paths) != _num_images(images):
        raise ValueError(
            f"The numbers of paths ({len(paths)}) and images "
            f"({_num_images(images)}) differ."
        )
    return paths, images, num_threads or 0


@overload
def encode_png_image(
    data: "Sequence[Array]",
    *,
    compression_level: int = 3,
    filter: str = "none",
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: None = None,
) -> list[bytes]: ...


@overload
def encode_png_image(
    data: "Array | Sequence[Array]",
    *,
    compression_level: int = 3,
    filter: str = "none",
    num_threads: int | None = None,
    packed: Literal[True],
    out: None = None,
) -> "tuple[bytes, NDArray[np.int64]]": ...


@overload
def encode_png_image(
    data: "Array",
    *,
    compression_level: int = 3,
    filter: str = "none",
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: None = None,
) -> bytes | list[bytes]: ...


@overload
def encode_png_image(
    data: "Sequence[Array]",
    *,
    compression_level: int = 3,
    filter: str = "none",
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: Writable,
) -> "NDArray[np.int64]": ...


@overload
def encode_png_image(
    data: "Array",
    *,
    compression_level: int = 3,
    filter: str = "none",
    num_threads: int | None = None,
    packed: Literal[False] = False,
    out: Writable,
) -> "int | NDArray[np.int64]": ...


def encode_png_image(
    data: "Array | Sequence[Array]",
    *,
    compression_level: int = 3,
    filter: str = "none",
    num_threads: int | None = None,
    packed: bool = False,
    out: "Writable | None" = None,
) -> "bytes | list[bytes] | tuple[bytes, NDArray[np.int64]] | int | NDArray[np.int64]":
    """Encode an image, or a batch of images, to PNG in memory or to ``out``.

    The function releases the GIL while it encodes, and keeps no state, so
    many threads can call it at the same time. A batch is encoded on native
    threads, with one release of the GIL. The threads are created for the
    call. The defaults are chosen for speed.

    Args:
        data: One image, or a batch of images, of 8-bit unsigned integers in
            CPU memory.

            - One image: an array of shape ``(height, width)`` or
              ``(height, width, 1)`` (gray), ``(height, width, 2)`` (gray
              and alpha), ``(height, width, 3)`` (RGB) or
              ``(height, width, 4)`` (RGBA).
            - A batch: an array of shape ``(N, height, width, C)``, or a
              sequence of arrays of the shapes of one image, which can have
              different sizes.

            NumPy arrays, PyTorch tensors and other objects that NumPy can
            view as an array are accepted. An array that is not C-contiguous
            is copied.
        compression_level: The deflate compression level, from 0 (no
            compression) to 12 (the smallest output, and the slowest). On
            rendered frames, 1 encodes about 1.7 times as fast as the default
            3, with about 17% larger output; 6 makes the output about 7%
            smaller, at half the speed.
        filter: The filter that the encoder applies to each row before
            compression. One of ``"none"``, ``"sub"``, ``"up"``,
            ``"average"``, ``"paeth"`` and ``"adaptive"``, which picks a
            filter for each row. ``"none"`` is the fastest to encode and to
            decode, and on rendered frames with flat areas, it also gives the
            smallest output. The other filters can make the output of images
            with gradients (for example, photos) smaller.
        num_threads: A batch only. The number of threads. The default is the
            number of CPUs. It is capped by the number of images.
        packed: A batch only. If ``True``, the encoded images are returned in
            one ``bytes`` object, one after another, with an array of
            offsets: image ``i`` is ``data[offsets[i]:offsets[i + 1]]``.
        out: Where the encoded data goes: an SPDL writer such as
            :py:class:`spdl.io.ChainedBuffer` (written without the GIL), or
            another object with a ``write`` method, as in
            :py:func:`encode_webp_image`. The compressor works in one call, so
            each image is compressed into a scratch buffer of the thread,
            which is then written as data chunks of 64 KiB.

    Returns:
        For one image, the encoded image; with ``out``, the number of bytes
        written. For a batch, a list of the encoded images in the order of
        ``data``; with ``packed=True``, a tuple of the encoded images in one
        ``bytes`` object and the offsets (a NumPy array of ``int64`` with
        ``N + 1`` values); with ``out``, the offsets of the images in the
        data written to ``out`` (from the first byte written).

    Raises:
        ValueError: If an argument is not valid, for example
            ``compression_level`` out of its range, ``num_threads`` or
            ``packed`` for one image, or ``packed`` with ``out``.

    Example:

        .. code-block:: python

           frames = np.zeros((64, 144, 320, 3), dtype=np.uint8)
           data = spdl.io.encode_png_image(frames[0])
           data, offsets = spdl.io.encode_png_image(frames, packed=True)

    .. versionadded:: 0.10.0
    """
    from .lib import _spdl_core

    is_batch, images = _png_images(data)
    _check_single(is_batch, num_threads, packed)
    if not is_batch:
        return cast(
            "bytes | int",
            _spdl_core.encode_png(
                cast(np.ndarray, images),
                compression_level=compression_level,
                filter=filter,
                out=out,
            ),
        )
    return cast(
        "list[bytes] | tuple[bytes, NDArray[np.int64]] | NDArray[np.int64]",
        _spdl_core.encode_png_batch(
            images,
            compression_level=compression_level,
            filter=filter,
            num_threads=num_threads or 0,
            packed=packed,
            out=out,
        ),
    )


def save_png_image(
    path: "Path | Sequence[Path]",
    data: "Array | Sequence[Array]",
    *,
    compression_level: int = 3,
    filter: str = "none",
    num_threads: int | None = None,
) -> None:
    """Encode an image, or a batch of images, to PNG and write the files.

    For a batch, native threads encode the images and write the files, with
    one release of the GIL. The threads are created for the call.

    Each file is written through a :py:class:`spdl.io.FileWriter` with its
    default, direct writes, which do not fill the page cache. For buffered
    writes, give ``out=spdl.io.FileWriter(path, direct=False)`` to
    :py:func:`encode_png_image`.

    Args:
        path: The output file, or for a batch, a sequence of output files,
            one for each image. Existing files are overwritten.
        data: One image, or a batch of images. See
            :py:func:`encode_png_image`.
        compression_level: See :py:func:`encode_png_image`.
        filter: See :py:func:`encode_png_image`.
        num_threads: A batch only. The number of threads. The default is the
            number of CPUs. It is capped by the number of images.

    Raises:
        ValueError: If an argument is not valid, if one path is given for a
            batch (or several for one image), or if the numbers of paths and
            images differ.
        RuntimeError: If an image cannot be encoded or written (the message
            names the path, and the partial file is removed). In a batch, the
            first error stops the work; the files that were written before it
            stay.

    Example:

        .. code-block:: python

           frames = np.zeros((64, 144, 320, 3), dtype=np.uint8)
           spdl.io.save_png_image("frame.png", frames[0])

           paths = [f"frames/{i:05d}.png" for i in range(len(frames))]
           spdl.io.save_png_image(paths, frames)

    .. versionadded:: 0.10.0
    """
    from .lib import _spdl_core

    paths, images, num_threads = _save_args(path, _png_images(data), num_threads)
    _spdl_core.save_png_batch(
        paths,
        images,
        compression_level=compression_level,
        filter=filter,
        num_threads=num_threads,
    )
