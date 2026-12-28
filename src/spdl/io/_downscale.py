# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Downscaling images by integer factors."""

from typing import Any, overload, TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _fuse, lib as _lib

if TYPE_CHECKING:
    from .lib._spdl_core import CPUBuffer

__all__ = ["downscale_area"]

# Looked up once, for the common case of `downscale_area`.
_NDARRAY = np.ndarray
_active_graph = _fuse._ACTIVE.get


def _factors(factor: int | tuple[int, int]) -> tuple[int, int]:
    match factor:
        case int():
            return factor, factor
        case (int() as height, int() as width):
            return height, width
        case _:
            raise TypeError(
                f"`factor` must be an int or a tuple of two ints. Found: {factor!r}"
            )


def _as_uint8_array(data: object) -> NDArray[np.uint8]:
    arr = np.asarray(data)
    if arr.dtype != np.uint8:
        raise ValueError(f"The data type must be uint8. Found: {arr.dtype}")
    return arr


@overload
def downscale_area(
    data: list[Any],
    factor: int | tuple[int, int],
    *,
    num_threads: int = 1,
) -> list[NDArray[np.uint8]]: ...


@overload
def downscale_area(
    data: "ArrayLike | CPUBuffer",
    factor: int | tuple[int, int],
    *,
    num_threads: int = 1,
) -> NDArray[np.uint8]: ...


def downscale_area(
    data: "ArrayLike | CPUBuffer | list[Any]",
    factor: int | tuple[int, int],
    *,
    num_threads: int = 1,
) -> NDArray[np.uint8] | list[NDArray[np.uint8]]:
    """Downscale images by integer factors with an area (box) filter.

    Each output pixel is the mean of a block of ``factor`` x ``factor``
    input pixels, computed for each channel. Use it to make small copies of
    images, for example to downscale 320x144 frames to 160x72.

    The mean is rounded to the nearest integer. For 2 x 2 blocks, a mean that
    is exactly between two integers is rounded up. For the other factors, the
    sum of the block is multiplied by ``1 / (factor_height * factor_width)``
    in single precision, and the product is rounded to the nearest integer,
    ties to even. This is the same as the area interpolation of common image
    libraries for integer factors.

    The work runs without the GIL, so threads can downscale images in
    parallel.

    In a function fused with :py:func:`fuse`, the downscale of a buffer of
    the function (for example, the output of :py:func:`load_image`) is
    recorded, and it runs in the same native call as the decoding. The
    result is a NumPy array, as without fusion.

    Example:

        .. code-block:: python

           frame = ...  # uint8, [144, 320, 3]
           small = spdl.io.downscale_area(frame, 2)  # [72, 160, 3]

           frames = ...  # uint8, [N, 144, 320, 3]
           small = spdl.io.downscale_area(frames, 2, num_threads=4)

           # Decode and downscale in one native call.
           @spdl.io.fuse
           def load_small(src: bytes):
               return spdl.io.downscale_area(spdl.io.load_image(src), 2)

    Args:
        data: The images, as uint8 arrays (or other objects that NumPy can
            convert, such as CPU tensors of PyTorch). One of:

            - An image: ``[H, W]`` (gray) or ``[H, W, C]`` with ``C`` 1
              (gray), 3 (for example RGB) or 4 (for example RGBA).
            - A batch of images of the same size: ``[N, H, W, C]``.
            - A list of images, which can have different sizes. (A Python
              list is always taken as a list of images.)
            - In a fused function, a buffer of the function, or a list of
              them.

            The height and the width must be multiples of the factors. (A
            size that is not a multiple would need partial blocks, which this
            function does not make. To drop the last rows and columns,
            slice the image first.) Non-contiguous arrays are accepted; when
            the pixels of a row are not contiguous, they are copied first,
            without the GIL.
        factor: The factor for both the height and the width, or a tuple
            ``(factor_height, factor_width)``. From 1 to 255.
        num_threads: The number of threads that process the images of a
            batch or a list, including the calling thread.

    Returns:
        The downscaled images, with the same number of dimensions as the
        input: an array, or a list of arrays for a list.

    Raises:
        ValueError: If the data type is not uint8, the shape or the factors
            are not valid, or the size is not a multiple of the factors.
        TypeError: If ``factor`` is not an int or a tuple of two ints.

    .. versionadded:: 0.10.0
    """
    if type(data) is _NDARRAY and type(factor) is int and _active_graph() is None:
        # The common case, without the checks below. (With many threads, the
        # time of each call with the GIL held limits the speed.)
        fast = _lib._spdl_core._downscale_area_buffer  # type: ignore[attr-defined]
        try:
            return fast(data, factor, factor, num_threads)
        except TypeError:
            pass
    core = _lib._spdl_core
    if type(factor) is int:
        height = width = factor
    else:
        height, width = _factors(factor)
    if isinstance(data, list):
        items = [_fuse._unwrap_materialized(d) for d in data]
        if any(isinstance(d, _fuse._Symbol) for d in items):
            return [_record(d, height, width, num_threads) for d in items]
        data = items
    else:
        data = _fuse._unwrap_materialized(data)
        if isinstance(data, _fuse._Symbol):
            return _record(data, height, width, num_threads)
    if _fuse._active_graph() is not None:
        # In a fused function, an image that is not recorded stops the caching
        # of the program, as other operations on actual values do.
        _fuse._actual(data, unrecorded=True)
    is_list = isinstance(data, list)
    fn = core._downscale_area_list if is_list else core._downscale_area  # type: ignore[attr-defined]
    try:
        return fn(data, height, width, num_threads)
    except TypeError:
        # Not an array of uint8 that the native code takes directly, for
        # example a nested list, or an array of another data type.
        pass
    if is_list:
        data = [_as_uint8_array(d) for d in data]  # type: ignore[union-attr]
    else:
        data = _as_uint8_array(data)
    return fn(data, height, width, num_threads)


def _record(data: object, height: int, width: int, num_threads: int) -> Any:
    """Record the downscale of a buffer of a fused function."""
    if not _fuse._is_symbol(data):
        raise TypeError(
            "Recorded and actual images cannot be mixed in one list. "
            f"Found: {type(data)}"
        )
    op = _lib._spdl_core._fused_downscale_area(height, width, num_threads)  # type: ignore[attr-defined]
    return _fuse._record_external(data, op, "buffer")
