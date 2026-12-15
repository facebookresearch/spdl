# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The frame selection of sample decoding.

A sampling config says which frames of a video to output. It is shared by
:py:func:`sample_decode_video` (CPU), :py:meth:`CudaDecoders.sample_decode`
and :py:meth:`RocmDecoders.sample_decode`, which turn it into the same list of
frame indices with :py:func:`_resolve_sampling` (natively, so the fused
functions select the same frames too).
"""

import math
import operator
from collections.abc import Sequence, Sized
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from .lib import _libspdl

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .lib._spdl_core import VideoPackets

    IndexLike = Sequence[int] | NDArray[np.integer]
    """Frame indices: a sequence of integers, or a NumPy array of them."""

__all__ = [
    "IndexSampling",
    "TimestampSampling",
    "_resolve_sampling",
]


@dataclass(frozen=True)
class IndexSampling:
    """Select frames by index.

    Index ``k`` is the ``k``-th frame of the packets' time window in display
    order (all frames if the packets have no window), from 0. The indices must
    be non-negative and non-decreasing; a repeated index outputs a copy of its
    frame (it is decoded once). An index beyond the frames raises
    ``IndexError``.

    A plain list of indices can be given instead:
    ``sampling_config=[0, 30, 60]`` is ``IndexSampling([0, 30, 60])``.

    Args:
        indices: The frame indices.

    Example:
        .. code-block:: python

           frames = spdl.io.sample_decode_video(
               packets, sampling_config=spdl.io.IndexSampling([0, 30, 60]))

    .. versionadded:: 0.10.0
    """

    indices: Sequence[int] = field(default=())

    def __init__(self, indices: "IndexLike") -> None:
        # `operator.index` accepts integer types such as NumPy's.
        object.__setattr__(self, "indices", tuple(operator.index(i) for i in indices))
        if not self.indices:
            raise ValueError("`indices` must not be empty.")


@dataclass(frozen=True)
class TimestampSampling:
    """Select frames by time.

    For each time (in seconds), the frame displayed at that time: the last
    frame whose presentation time is at or before it. A time before the first
    frame, or at or after the end of the last frame, raises ``IndexError``.
    The times must be finite and non-decreasing; two times on the same frame
    output it twice.

    Args:
        timestamps: The times in seconds.

    Example:
        .. code-block:: python

           frames = spdl.io.sample_decode_video(
               packets, sampling_config=spdl.io.TimestampSampling([0.0, 1.5, 3.0]))

    .. versionadded:: 0.10.0
    """

    timestamps: Sequence[float] = field(default=())

    def __init__(self, timestamps: Sequence[float]) -> None:
        object.__setattr__(self, "timestamps", tuple(timestamps))
        if not self.timestamps:
            raise ValueError("`timestamps` must not be empty.")
        if not all(math.isfinite(t) for t in self.timestamps):
            raise ValueError(f"`timestamps` must be finite. Found {self.timestamps}.")


SamplingConfig = IndexSampling | TimestampSampling
"""A sampling config, or a plain sequence of frame indices."""

_CONFIGS = (IndexSampling, TimestampSampling)


def _as_config(
    sampling_config: "SamplingConfig | IndexLike",
) -> SamplingConfig:
    if isinstance(sampling_config, _CONFIGS):
        return sampling_config
    # Indices in any sized iterable (a list, a NumPy array, a range).
    if isinstance(sampling_config, (str, bytes)) or not isinstance(
        sampling_config, (Sequence, Sized)
    ):
        raise TypeError(
            "`sampling_config` must be IndexSampling, TimestampSampling or a "
            f"sequence of frame indices. Found {type(sampling_config)}."
        )
    return IndexSampling(sampling_config)


def _check_non_decreasing(values: Sequence[float], name: str) -> None:
    for prev, cur in zip(values, values[1:]):
        if cur < prev:
            raise ValueError(
                f"`{name}` must be non-decreasing. Found {cur} after {prev}."
            )


def _native_args(config: SamplingConfig) -> dict[str, Any]:
    """The arguments of the native selection (`_resolve_sampling` of the
    extension, and the fused sample decoding)."""
    if isinstance(config, IndexSampling):
        _check_non_decreasing(config.indices, "indices")
        return {"kind": "indices", "indices": list(config.indices)}
    _check_non_decreasing(config.timestamps, "timestamps")
    return {"kind": "timestamps", "timestamps": list(config.timestamps)}


def _num_selected(config: SamplingConfig) -> int | None:
    """The number of frames that ``config`` selects, if it is known without
    the packets."""
    if isinstance(config, IndexSampling):
        return len(config.indices)
    return len(config.timestamps)


def _resolve_sampling(
    packets: "VideoPackets",
    sampling_config: "SamplingConfig | IndexLike",
) -> list[int]:
    """The indices of the frames to output (frames of the packets' time window,
    in display order), in output order, for any sampling config. Shared by the
    CPU and GPU sample decoding functions, so that they select the same
    frames. Nothing is decoded.

    Indices and timestamps given by the user must be non-decreasing."""
    args = _native_args(_as_config(sampling_config))
    return list(_libspdl._resolve_sampling(packets, **args))
