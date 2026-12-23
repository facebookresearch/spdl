# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The frame selection of sample decoding.

A sampling config says which frames of a video to output. It is shared by
:py:func:`sample_decode_video` (CPU), :py:meth:`CudaVideoDecoders.sample_decode`
and :py:meth:`RocmVideoDecoders.sample_decode`, which turn it into the same list of
frame indices with :py:func:`_resolve_sampling` (natively, so the fused
functions select the same frames too).

Every config selects on a timeline, built from common options. The frames of
the video are the frames that decoding outputs: a decode-only packet (decoded
only as a reference, e.g. a packet before the start of an MP4 edit list) has
no frame on the timeline.

- ``frame_rate``: ticks at this rate (frames per second) instead of the frames
  of the video (``None``: the frames of the video).
- ``frame_selection``: the frame of each tick (only with ``frame_rate``):
  ``"displayed"`` (default), the frame displayed at the tick's time, or
  ``"nearest"``, the frame that FFmpeg's ``fps`` filter outputs at the tick.
  ``"displayed"`` has the ticks before the end of the last frame, and the
  ``fps`` filter rounds this end to the nearest tick.
- ``start``, ``end``: keep the frames (or ticks) whose time is at or after
  ``start`` and before ``end`` (seconds; ``None``: no limit).
"""

import math
import operator
import re
import warnings
from collections.abc import Sequence, Sized
from dataclasses import dataclass, field, KW_ONLY
from fractions import Fraction
from typing import Any, Literal, TYPE_CHECKING

from .lib import _libspdl

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .lib._spdl_core import VideoPackets

    IndexLike = Sequence[int] | NDArray[np.integer]
    """Frame indices: a sequence of integers, or a NumPy array of them."""

__all__ = [
    "AllFrames",
    "IndexSampling",
    "TimestampSampling",
    "ClipSampling",
    "_resolve_sampling",
]


_MAX_RATE_DENOMINATOR = 1_000_000

FrameSelection = Literal["displayed", "nearest"]


def _to_fraction(frame_rate: float | Fraction | None) -> Fraction | None:
    if frame_rate is None:
        return None
    if isinstance(frame_rate, float):
        if not math.isfinite(frame_rate):
            raise ValueError(f"`frame_rate` must be finite. Found {frame_rate}.")
        # The nearest fraction with a small denominator: 29.97 is 2997/100.
        ret = Fraction(frame_rate).limit_denominator(_MAX_RATE_DENOMINATOR)
    else:
        ret = Fraction(frame_rate)
    if ret <= 0:
        raise ValueError(f"`frame_rate` must be positive. Found {frame_rate}.")
    if ret.numerator >= 2**31 or ret.denominator >= 2**31:
        raise ValueError(
            f"`frame_rate` must be a fraction of 32-bit integers. Found {frame_rate}."
        )
    return ret


def _check_timeline(config: "_Timeline") -> None:
    object.__setattr__(config, "frame_rate", _to_fraction(config.frame_rate))
    if config.frame_selection not in ("displayed", "nearest"):
        raise ValueError(
            '`frame_selection` must be "displayed" or "nearest". '
            f"Found {config.frame_selection!r}."
        )
    for name in ("start", "end"):
        value = getattr(config, name)
        if value is not None and not math.isfinite(value):
            raise ValueError(f"`{name}` must be finite. Found {value}.")
    if config.start is not None and config.end is not None:
        if config.start >= config.end:
            raise ValueError(
                f"`start` must be before `end`. Found {config.start} and {config.end}."
            )


@dataclass(frozen=True)
class _Timeline:
    _: KW_ONLY
    frame_rate: float | Fraction | None = None
    frame_selection: FrameSelection = "displayed"
    start: float | None = None
    end: float | None = None


@dataclass(frozen=True)
class AllFrames(_Timeline):
    """Select every frame of the timeline.

    Without options, all the frames of the packets' time window. With
    ``frame_rate``, the video resampled to that rate (frames dropped or
    repeated); a frame on several ticks is decoded once.
    ``AllFrames(frame_rate=r, frame_selection="nearest")`` selects the frames
    of decoding the whole video with ``filter_desc="fps=r"``. With ``start``
    and ``end``, the video trimmed.

    Args:
        frame_rate: *Optional:* Select on ticks at this rate (frames per
            second) instead of the frames of the video. A float is taken as
            the nearest fraction with a denominator up to 1,000,000 (``29.97``
            is ``2997/100``); give ``Fraction(30000, 1001)`` for NTSC rates.
        frame_selection: *Optional:* The frame of each tick of
            ``frame_rate`` (ignored without it). ``"displayed"`` (default):
            the frame displayed at the tick's time, that is, the last frame
            whose presentation time is at or before it, as
            :py:class:`TimestampSampling` selects. ``"nearest"``: the frame
            that FFmpeg's ``fps`` filter (default rounding) outputs at the
            tick, so that the frames are the same as decoding the whole video
            with ``filter_desc="fps=..."``. For example, for a 10 fps video
            (frames at 0.0, 0.1, 0.2, ... seconds) and ``frame_rate=4``
            (ticks at 0, 0.25 and 0.5 seconds), ``"displayed"`` selects the
            frames at 0.0, 0.2 and 0.5 seconds, and ``"nearest"`` the frames
            at 0.1, 0.3 and 0.6 seconds. With ``"displayed"``, the ticks
            are the ticks before the end of the last frame (its presentation
            time plus its duration). The ``fps`` filter rounds this end to
            the nearest tick, so ``"nearest"`` can have one tick less. For
            example, for 150 frames of 1001/15000 seconds (10.01 seconds) and
            ``frame_rate=15``, ``"displayed"`` has 151 ticks (the tick at
            10.0 seconds shows the last frame), and ``"nearest"`` has 150.
        start: *Optional:* Keep the frames (or ticks) at or after this time
            (seconds).
        end: *Optional:* Keep the frames (or ticks) before this time
            (seconds).

    Example:
        .. code-block:: python

           # The frames between 2 and 5 seconds, at 15 frames per second.
           config = spdl.io.AllFrames(frame_rate=15, start=2.0, end=5.0)

    .. versionadded:: 0.10.0
    """

    def __post_init__(self) -> None:
        _check_timeline(self)


@dataclass(frozen=True)
class IndexSampling(_Timeline):
    """Select frames by index on the timeline.

    Index ``k`` is the ``k``-th frame of the timeline: of the packets' time
    window in display order (all frames if the packets have no window), or
    with ``frame_rate``, the ``k``-th tick, from 0, after trimming to
    ``start`` and ``end``. The indices must be non-negative. They can be in
    any order, and the frames are output in that order; a repeated index
    outputs a copy of its frame. Each frame is decoded once, in display order,
    whatever the order of the indices. An index beyond the timeline raises
    ``IndexError``.

    A plain list of indices can be given instead:
    ``sampling_config=[0, 30, 60]`` is ``IndexSampling([0, 30, 60])``.

    Args:
        indices: The positions on the timeline.
        frame_rate: *Optional:* Select on ticks at this rate (frames per
            second) instead of the frames of the video. A float is taken as
            the nearest fraction with a denominator up to 1,000,000 (``29.97``
            is ``2997/100``); give ``Fraction(30000, 1001)`` for NTSC rates.
        frame_selection: *Optional:* The frame of each tick of
            ``frame_rate`` (ignored without it). ``"displayed"`` (default):
            the frame displayed at the tick's time, that is, the last frame
            whose presentation time is at or before it, as
            :py:class:`TimestampSampling` selects. ``"nearest"``: the frame
            that FFmpeg's ``fps`` filter (default rounding) outputs at the
            tick, so that the frames are the same as decoding the whole video
            with ``filter_desc="fps=..."``. For example, for a 10 fps video
            (frames at 0.0, 0.1, 0.2, ... seconds) and ``frame_rate=4``
            (ticks at 0, 0.25 and 0.5 seconds), ``"displayed"`` selects the
            frames at 0.0, 0.2 and 0.5 seconds, and ``"nearest"`` the frames
            at 0.1, 0.3 and 0.6 seconds. With ``"displayed"``, the ticks
            are the ticks before the end of the last frame (its presentation
            time plus its duration). The ``fps`` filter rounds this end to
            the nearest tick, so ``"nearest"`` can have one tick less. For
            example, for 150 frames of 1001/15000 seconds (10.01 seconds) and
            ``frame_rate=15``, ``"displayed"`` has 151 ticks (the tick at
            10.0 seconds shows the last frame), and ``"nearest"`` has 150.
        start: *Optional:* Keep the frames (or ticks) at or after this time
            (seconds).
        end: *Optional:* Keep the frames (or ticks) before this time
            (seconds).

    Example:
        .. code-block:: python

           frames = spdl.io.sample_decode_video(
               packets, sampling_config=spdl.io.IndexSampling([0, 30, 60]))
           # Every other frame of the video at 10 frames per second.
           config = spdl.io.IndexSampling(range(0, 50, 2), frame_rate=10)

    .. versionadded:: 0.10.0
    """

    indices: Sequence[int] = field(default=())

    def __init__(
        self,
        indices: "IndexLike",
        *,
        frame_rate: float | Fraction | None = None,
        frame_selection: FrameSelection = "displayed",
        start: float | None = None,
        end: float | None = None,
    ) -> None:
        # `operator.index` accepts integer types such as NumPy's.
        object.__setattr__(self, "indices", tuple(operator.index(i) for i in indices))
        object.__setattr__(self, "frame_rate", frame_rate)
        object.__setattr__(self, "frame_selection", frame_selection)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        if not self.indices:
            raise ValueError("`indices` must not be empty.")
        _check_timeline(self)


@dataclass(frozen=True)
class TimestampSampling(_Timeline):
    """Select frames by time on the timeline.

    For each time (in seconds), without ``frame_rate``, the frame displayed at
    that time: the last frame whose presentation time is at or before it. A
    time before the first frame, or at or after the end of the last frame,
    raises ``IndexError``, and so does a time whose frame is outside of
    ``start`` and ``end``. With ``frame_rate``, the nearest tick to each time
    (a time is snapped to the tick grid, not rejected); a time farther than
    half a tick from the ticks, or outside of ``start`` and ``end``, raises
    ``IndexError``. The times must be finite. They can be in any order, and the
    frames are output in that order; two times on the same frame output it
    twice. Each frame is decoded once, in display order.

    Args:
        timestamps: The times in seconds.
        frame_rate: *Optional:* Select on ticks at this rate (frames per
            second) instead of the frames of the video. A float is taken as
            the nearest fraction with a denominator up to 1,000,000 (``29.97``
            is ``2997/100``); give ``Fraction(30000, 1001)`` for NTSC rates.
        frame_selection: *Optional:* The frame of each tick of
            ``frame_rate`` (ignored without it). ``"displayed"`` (default):
            the frame displayed at the tick's time, that is, the last frame
            whose presentation time is at or before it, as
            :py:class:`TimestampSampling` selects. ``"nearest"``: the frame
            that FFmpeg's ``fps`` filter (default rounding) outputs at the
            tick, so that the frames are the same as decoding the whole video
            with ``filter_desc="fps=..."``. For example, for a 10 fps video
            (frames at 0.0, 0.1, 0.2, ... seconds) and ``frame_rate=4``
            (ticks at 0, 0.25 and 0.5 seconds), ``"displayed"`` selects the
            frames at 0.0, 0.2 and 0.5 seconds, and ``"nearest"`` the frames
            at 0.1, 0.3 and 0.6 seconds. With ``"displayed"``, the ticks
            are the ticks before the end of the last frame (its presentation
            time plus its duration). The ``fps`` filter rounds this end to
            the nearest tick, so ``"nearest"`` can have one tick less. For
            example, for 150 frames of 1001/15000 seconds (10.01 seconds) and
            ``frame_rate=15``, ``"displayed"`` has 151 ticks (the tick at
            10.0 seconds shows the last frame), and ``"nearest"`` has 150.
        start: *Optional:* Keep the frames (or ticks) at or after this time
            (seconds).
        end: *Optional:* Keep the frames (or ticks) before this time
            (seconds).

    Example:
        .. code-block:: python

           frames = spdl.io.sample_decode_video(
               packets, sampling_config=spdl.io.TimestampSampling([0.0, 1.5, 3.0]))

    .. versionadded:: 0.10.0
    """

    timestamps: Sequence[float] = field(default=())

    def __init__(
        self,
        timestamps: Sequence[float],
        *,
        frame_rate: float | Fraction | None = None,
        frame_selection: FrameSelection = "displayed",
        start: float | None = None,
        end: float | None = None,
    ) -> None:
        object.__setattr__(self, "timestamps", tuple(timestamps))
        object.__setattr__(self, "frame_rate", frame_rate)
        object.__setattr__(self, "frame_selection", frame_selection)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        if not self.timestamps:
            raise ValueError("`timestamps` must not be empty.")
        if not all(math.isfinite(t) for t in self.timestamps):
            raise ValueError(f"`timestamps` must be finite. Found {self.timestamps}.")
        _check_timeline(self)


@dataclass(frozen=True)
class ClipSampling(_Timeline):
    """Select clips: ``num_clips`` clips of ``frames_per_clip`` frames each.

    The clip starting at position ``s`` of the timeline has the frames
    ``s, s + step, ..., s + (frames_per_clip - 1) * step`` of the timeline.
    A clip spans ``(frames_per_clip - 1) * step + 1`` frames, and starts at a
    position from ``0`` to ``timeline_size - span``. For clips spaced in time,
    set ``frame_rate``: e.g. frames 0.1 seconds apart are ``frame_rate=10``
    with ``step=1``.

    The clip starts are chosen by ``policy``:

    - ``"random"`` (default): independently and uniformly over the valid
      starts, with a random generator seeded with ``seed`` (``None``: not
      reproducible). The same seed gives the same clips for the same video,
      on the CPU and the GPU and on every platform.
    - ``"regular"``: evenly spaced over the valid starts, from the first to
      the last (rounded down; a single clip starts at the first frame).

    The clips are output in ascending order of their starts, and the frames
    of each clip in order: ``num_clips * frames_per_clip`` frames in one flat
    sequence. Clips can overlap; each frame is decoded once. To get one clip
    per row, reshape the output, e.g. for a GPU buffer:
    ``t = spdl.io.to_torch(buffer); t.reshape(num_clips, frames_per_clip,
    *t.shape[1:])``.

    A timeline too short for one clip raises ``ValueError``.

    Args:
        num_clips: The number of clips.
        frames_per_clip: The number of frames of a clip.
        step: The positions on the timeline between the frames of a clip.
        policy: How the clip starts are chosen.
        seed: The seed of the random starts.
        frame_rate: *Optional:* Select on ticks at this rate (frames per
            second) instead of the frames of the video. A float is taken as
            the nearest fraction with a denominator up to 1,000,000 (``29.97``
            is ``2997/100``); give ``Fraction(30000, 1001)`` for NTSC rates.
        frame_selection: *Optional:* The frame of each tick of
            ``frame_rate`` (ignored without it). ``"displayed"`` (default):
            the frame displayed at the tick's time, that is, the last frame
            whose presentation time is at or before it, as
            :py:class:`TimestampSampling` selects. ``"nearest"``: the frame
            that FFmpeg's ``fps`` filter (default rounding) outputs at the
            tick, so that the frames are the same as decoding the whole video
            with ``filter_desc="fps=..."``. For example, for a 10 fps video
            (frames at 0.0, 0.1, 0.2, ... seconds) and ``frame_rate=4``
            (ticks at 0, 0.25 and 0.5 seconds), ``"displayed"`` selects the
            frames at 0.0, 0.2 and 0.5 seconds, and ``"nearest"`` the frames
            at 0.1, 0.3 and 0.6 seconds. With ``"displayed"``, the ticks
            are the ticks before the end of the last frame (its presentation
            time plus its duration). The ``fps`` filter rounds this end to
            the nearest tick, so ``"nearest"`` can have one tick less. For
            example, for 150 frames of 1001/15000 seconds (10.01 seconds) and
            ``frame_rate=15``, ``"displayed"`` has 151 ticks (the tick at
            10.0 seconds shows the last frame), and ``"nearest"`` has 150.
        start: *Optional:* Keep the frames (or ticks) at or after this time
            (seconds).
        end: *Optional:* Keep the frames (or ticks) before this time
            (seconds).

    Example:
        .. code-block:: python

           # 4 random clips of 8 frames, every other frame.
           config = spdl.io.ClipSampling(4, 8, step=2, seed=0)
           # 2 evenly spaced clips of 16 frames, 0.1 seconds apart.
           config = spdl.io.ClipSampling(2, 16, policy="regular", frame_rate=10)

    .. versionadded:: 0.10.0
    """

    num_clips: int = 1
    frames_per_clip: int = 1
    step: int = 1
    policy: Literal["random", "regular"] = "random"
    seed: int | None = None

    def __init__(
        self,
        num_clips: int,
        frames_per_clip: int,
        step: int = 1,
        policy: Literal["random", "regular"] = "random",
        seed: int | None = None,
        *,
        frame_rate: float | Fraction | None = None,
        frame_selection: FrameSelection = "displayed",
        start: float | None = None,
        end: float | None = None,
    ) -> None:
        for name, value in (
            ("num_clips", num_clips),
            ("frames_per_clip", frames_per_clip),
            ("step", step),
            ("policy", policy),
            ("seed", seed),
            ("frame_rate", frame_rate),
            ("frame_selection", frame_selection),
            ("start", start),
            ("end", end),
        ):
            object.__setattr__(self, name, value)
        if num_clips < 1:
            raise ValueError(f"`num_clips` must be positive. Found {num_clips}.")
        if frames_per_clip < 1:
            raise ValueError(
                f"`frames_per_clip` must be positive. Found {frames_per_clip}."
            )
        if step < 1:
            raise ValueError(f"`step` must be positive. Found {step}.")
        if policy not in ("random", "regular"):
            raise ValueError(
                f'`policy` must be "random" or "regular". Found {policy!r}.'
            )
        _check_timeline(self)


SamplingConfig = AllFrames | IndexSampling | TimestampSampling | ClipSampling
"""A sampling config, or a plain sequence of frame indices."""

_CONFIGS = (AllFrames, IndexSampling, TimestampSampling, ClipSampling)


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
            "`sampling_config` must be AllFrames, IndexSampling, TimestampSampling, "
            f"ClipSampling or a sequence of frame indices. Found {type(sampling_config)}."
        )
    return IndexSampling(sampling_config)


def _native_args(config: SamplingConfig) -> dict[str, Any]:
    """The arguments of the native selection (`_resolve_sampling` of the
    extension, and the fused sample decoding)."""
    rate = config.frame_rate
    ret: dict[str, object] = {
        "frame_rate": None
        if rate is None
        else (rate.numerator, rate.denominator),  # pyre-ignore[16]
        "frame_selection": config.frame_selection,
        "start": config.start,
        "end": config.end,
    }
    if isinstance(config, AllFrames):
        ret["kind"] = "all"
    elif isinstance(config, IndexSampling):
        ret.update(kind="indices", indices=list(config.indices))
    elif isinstance(config, TimestampSampling):
        ret.update(kind="timestamps", timestamps=list(config.timestamps))
    else:
        ret.update(
            kind="clips",
            clips=(
                config.num_clips,
                config.frames_per_clip,
                config.step,
                config.policy == "regular",
                None if config.seed is None else config.seed & (2**64 - 1),
            ),
        )
    return ret


def _num_selected(config: SamplingConfig) -> int | None:
    """The number of frames that ``config`` selects, if it is known without
    the packets. (``None`` for :py:class:`AllFrames`.)"""
    if isinstance(config, IndexSampling):
        return len(config.indices)
    if isinstance(config, TimestampSampling):
        return len(config.timestamps)
    if isinstance(config, ClipSampling):
        return config.num_clips * config.frames_per_clip
    return None


def _resolve_sampling(
    packets: "VideoPackets",
    sampling_config: "SamplingConfig | IndexLike",
) -> list[int]:
    """The indices of the frames to output (frames of the packets' time window,
    in display order), in output order, for any sampling config. Shared by the
    CPU and GPU sample decoding functions, so that they select the same
    frames. Nothing is decoded.

    The indices can be in any order and repeat (indices and times in the order
    given, overlapping clips); the decoders decode each frame once, in display
    order, and output it in this order."""
    args = _native_args(_as_config(sampling_config))
    return list(_libspdl._resolve_sampling(packets, **args))


################################################################################
# Filters
################################################################################
# The filters that process each frame on their own, so that applying them to
# the selected frames is the same as applying them to all the frames and
# selecting (`fade` and `drawtext` only when they do not count frames; see
# `_is_frame_filter`). Other filters (temporal, timing, or unknown) emit a warning with
# sample decoding. The filters of `get_video_filter_desc` that process each
# frame (scale, crop, pad, format) are here, so its default never warns.
_PER_FRAME_FILTERS: frozenset[str] = frozenset(
    {
        "format",
        "scale",
        "crop",
        "pad",
        "transpose",
        "hflip",
        "vflip",
        "rotate",
        "colorspace",
        "eq",
        "lut",
        "lutrgb",
        "lutyuv",
        "lut1d",
        "lut3d",
        "setsar",
        "setdar",
        "fade",
        "drawtext",
        "null",
        "copy",
        "setparams",
    }
)

# Filter separators outside of quotes; `\\,` is an escaped comma.
_SEPARATOR: re.Pattern[str] = re.compile(r"(?<!\\)[,;]")
_LABEL: re.Pattern[str] = re.compile(r"\[[^\]]*\]")


def _filters(filter_desc: str) -> list[tuple[str, str]]:
    """The names and options of the filters of a filter chain description."""
    ret = []
    # Drop quoted parts, where separators do not separate.
    unquoted = re.sub(r"'[^']*'", "''", filter_desc)
    for part in _SEPARATOR.split(unquoted):
        part = _LABEL.sub("", part).strip()
        if not part:
            continue
        name, _, options = part.partition("=")
        ret.append((re.split(r"[@ ]", name, maxsplit=1)[0], options))
    return ret


def _filter_names(filter_desc: str) -> list[str]:
    """The names of the filters of a filter chain description."""
    return [name for name, _ in _filters(filter_desc)]


# `fade` by time (`st`, `d`) and `drawtext` without the frame number process
# each frame on its own; `fade` by frame number (`s`, `n`, or positional) and
# `drawtext` with the frame number count the frames they receive.
_FADE_BY_TIME: re.Pattern[str] = re.compile(r"(^|:)(st|start_time|d|duration)=")
_FADE_BY_FRAME: re.Pattern[str] = re.compile(r"(^|:)(s|start_frame|n|nb_frames)=|:\d")
_FRAME_NUMBER: re.Pattern[str] = re.compile(r"%\{(n|frame_num|expr)\b|frame_num")


def _is_frame_filter(name: str, options: str) -> bool:
    if name == "fade":
        return bool(_FADE_BY_TIME.search(options)) and not _FADE_BY_FRAME.search(
            options
        )
    if name == "drawtext":
        return not _FRAME_NUMBER.search(options)
    return name in _PER_FRAME_FILTERS


def _other_filters(filter_desc: str) -> list[str]:
    """The filters of ``filter_desc`` that do not process each frame on their
    own."""
    return [n for n, o in _filters(filter_desc) if not _is_frame_filter(n, o)]


def _is_per_frame(filter_desc: str) -> bool:
    """Whether all the filters of ``filter_desc`` process each frame on their
    own."""
    return not _other_filters(filter_desc)


def _check_filters(filter_desc: str | None, stacklevel: int) -> None:
    """Warn if ``filter_desc`` has filters that do not process each frame on
    its own (see `_PER_FRAME_FILTERS`)."""
    if filter_desc is None:
        return
    others = _other_filters(filter_desc)
    if not others:
        return
    warnings.warn(
        f"`filter_desc` has filters that do not process each frame on its own "
        f"({', '.join(sorted(set(others)))}). With sample decoding, the filter "
        "graph sees only the selected frames, each once, in display order "
        "(not in the order of the selection), not the whole video: e.g. a "
        "frame-rate filter (`fps`) resamples the selected frames, and `trim` "
        "or `select` counts and times them. When the filter changes the "
        "number of frames, the output is the frames the filter graph outputs, "
        "not one frame per selected index (repeated indices and the order of "
        "overlapping clips are lost). To resample or trim the video, use the "
        "`frame_rate`, `start` and `end` of the sampling config (e.g. "
        "`spdl.io.AllFrames(frame_rate=15)`).",
        UserWarning,
        stacklevel=stacklevel + 1,
    )
