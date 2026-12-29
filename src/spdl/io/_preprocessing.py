# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import math
from functools import cache
from typing import Any, TYPE_CHECKING

from . import _fuse
from .lib import _libspdl
from .utils import get_ffmpeg_filters

if TYPE_CHECKING:
    AudioCodec = _libspdl.AudioCodec
    AudioFrames = _libspdl.AudioFrames
    AudioPackets = _libspdl.AudioPackets
    ImageCodec = _libspdl.ImageCodec
    ImageFrames = _libspdl.ImageFrames
    ImagePackets = _libspdl.ImagePackets
    VideoCodec = _libspdl.VideoCodec
    VideoFrames = _libspdl.VideoFrames
    VideoPackets = _libspdl.VideoPackets

__all__ = [
    "get_audio_filter_desc",
    "get_video_filter_desc",
    "get_filter_desc",
    "get_abuffer_desc",
    "get_buffer_desc",
]


@cache
def _is_tpad_available() -> bool:
    """Check if tpad filter is available in the FFmpeg build.

    Returns:
        True if tpad filter is available, False otherwise.
    """
    return "tpad" in get_ffmpeg_filters()


def _get_channel_layout(num_channels: int) -> str:
    match num_channels:
        case 1:
            return "mono"
        case 2:
            return "stereo"
        case _:
            return f"{num_channels}c"


def _get_channel_filter(num_channels: int, sample_fmt: str | None) -> str:
    layout = _get_channel_layout(num_channels)
    if sample_fmt is None:
        return f"aformat=channel_layouts={layout}"
    if sample_fmt in ("flt", "fltp", "dbl", "dblp"):
        return f"aformat=sample_fmts={sample_fmt}:channel_layouts={layout}"
    # Normalize the downmix gain for integer output, as ``ffmpeg -ac`` does.
    fmt = f"aformat=sample_fmts=fltp:channel_layouts={layout}"
    return f"aresample=rematrix_maxval=1,{fmt}"


def get_audio_filter_desc(
    *,
    sample_rate: int | None = None,
    num_channels: int | None = None,
    sample_fmt: str | None = "fltp",
    timestamp: tuple[float, float] | None = None,
    num_frames: int | None = None,
    filter_desc: str | None = None,
) -> str | None:
    """Construct FFmpeg filter expression for preprocessing audio.

    Args:
        sample_rate (int):
            *Optional:* Change the sample rate.

        num_channels (int):
            *Optional:* Change the number of channels.
            ``1`` and ``2`` use the standard ``mono`` and ``stereo`` layouts.
            The conversion uses the same downmix and upmix as ``ffmpeg -ac``.

        sample_fmt (str):
            *Optional:* Change the format of sample.
            Valid values are (``"u8"``, ``"u8p"``, ``"s16"``, ``"s16p"``,
            ``"s32"``, ``"s32p"``, ``"flt"``, ``"fltp"``, ``"s64"``,
            ``"s64p"``, ``"dbl"``, ``"dblp"``).

            The suffix ``"p"`` means planar format, i.e. when data are converted
            to Tensor, the shape is ``(num_channels, num_frames)`` instead of
            ``(num_frames, num_channels)``.

            Default `"fltp"`. The audio samples are converted to 32-bit floating
            point in [-1, 1] range.

        timestamp (tuple[float, float]):
            *Optional:* Trim the audio by start and end time.
            This has to match the value passed to demux functions, which can be
            retrieved from :py:attr:`spdl.io.AudioPackets.timestamp`.

        num_frames (int):
            *Optional:* Fix the number of output frames by
            dropping the exceeding frames or padding with silence.

    Returns:
        Filter description.

    See Also:
        - :doc:`../io/filtering` - Complete guide to FFmpeg filters
        - :doc:`../io/basic` - Using filters with high-level loading functions

    .. versionchanged:: 0.10.0
       With a floating-point ``sample_fmt``, the channel conversion uses the
       standard FFmpeg gain, the same as ``ffmpeg -ac 1 -f f32le``
       (``0.7071`` per channel for stereo to mono). With an integer
       ``sample_fmt``, it uses the normalized gain, the same as
       ``ffmpeg -ac 1 -sample_fmt s16`` (``0.5`` per channel for stereo to
       mono), to prevent clipping. Before, the gain depended on the sample
       format of the source. The resampling and the other filters run in
       floating point, and the output is converted to ``sample_fmt`` once,
       at the end. The output layout of 1 and 2 channels is now ``mono``
       and ``stereo``.
    """
    parts = []
    if num_channels is not None:
        parts.append(_get_channel_filter(num_channels, sample_fmt))
    if sample_rate is not None:
        parts.append(f"aresample={sample_rate}")

    if timestamp is not None:
        start, end = timestamp
        ts = []
        if not math.isinf(start):
            ts.append(f"start={start}")
        if not math.isinf(end):
            ts.append(f"end={end}")
        if ts:
            parts.append(f"atrim={':'.join(ts)}")

    if num_frames is not None:
        parts.append("apad")
        parts.append(f"atrim=end_sample={num_frames}")
    if filter_desc is not None:
        parts.append(filter_desc)
    if sample_fmt is not None:
        parts.append(f"aformat=sample_fmts={sample_fmt}")

    if parts:
        return ",".join(parts)
    return None


def get_video_filter_desc(
    *,
    frame_rate: tuple[int, int] | None = None,
    timestamp: tuple[float, float] | None = None,
    scale_width: int | None = None,
    scale_height: int | None = None,
    scale_algo: str = "bicubic",
    scale_mode: str | None = "pad",
    crop_width: int | None = None,
    crop_height: int | None = None,
    pix_fmt: str | None = "rgb24",
    num_frames: int | None = None,
    pad_mode: str | None = None,
    filter_desc: str | None = None,
) -> str | None:
    """Construct FFmpeg filter expression for preprocessing video/image.

    Args:
        frame_rate: `Video`: *Optional:* Change the frame rate.

        timestamp:
            *Optional:* Trim the video by start and end time.
            This has to match the value passed to demux functions, which can be
            retrieved from :py:attr:`spdl.io.VideoPackets.timestamp`.

        scale_width:
            `Video`, `Image`: *Optional:* Change the resolution of the frame.
            If ``0``, the original width is used. If ``-n``, the image is rescaled
            so that aspect ratio is maintained, then adjusted so that the size is
            divisible by ``n``.

        scale_height:
            `Video`, `Image`: *Optional:* Change the resolution of the frame.
            If ``0``, the original height is used. If ``-1``, the image is rescaled
            so that aspect ratio is maintained, then adjusted so that the size is
            divisible by ``n``.

        scale_algo:
            `Video`, `Image`: *Optional:* Scaling algorithm.
            See https://ffmpeg.org/ffmpeg-scaler.html for the available values.

        scale_mode:
            `Video`, `Image`: *Optional:* How to handle the different aspect
            ratio when changing the resolution of the frame.

            - ``"pad"``: Scale the image so that the entire content of the original
              image is present with padding.
            - ``"crop"``: Scale the image first to cover the entire region of the
              output resolution, then crop the excess.
            - ``None``: The image is scaled as-is.

        crop_width:
            `Video`, `Image`: *Optional:* Width of the center crop after scaling.
            If omitted, keep the full width.

        crop_height:
            `Video`, `Image`: *Optional:* Height of the center crop after scaling.
            If omitted, keep the full height.

        pix_fmt:
            `Video`, `Image`: *Optional:* Change the pixel format.
            Valid values are (``"gray8"``, ``"rgba"``, ``"rgb24"``, ``"yuv444p"``,
            ``"yuv420p"``, ``"yuv422p"``, ``"nv12"``).

        num_frames:
            `Video`: *Optional:* Fix the number of output frames by
            dropping the exceeding frames or padding.
            The default behavior when padding is to repeat the last frame.
            This can be changed to fixed color frame with ``pad_mode`` argument.

        pad_mode:
            `Video`, *Optional:* Change the padding frames to the given color.

    Returns:
        Filter description.

    See Also:
        - :doc:`../io/filtering` - Complete guide to FFmpeg filters
        - :doc:`../io/basic` - Using filters with high-level loading functions
    """
    parts = []
    if frame_rate is not None:
        parts.append(f"fps={frame_rate[0]}/{frame_rate[1]}")

    if timestamp is not None:
        start, end = timestamp
        ts = []
        if not math.isinf(start):
            ts.append(f"start={start}")
        if not math.isinf(end):
            ts.append(f"end={end}")
        if ts:
            parts.append(f"trim={':'.join(ts)}")

    if scale_width is not None or scale_height is not None:
        w = scale_width or 0
        h = scale_height or 0
        scale = [f"{w=}", f"{h=}", f"flags={scale_algo}"]
        if scale_mode is None:
            parts.append(f"scale={':'.join(scale)}")
        elif scale_mode == "pad":
            scale.append("force_original_aspect_ratio=decrease")
            parts.append(f"scale={':'.join(scale)}")
            parts.append(f"pad={w=}:{h=}:x=-1:y=-1:color={pad_mode or 'black'}")
        elif scale_mode == "crop":
            scale.append("force_original_aspect_ratio=increase")
            parts.append(f"scale={':'.join(scale)}")
            parts.append(f"crop={w=}:{h=}")
        else:
            raise ValueError(
                f"Unexpected `scale_mode` value ({scale_mode}). "
                'Expected values are "pad", "crop", or None.'
            )
    if crop_width is not None or crop_height is not None:
        crop = []
        if crop_width is not None:
            crop.append(f"w={crop_width}")
        if crop_height is not None:
            crop.append(f"h={crop_height}")
        parts.append(f"crop={':'.join(crop)}")
    if num_frames is not None:
        if not _is_tpad_available():
            raise RuntimeError(
                "The `tpad` filter is not available in your FFmpeg build. "
                "Using `num_frames` requires FFmpeg 4.2 or later."
            )
        pad = (
            "tpad=stop=-1:stop_mode=clone"
            if pad_mode is None
            else f"tpad=stop=-1:stop_mode=add:color={pad_mode}"
        )
        parts.append(pad)
        parts.append(f"trim=end_frame={num_frames}")
    if filter_desc is not None:
        parts.append(filter_desc)
    if pix_fmt is not None:
        parts.append(f"format=pix_fmts={pix_fmt}")
    if parts:
        return ",".join(parts)
    return None


def get_filter_desc(
    packets: "AudioPackets | VideoPackets | ImagePackets", **filter_args: Any
) -> str | None:
    """Get the filter to process the given packets.

    Args:
        packets: Packet to process.

    Other args:
        filter_args: Passed to :py:func:`~spdl.io.get_audio_filter_desc` or
            :py:func:`~spdl.io.get_video_filter_desc`.

    Returns:
        The resulting filter expression.
    """
    packets = _fuse._unwrap_materialized(packets)
    media: str | None
    if _fuse._is_symbol(packets):
        media, timestamp = _fuse._packets_info(packets)
    else:
        media = _get_media_type(packets)
        timestamp = getattr(packets, "timestamp", None)
    match media:
        case "audio":
            # When audio packets have `timestamp` attribute, we delegate to `atrim` filter.
            return get_audio_filter_desc(timestamp=timestamp, **filter_args)
        case "video" | "image":
            # When video packets have `timestamp` attribute, we manually filter the frame
            # in the decoding logic, so we don't use `trim` filter.
            return get_video_filter_desc(timestamp=None, **filter_args)
        case _:
            raise TypeError(f"Unexpected type: {type(packets)}")


def _get_media_type(packets: object) -> str | None:
    match type(packets):
        case _libspdl.AudioPackets:
            return "audio"
        case _libspdl.VideoPackets:
            return "video"
        case _libspdl.ImagePackets:
            return "image"
        case _:
            return None


################################################################################
# Filter graph
################################################################################


def get_abuffer_desc(
    codec: "AudioCodec",
    *,
    label: str | None = None,
    sample_fmt: str | None = None,
) -> str:
    """Construct ``abuffer`` filter description that can be used as an audio input to
    :py:class:`FilterGraph`.

    .. seealso::

       - https://ffmpeg.org/ffmpeg-filters.html#abuffer:
         The official documentation for ``abuffer``.

    .. admonition:: Example

       .. code-block::

          path = "foo.mp4"

          demuxer = spdl.io.Demuxer(path)
          codec = demuxer.audio_codec
          decoder = spdl.io.Decoder(codec, filter_desc=None)
          # use `anull` filter which does nothing for the illustration purpose
          filter_graph = spdl.io.FilterGraph(f"{get_abuffer_desc(codec)},anull,abuffersink")

          for packets in demuxer.streaming_demux(demuxer.audio_stream_index, duration=1):
              for frames in decoder.streaming_decode_packets(packets):
                  filter_graph.add_frames(frames)
                  frames = filter_graph.get_frames()

    Args:
        codec: The source audio codec
        label: *Optional* Attach a label to the ``abuffer`` node, so that it can
            be referenced later. This makes it easy to refer to the input node when building
            filter graph with multiple input nodes.
            Without this argument, FFmpeg will construct a name like
            ``Parsed_abuffer_0``.
        sample_fmt: If provided, override the sample format.

    Returns
        The resulting ``abuffer`` filter expression.
    """
    name = "abuffer" if label is None else f"abuffer@{label}"
    args = ":".join(
        [
            f"time_base={codec.time_base[0]}/{codec.time_base[1]}",
            f"sample_rate={codec.sample_rate}",
            f"sample_fmt={sample_fmt or codec.sample_fmt}",
            f"channel_layout={codec.channel_layout}",
        ]
    )
    return f"{name}={args}"


def get_buffer_desc(
    codec: "VideoCodec | ImageCodec",
    label: str | None = None,
    pix_fmt: str | None = None,
) -> str:
    """Construct ``abuffer`` filter description that can be used as an video/image input to
    :py:class:`FilterGraph`.

    .. seealso::

       - https://ffmpeg.org/ffmpeg-filters.html#buffer:
         The official documentation for ``buffer``.

    .. admonition:: Example

       .. code-block::

          demuxer = spdl.io.Demuxer(sample.path)
          codec = demuxer.video_codec
          decoder = spdl.io.Decoder(codec, filter_desc=None)
          # use `null` filter which does nothing for the illustration purpose
          filter_graph = spdl.io.FilterGraph(f"{get_buffer_desc(codec)},null,buffersink")

          for packets in demuxer.streaming_demux(demuxer.video_stream_index, duration=1):
              for frames in decoder.streaming_decode_packets(packets):
                  filter_graph.add_frames(frames)
                  frames = filter_graph.get_frames()

    Args:
        codec: The source video/image codec
        label: *Optional* Attach a label to the ``abuffer`` node, so that it can
            be referenced later. This makes it easy to refer to the input node when building
            filter graph with multiple input nodes.
            Without this argument, FFmpeg will construct a name like
            ``Parsed_buffer_0``.
        pix_fmt: If provided, override the pixel format (and omit the color
            matrix and range of the codec).

    Returns
        The resulting ``buffer`` filter expression.

    .. versionchanged:: 0.10.0
       With FFmpeg 7.0 and later, the expression includes the color matrix
       and range of the codec (``colorspace`` and ``range``), if it has them.
       Without them, FFmpeg 8 and later convert tagged frames to an untagged
       color matrix when converting between YUV formats, which changed the
       colors.
    """
    name = "buffer" if label is None else f"buffer@{label}"
    args = ":".join(
        [
            f"video_size={codec.width}x{codec.height}",
            f"pix_fmt={pix_fmt or codec.pix_fmt}",
            f"time_base={codec.time_base[0]}/{codec.time_base[1]}",
            f"pixel_aspect={codec.sample_aspect_ratio[0]}/{codec.sample_aspect_ratio[1]}",
        ]
    )
    # The color matrix and range of the codec's frames, so that FFmpeg (8 and
    # later) does not convert them to an untagged color matrix.
    color = "" if pix_fmt else _libspdl._get_buffer_color_options(codec)
    return f"{name}={args}{color}"
