# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


__all__ = [
    # DEMUXING
    "Demuxer",
    "demux_audio",
    "demux_video",
    "demux_image",
    # BIT STREAM FILTERING
    "BSF",
    "apply_bsf",
    # DECODING
    "Decoder",
    "decode_packets",
    "decode_packets_nvdec",
    "decode_image_nvjpeg",
    "nvdec_decoder",
    # FRAME CONVERSION
    "convert_array",
    "convert_frames",
    # DATA TRANSFER
    "transfer_buffer",
    "transfer_buffer_cpu",
    # COLOR CONVERSION
    "nv12_to_rgb",
    "nv12_to_bgr",
    # ENCODING
    "Muxer",
    "create_reference_audio_frame",
    "create_reference_video_frame",
]

import logging
import threading
import warnings
from collections.abc import Iterator, Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    cast,
    Generic,
    overload,
    Protocol,
    TYPE_CHECKING,
    TypeAlias,
    TypeVar,
)

try:
    from spdl._internal import log_api_usage_once
except ImportError:

    def log_api_usage_once(_: str) -> None:
        pass


try:
    from .fb import _is_sample_decode_enabled  # type: ignore[import-not-found]
except ImportError:

    def _is_sample_decode_enabled() -> bool:
        return True


from . import _cuda_video_decoders, _fuse, _nvdec_decoder, _preprocessing
from ._common import _as_storage, _resolve_src
from .lib import _libspdl, _libspdl_cuda, _libspdl_nvjpeg

# The rollback switch of the sample decoding optimizations (IDR-only grouping
# of H.264, and decoding only the selected frames), read once.
_SAMPLE_DECODE_ENABLED: bool = _is_sample_decode_enabled()

# We import NumPy only when type-checking.
# The functions of this module do not need NumPy itself to run.
# This is for experimenting with FT (no-GIL) Python.
# Once NumPy supports FT Python, we can import normally.
if TYPE_CHECKING:
    import numpy as np
    import torch
    from numpy.typing import NDArray

    UintArray = NDArray[np.uint8]
    Tensor = torch.Tensor

    AudioCodec = _libspdl.AudioCodec
    AudioDecoder = _libspdl.AudioDecoder
    AudioEncodeConfig = _libspdl.AudioEncodeConfig
    AudioEncoder = _libspdl.AudioEncoder
    AudioFrames = _libspdl.AudioFrames
    AudioPackets = _libspdl.AudioPackets
    CPUBuffer = _libspdl.CPUBuffer
    CPUStorage = _libspdl.CPUStorage
    DecodeConfig = _libspdl.DecodeConfig
    DemuxConfig = _libspdl.DemuxConfig
    ImageCodec = _libspdl.ImageCodec
    ImageFrames = _libspdl.ImageFrames
    ImagePackets = _libspdl.ImagePackets
    _PacketsIterator = _libspdl.PacketsIterator
    VideoCodec = _libspdl.VideoCodec
    VideoDecoder = _libspdl.VideoDecoder
    VideoEncodeConfig = _libspdl.VideoEncodeConfig
    VideoEncoder = _libspdl.VideoEncoder
    VideoFrames = _libspdl.VideoFrames
    VideoPackets = _libspdl.VideoPackets

    CUDABuffer = _libspdl_cuda.CUDABuffer
    CUDAConfig = _libspdl_cuda.CUDAConfig
    from ._nvdec_decoder import NvDecDecoder

    SourceType: TypeAlias = "str | Path | bytes | memoryview[Any] | UintArray | Tensor"


_LG: logging.Logger = logging.getLogger(__name__)
T = TypeVar("T")

_FILTER_DESC_DEFAULT = "__PLACEHOLDER__"

# Type alias for timestamp values that can be float or fraction (as tuple or Fraction)
TimeValue = float | Decimal | str | Fraction
TimeWindow = tuple[TimeValue, TimeValue]


_INT32_MAX = 2**31 - 1
_INT64_MAX = 2**63 - 1


def _convert_time_window(window: TimeWindow) -> tuple[tuple[int, int], tuple[int, int]]:
    """Convert a time window to AVRational pairs.

    Args:
        window: Time window with start and end values

    Returns:
        A tuple of two (numerator, denominator) pairs
    """

    def _(val: float | Decimal | str | Fraction) -> tuple[int, int]:
        frac = Fraction(val)  # pyre-ignore[6]
        if max(abs(frac.numerator), frac.denominator) > _INT64_MAX:
            # The exact value of a float can need more than 64 bits (e.g.
            # 1e-5 is n / 2**69); the native side reduces it to a 32-bit
            # fraction anyway.
            frac = frac.limit_denominator(_INT32_MAX)
            if abs(frac.numerator) > _INT64_MAX:
                raise ValueError(f"The timestamp {val} is out of range.")
        return (frac.numerator, frac.denominator)

    start, end = window
    return (_(start), _(end))


################################################################################
# Demuxing
################################################################################


class Demuxer:
    """Demuxer can demux audio, video and image from the source.

    .. note::

       When running multiple ``Demuxer`` instances concurrently, keep the
       concurrency low (2--3 threads).  ``Demuxer`` construction calls
       FFmpeg's ``avformat_find_stream_info``, which opens a decoder via
       ``avcodec_open2`` to probe each stream.  For codecs backed by
       external libraries (e.g. libvpx, libaom, libopus) whose
       thread-safety guarantees are unknown to FFmpeg, this initialization
       is guarded by a process-wide ``codec_mutex``
       (``FF_CODEC_CAP_NOT_INIT_THREADSAFE``).  At higher concurrency
       threads serialize on this lock and per-item latency rises without
       improving throughput.

    Args:
        src: Source identifier.
            If `str` type, it is interpreted as a source location,
            such as local file path or URL. If `bytes` type,
            then they are interpreted as in-memory data.
            If array type (objects implement buffer protocol,
            such as NumPy NDArray and PyTorch Tensor), then they must be
            1 dimensional uint8 array, which contains the raw bytes of the
            source.

        demux_config (DemuxConfig): Custom I/O config.

        name: Optional custom name for this demuxer instance. When provided,
            this name will be used in error messages instead of generic identifiers
            like memory addresses. This is particularly useful when demuxing from
            in-memory data (bytes/arrays) to make debugging easier. For file-based
            sources, the filename already provides context, so this parameter is
            typically not needed.
    """

    def __init__(
        self,
        src: "SourceType",
        *,
        demux_config: "DemuxConfig | None" = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._demuxer: _libspdl.Demuxer
        if _fuse._is_symbol(src):
            self._demuxer = _fuse._record_open(
                src, demux_config=demux_config, name=name, kwargs=kwargs
            )
            return
        if (
            recorded := _fuse._record_open_source(
                src, demux_config=demux_config, name=name, kwargs=kwargs
            )
        ) is not None:
            self._demuxer = recorded
            return
        # pyrefly: ignore [no-matching-overload]
        self._demuxer = _libspdl.make_demuxer(
            _resolve_src(src),  # pyre-ignore[6]
            demux_config=demux_config,
            name=name,
            **kwargs,
        )

    def demux_audio(
        self, window: TimeWindow | None = None, *, bsf: str | None = None
    ) -> "AudioPackets":
        """Demux audio from the source.

        Args:
            window:
                A time window specifying start and end times.
                If omitted, the entire audio is demuxed.
            bsf: Bit-stream filter expression

        Returns:
            Demuxed audio packets.
        """
        log_api_usage_once("spdl.io.Demuxer.demux_audio")

        window_ = _convert_time_window(window) if window is not None else None
        return self._demuxer.demux_audio(window=window_, bsf=bsf)

    def demux_video(
        self, window: TimeWindow | None = None, *, bsf: str | None = None
    ) -> "VideoPackets":
        """Demux video from the source.

        Args:
            window:
                A time window specifying start and end times.
                If omitted, the entire video is demuxed.

        Returns:
            Demuxed video packets.
        """
        log_api_usage_once("spdl.io.Demuxer.demux_video")

        window_ = _convert_time_window(window) if window is not None else None
        return self._demuxer.demux_video(window=window_, bsf=bsf)

    def demux_image(self, *, bsf: str | None = None) -> "ImagePackets":
        """Demux image from the source.

        Returns:
            Demuxed image packets.
        """
        log_api_usage_once("spdl.io.Demuxer.demux_image")

        return self._demuxer.demux_image(bsf=bsf)

    @overload
    def streaming_demux(
        self,
        indices: None = None,
        *,
        duration: float = -1,
        num_packets: int = -1,
    ) -> "Iterator[VideoPackets | AudioPackets | ImagePackets]": ...

    @overload
    def streaming_demux(
        self,
        indices: int,
        *,
        duration: float = -1,
        num_packets: int = -1,
    ) -> "Iterator[VideoPackets | AudioPackets | ImagePackets]": ...

    @overload
    def streaming_demux(
        self,
        indices: Sequence[int] | set[int],
        *,
        duration: float = -1,
        num_packets: int = -1,
    ) -> "Iterator[dict[int, VideoPackets | AudioPackets | ImagePackets]]": ...

    def streaming_demux(
        self,
        indices: Sequence[int] | set[int] | int | None = None,
        *,
        duration: float = -1,
        num_packets: int = -1,
    ) -> "Iterator[dict[int, AudioPackets | VideoPackets | ImagePackets] | AudioPackets | VideoPackets | ImagePackets]":
        """Stream demux packets from the source.

        .. admonition:: Example - Streaming decoding audio

           .. code-block::

              src = "foo.mp4"
              with spdl.io.Demuxer(src) as demuxer:
                  index = demuxer.audio_stream_index
                  audio_decoder = spdl.io.Decoder(demuxer.audio_codec)
                  packet_stream = demuxer.streaming_demux([index], duration=3)
                  for packets in packet_stream:
                      if index in packets:
                          for frames in audio_decoder.streaming_decode_packets(
                              packets[index]
                          ):
                              buffer = spdl.io.convert_frames(frames)
                  for frames in audio_decoder.flush():
                      buffer = spdl.io.convert_frames(frames)

        """
        log_api_usage_once("spdl.io.Demuxer.streaming_demux")

        if duration <= 0 and num_packets <= 0:
            raise ValueError("Either `duration` or `num_packets` must be specified.")
        if duration > 0 and num_packets > 0:
            raise ValueError(
                "Only one of `duration` or `num_packets` can be specified. ",
                f"Found: {duration=}, {num_packets=}.",
            )

        if indices is None:
            idxs = {0}
        else:
            idxs = set([indices] if isinstance(indices, int) else indices)

        ite: _PacketsIterator = self._demuxer.streaming_demux(
            idxs, duration=duration, num_packets=num_packets
        )
        return _StreamingDemuxer(
            ite, self, unwrap=(indices is None or isinstance(indices, int))
        )

    def has_audio(self) -> bool:
        """Returns true if the source has audio stream."""
        return self._demuxer.has_audio()

    @property
    def video_stream_index(self) -> int:
        """The index of default video stream."""
        return self._demuxer.video_stream_index

    @property
    def audio_stream_index(self) -> int:
        """The index of default audio stream."""
        return self._demuxer.audio_stream_index

    @property
    def audio_codec(self) -> "AudioCodec":
        """The codec metadata of the default audio stream."""
        return self._demuxer.audio_codec

    @property
    def video_codec(self) -> "VideoCodec":
        """The codec metadata of the default video stream."""
        return self._demuxer.video_codec

    @property
    def image_codec(self) -> "ImageCodec":
        """The codec metadata  of the default image stream."""
        return self._demuxer.image_codec

    def __enter__(self) -> "Demuxer":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, exc_traceback: Any) -> None:
        self._demuxer._drop()  # type: ignore[attr-defined]


class _StreamingDemuxer:
    def __init__(self, ite: "_PacketsIterator", demuxer: Demuxer, unwrap: bool) -> None:
        self._demuxer = demuxer  # For keeping the reference.
        self._ite = ite
        self._unwrap = unwrap

    def __iter__(self) -> "_StreamingDemuxer":
        return self

    def __next__(
        self,
    ) -> "dict[int, AudioPackets | VideoPackets | ImagePackets] | AudioPackets | VideoPackets | ImagePackets":
        item = next(self._ite)
        if self._unwrap:
            assert len(item) == 1
            return next(iter(item.values()))
        return item


def demux_audio(
    src: "SourceType",
    *,
    timestamp: TimeWindow | None = None,
    demux_config: "DemuxConfig | None" = None,
    bsf: str | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> "AudioPackets":
    """Demux audio from the source.

    Args:
        src: See :py:class:`~spdl.io.Demuxer`.
        timestamp: See :py:meth:`spdl.io.Demuxer.demux_audio`.
        demux_config (DemuxConfig): See :py:class:`~spdl.io.Demuxer`.
        name: Optional name for error messages.

    Returns:
        Demuxed audio packets.
    """
    with Demuxer(src, demux_config=demux_config, name=name, **kwargs) as demuxer:
        return demuxer.demux_audio(window=timestamp, bsf=bsf)


def demux_video(
    src: "SourceType",
    *,
    timestamp: TimeWindow | None = None,
    demux_config: "DemuxConfig | None" = None,
    bsf: str | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> "VideoPackets":
    """Demux video from the source.

    Args:
        src: See :py:class:`~spdl.io.Demuxer`.
        timestamp: See :py:meth:`spdl.io.Demuxer.demux_video`.
        demux_config (DemuxConfig): See :py:class:`~spdl.io.Demuxer`.
        bsf: Bit-stream filter expression
        name: Optional name for error messages.

    Returns:
        Demuxed video packets.
    """
    with Demuxer(src, demux_config=demux_config, name=name, **kwargs) as demuxer:
        return demuxer.demux_video(window=timestamp, bsf=bsf)


def demux_image(
    src: "SourceType",
    *,
    demux_config: "DemuxConfig | None" = None,
    bsf: str | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> "ImagePackets":
    """Demux image from the source.

    Args:
        src: See :py:class:`~spdl.io.Demuxer`.
        demux_config (DemuxConfig): See :py:class:`~spdl.io.Demuxer`.
        bsf: Bit-stream filter expression
        name: Optional name for error messages.

    Returns:
        Demuxed image packets.
    """
    with Demuxer(src, demux_config=demux_config, name=name, **kwargs) as demuxer:
        return demuxer.demux_image(bsf=bsf)


################################################################################
# Bit stream filtering
################################################################################

TCodec = TypeVar("TCodec", "AudioCodec", "VideoCodec", "ImageCodec")
TPackets = TypeVar("TPackets", "AudioPackets", "VideoPackets", "ImagePackets")


class _BSFProtocol(Protocol[TPackets]):
    def filter(self, packets: TPackets, *, flush: bool = False) -> TPackets | None: ...
    def flush(self) -> TPackets | None: ...


class BSF(Generic[TCodec, TPackets]):
    """Apply bitstream filtering on packets object.

    The primal usecase of BFS in SPDL is to convert the H264 video packets to
    Annex B for video decoding.

    .. seealso::

       - https://ffmpeg.org/ffmpeg-bitstream-filters.html: The list of available
         bitstream filters and their usage.

       - :py:class:`NvDecDecoder`: NVDEC decoding requires the input video packets
         to be Annex B.

       - :py:func:`apply_bsf`: Applies bitstream filtering to the packet as one-off
         operation.

    .. admonition:: Example

       .. code-block::

          src = "foo.mp4"
          demuxer = spdl.io.Demuxer(src)
          # Note: When demuxing in streaming fashion, the packets do not have
          # codec information. To initialize BSF, get the codec from Demuxer.
          bsf = spdl.io.BSF(demuxer.video_codec, "h264_mp4toannexb")

          index = demuxer.video_stream_index
          for packets in demuxer.streaming_demux(index, num_packets=10):
              if (packets := bsf.filter(packets)) is not None:
                  ...

          if (packets := bsf.flush()) is not None:
              ...

    Args:
        codec: The input codec.
    """

    @overload
    def __init__(
        self: "BSF[AudioCodec, AudioPackets]", codec: "AudioCodec", bsf: str
    ) -> None: ...
    @overload
    def __init__(
        self: "BSF[VideoCodec, VideoPackets]", codec: "VideoCodec", bsf: str
    ) -> None: ...
    @overload
    def __init__(
        self: "BSF[ImageCodec, ImagePackets]", codec: "ImageCodec", bsf: str
    ) -> None: ...

    def __init__(self, codec: "AudioCodec | VideoCodec | ImageCodec", bsf: str) -> None:
        codec = _fuse._actual(codec)
        self._bsf: _BSFProtocol[TPackets] = _libspdl.make_bsf(codec, bsf)  # type: ignore[assignment]

    def filter(self, packets: TPackets, flush: bool = False) -> TPackets | None:
        """Apply the filter to the input packets

        Args:
            packets: The input packets.
            flush: If ``True``, then notify the filter that this is the end
                of the stream and let it flush the internally buffered packets.

        Returns:
            Filtered packet object or ``None`` if the internal filtering mechanism
            holds the packets and does not return any packet.
        """
        return self._bsf.filter(_fuse._actual(packets), flush=flush)

    def flush(self) -> TPackets | None:
        return self._bsf.flush()


@overload
def apply_bsf(packets: "AudioPackets", bsf: str) -> "AudioPackets | None": ...
@overload
def apply_bsf(packets: "VideoPackets", bsf: str) -> "VideoPackets | None": ...
@overload
def apply_bsf(packets: "ImagePackets", bsf: str) -> "ImagePackets | None": ...


def apply_bsf(packets: TPackets, bsf: str) -> TPackets | None:
    """Apply bit stream filter to packets.

    The primal usecase of BFS in SPDL is to convert the H264 video packets to
    Annex B for video decoding.

    .. admonition:: Example - One-off demuxing

       .. code-block::

          src = "foo.mp4"
          packets = spdl.io.demux_video(src)
          packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")

    Args:
        packets: Packets (audio/video/image) object
        bsf: A bitstream filter description.

    Returns:
        Filtered packet object, or ``None`` if the filter produces no packets.

    .. seealso::

       - https://ffmpeg.org/ffmpeg-bitstream-filters.html: The list of available
         bitstream filters and their usage.

       - :py:class:`NvDecDecoder`: NVDEC decoding requires the input video packets
         to be Annex B.

       - :py:class:`BSF`: Same operation but for streaming processing.
    """
    packets = _fuse._unwrap_materialized(packets)
    if _fuse._is_symbol(packets):
        return _fuse._record_bsf(packets, bsf)
    if packets.codec is None:
        raise ValueError("The packets object does not have codec.")
    return BSF(packets.codec, bsf).filter(packets, flush=True)  # type: ignore[arg-type, return-value]


################################################################################
# Decoding
################################################################################


def _resolve_filter_body(
    filter_desc: str,
    media: str,
    timestamp: tuple[float, float] | None = None,
) -> str | None:
    """Resolve the filter between the buffer source and the sink.

    Shared by eager decoding and :py:mod:`spdl.io._fuse`, which attaches the
    codec-dependent source and the sink at run time. ``None`` disables filtering.
    """
    if filter_desc != _FILTER_DESC_DEFAULT:
        return filter_desc
    match media:
        case "audio":
            return _preprocessing.get_audio_filter_desc(timestamp=timestamp)
        case "video" | "image":
            # The decoders drop the video frames outside of the time window
            # themselves, so the filter does not trim them (see
            # `get_filter_desc`). Thus, the filter only converts the pixel
            # format, which SPDL's kernel does.
            return _preprocessing.get_video_filter_desc()
        case _:
            raise ValueError(f"Unexpected media type: {media}")


def _resolve_filter_graph(
    filter_desc: str,
    codec: "AudioCodec | VideoCodec | ImageCodec",
    timestamp: tuple[float, float] | None = None,
) -> str | None:
    match codec:
        case _libspdl.AudioCodec():
            fd = _resolve_filter_body(filter_desc, "audio", timestamp)
            src = _preprocessing.get_abuffer_desc(codec)
            sink = "abuffersink"
        case _libspdl.VideoCodec():
            fd = _resolve_filter_body(filter_desc, "video", timestamp)
            src = _preprocessing.get_buffer_desc(codec)
            sink = "buffersink"
        case _libspdl.ImageCodec():
            fd = _resolve_filter_body(filter_desc, "image")
            src = _preprocessing.get_buffer_desc(codec)
            sink = "buffersink"
        case _:
            raise ValueError(f"Unexpected codec type: {type(codec)}")

    if fd is None:
        return None
    return f"{src},{fd},{sink}"


@overload
def Decoder(
    codec: "AudioCodec",
    *,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    decode_config: "DecodeConfig | None" = None,
) -> "AudioDecoder": ...


@overload
def Decoder(
    codec: "VideoCodec",
    *,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    decode_config: "DecodeConfig | None" = None,
) -> "VideoDecoder": ...


def Decoder(
    codec: "AudioCodec | VideoCodec",
    *,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    decode_config: "DecodeConfig | None" = None,
) -> "AudioDecoder | VideoDecoder":
    """Initialize a decoder object that can incrementally decode packets of the same stream.

    .. admonition:: Example

       .. code-block::

          src = "foo.mp4"

          demuxer = spdl.io.Demuxer(src)
          decoder = spdl.io.Decoder(demuxer.video_codec)
          for packets in demuxer.streaming_demux(demuxer.video_stream_index, num_packets=10):
              for frames in decoder.streaming_decode_packets(packets):
                  # Process frames
                  ...

          for frames in decoder.flush():
              # Process remaining frames
              ...

    Args:
        codec (AudioCodec, VideoCodec or ImageCodec):
            The codec of the incoming packets.
        filter_desc (str): *Optional:* See :py:func:`decode_packets`.
        decode_config (DecodeConfig): *Optional:* See :py:func:`decode_packets`.

    Returns:
        Decoder instance.

    """
    log_api_usage_once("spdl.io.Decoder")

    codec = _fuse._actual(codec)

    if filter_desc is not None:
        filter_desc = _resolve_filter_graph(filter_desc, codec)

    return _libspdl.make_decoder(
        codec,  # pyre-ignore[6]
        filter_desc=filter_desc,
        decode_config=decode_config,
    )


@overload
def decode_packets(
    packets: "AudioPackets",
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    decode_config: "DecodeConfig | None" = None,
    *,
    num_frames: int = -1,
) -> "AudioFrames": ...
@overload
def decode_packets(
    packets: "VideoPackets",
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    decode_config: "DecodeConfig | None" = None,
    *,
    num_frames: int = -1,
) -> "VideoFrames": ...
@overload
def decode_packets(
    packets: "ImagePackets",
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    decode_config: "DecodeConfig | None" = None,
    *,
    num_frames: int = -1,
) -> "ImageFrames": ...


def decode_packets(
    packets: "AudioPackets | VideoPackets | ImagePackets",
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    decode_config: "DecodeConfig | None" = None,
    *,
    num_frames: int = -1,
) -> "AudioFrames | VideoFrames | ImageFrames":
    """Decode packets.

    .. versionchanged:: 0.10.0
       The RGB24 output of 8-bit JPEG images (4:2:0 and 4:2:2) comes from
       SPDL's SIMD YUV-to-RGB kernel, not from the filter graph, when
       ``filter_desc`` only changes the pixel format to ``rgb24`` (the
       default). The values can differ by up to 3 from version 0.9.0. Images
       with an odd width or height (4:2:0), or an odd width (4:2:2), also
       use the kernel. The kernel uses the nearest chroma sample, so near
       sharp color edges, the values of these images can differ more.

    .. versionchanged:: 0.11.0
       The RGB24 output of 8-bit JPEG images (4:2:0 and 4:2:2) interpolates
       the chroma (``chroma_upsampling="bilinear"`` of
       :py:func:`~spdl.io.decode_config`), as the reference JPEG decoder does
       by default. The values are different from version 0.10.0, most near
       color edges. To get the values of version 0.10.0, give
       ``decode_config=spdl.io.decode_config(chroma_upsampling="nearest")``.

       Video frames whose filter only changes the pixel format to ``rgb24``
       (the default) are converted with SPDL's kernel, as when they are
       decoded into a buffer (they took the filter graph), and their chroma
       is interpolated at the chroma location of the frames in the same way.
       Thus, ``convert_frames(decode_packets(...))`` gives the same values
       as :py:func:`~spdl.io.load_video`. The default filter of video
       packets with a time window does not trim the frames (the decoder drops
       the frames outside of the window), so these frames are converted with
       the kernel too (they took the filter graph). With
       ``chroma_upsampling="nearest"``, 8-bit values are within 3 of
       version 0.10.0.

    Args:
        packets (AudioPackets, VideoPackets or ImagePackets): Packets object.

        filter_desc (str):
            *Optional:* Custom filter applied after decoding.
            To generate a description for common media processing operations,
            use :py:func:`~spdl.io.get_filter_desc` (if you have a packets object
            that has the timestamp set),
            :py:func:`~spdl.io.get_audio_filter_desc`, or
            :py:func:`~spdl.io.get_video_filter_desc`.
            If ``None`` is provided, then filtering is disabled.

            .. note::

               When decoding image/video packets, by default color space conversion
               is applied so that the output pixel format is rgb24.
               If you want to obtain frames without color conversion, disable filter by
               providing ``filter_desc=None``, or specify ``pix_fmt=None`` in
               the filter desc factory function.

        decode_config (DecodeConfig):
            *Optional:* Custom decode config.
            See :py:func:`~spdl.io.decode_config`,

        num_frames (int):
            *Optional:* The maximum number of frames to decode. A negative
            value (default) decodes all the frames. For audio, a frame is one
            chunk of samples from the decoder. For video with a time window,
            only the frames in the window count. For images, this argument
            has no effect: the decoder decodes only the first frame.

    Returns:
        Frames object.

    Note:
        The decoder thread configuration can significantly affect video decoding
        performance. By default, SPDL uses a single thread for decoding. You can
        customize this via ``decode_config`` using
        ``decoder_options={"threads": "X"}``, where ``X`` is the number of threads
        (or ``"0"`` to let FFmpeg choose automatically).

        The optimal configuration depends on your workload's characteristics.
        For benchmarking different thread configurations, see
        :doc:`./benchmark_video`.
    """

    packets = _fuse._unwrap_materialized(packets)
    if _fuse._is_symbol(packets):
        return _fuse._record_decode(
            packets,
            lambda media, ts: (
                None
                if filter_desc is None
                else _resolve_filter_body(filter_desc, media, ts)
            ),
            decode_config=decode_config,
            num_frames=num_frames,
        )

    if filter_desc is not None:
        assert (codec := packets.codec) is not None
        filter_desc = _resolve_filter_graph(
            filter_desc, codec, getattr(packets, "timestamp", None)
        )

    # Note:
    # SPDL IO bindings use C++ function overloading, which nanobind handles internally.
    # There are multiple `decode_packets` function with different input type registered.
    # The type stub generated by nanobind only has overload.
    # It is missing the union annotation, so we simply ignore the error.
    return _libspdl.decode_packets(
        packets,  # pyre-ignore[6]
        filter_desc=filter_desc,
        decode_config=decode_config,
        num_frames=num_frames,
    )


def _decode_packets_to_buffer(
    packets: "AudioPackets | VideoPackets | ImagePackets",
    decode_config: "DecodeConfig | None",
    filter_desc: str | None,
    storage: "CPUStorage | None" = None,
) -> "CPUBuffer":
    """``convert_frames(decode_packets(packets, ...))`` for audio, video and
    images, copying each frame into the buffer as it is decoded instead of
    keeping the frames."""
    if filter_desc is not None:
        assert (codec := packets.codec) is not None
        filter_desc = _resolve_filter_graph(
            filter_desc, codec, getattr(packets, "timestamp", None)
        )
    return _libspdl._decode_packets_to_buffer(
        packets,  # pyre-ignore[6]
        decode_config=decode_config,
        filter_desc=filter_desc,
        storage=storage,
    )


def decode_packets_nvdec(
    packets: "VideoPackets",
    *,
    device_config: "CUDAConfig",
    pix_fmt: str = "rgb",
    crop_left: int = 0,
    crop_top: int = 0,
    crop_right: int = 0,
    crop_bottom: int = 0,
    scale_width: int = -1,
    scale_height: int = -1,
    odd_size: str = "crop",
    color_matrix: str = "auto",
    color_range: str = "auto",
) -> "CUDABuffer":
    """**[Experimental]** Decode packets with NVDEC.

    This function allocates a single contiguous buffer upfront based on the
    number of packets in the time window, reducing memory allocator overhead
    for better performance.

    .. warning::

       This API is exmperimental. The performance is not probed, and the specification
       might change.

    .. versionchanged:: 0.0.10

       - The alpha channel was removed, and the supported format values were changed
         from ``"rgba"`` and ``"bgra"`` to ``"rgb"`` and ``"bgr"``.

       - ``width`` and ``height`` options were renamed to ``scale_width`` and
         ``scale_height``.

    .. versionchanged:: 0.9.0

       - AV1 videos are decoded on GPUs whose NVDEC supports AV1.
       - 10-bit and 12-bit 4:2:0 videos (e.g. HEVC Main10) are decoded into
         8-bit frames. Previously they failed.
       - RGB/BGR frames are converted directly from the decoder output, without
         an intermediate NV12 buffer, and the returned buffer is ready when the
         function returns.

    .. note::

       Unlike FFmpeg-based decoding, NVDEC returns GPU buffer directly.

    .. note::

       When feeding packets from concurrent demux workers, keep demux
       concurrency low (2--3 threads).  See :py:class:`~spdl.io.Demuxer`
       for details.

    .. seealso::

       :py:class:`NvDecDecoder`: The underlying decoder implementation, which supports
       incremental decoding.

    Args:
        packets: Packets object.

        device_config: The device to use for decoding. See :py:func:`spdl.io.cuda_config`.

        crop_left, crop_top, crop_right, crop_bottom (int):
            *Optional:* Crop the given number of pixels from each side.

        scale_width, scale_height (int): *Optional:* Resize the frame. Resizing is done after
            cropping.

        pix_fmt (str or `None`): *Optional:* Change the format of the pixel.
            Supported value is ``"rgb"`` and ``"bgr"``. Default: ``"rgb"``.

        odd_size (str): *Optional:* What to do when the size after cropping,
            without resizing, is odd. ``"crop"`` (default) drops the last
            column or row, so the size is even; ``"error"`` raises
            ``RuntimeError``. Before this option, odd sizes were output with
            a corrupted last row and column.

            .. versionadded:: 0.10.0

        color_matrix (str): *Optional:* The matrix of the RGB/BGR conversion:
            ``"auto"`` (default), ``"bt601"``, ``"bt709"`` or ``"bt2020"``.
            See :py:meth:`CudaVideoDecoders.decode`.

            .. versionadded:: 0.10.0

        color_range (str): *Optional:* The range of the YUV samples:
            ``"auto"`` (default), ``"limited"`` or ``"full"``.
            See :py:meth:`CudaVideoDecoders.decode`.

            .. versionadded:: 0.10.0

    Returns:
        A CUDABuffer object with shape [num_frames, 3, height, width].

    .. versionchanged:: 0.10.0
       The RGB conversion follows the video's color tags (``color_matrix``
       and ``color_range``). It used BT.709 limited range for all videos.
       10-bit 4:2:0 videos are converted from their 10-bit samples, with the
       chroma interpolated as in SPDL's CPU decoding. They were converted
       from 8-bit samples, with each chroma sample copied to its 2x2 pixels.

    .. versionchanged:: 0.11.0
       The RGB conversion interpolates the chroma of 4:2:0 videos bilinearly
       at the video's chroma location, with the fixed-point arithmetic of the
       CPU decoding, so the output is the same as the default output of the
       CPU decoding (8-bit videos took the nearest chroma sample in floating
       point, and 10-bit videos interpolated only the chroma rows).
    """
    log_api_usage_once("spdl.io.decode_packets_nvdec")
    packets = _fuse._unwrap_materialized(packets)
    if (
        _fuse._is_symbol(packets)
        and (factory := getattr(_libspdl_cuda, "_fused_decode_nvdec", None)) is not None
    ):
        valid_pix_fmts = ["rgb", "bgr"]
        if pix_fmt not in valid_pix_fmts:
            raise ValueError(f"`pix_fmt` must be either {valid_pix_fmts}")
        # Shut down at exit with the other decoders.
        _cuda_video_decoders._shared_decoders(device_config)
        return _fuse._record_cuda(
            packets,
            factory(
                device_config,
                pix_fmt == "bgr",
                crop_left,
                crop_top,
                crop_right,
                crop_bottom,
                scale_width,
                scale_height,
                odd_size,
                color_matrix,
                color_range,
            ),
            "packets",
            media="video",
            consume="NVDEC decoding",
        )
    packets = _fuse._actual(packets, unrecorded=True)

    valid_pix_fmts = ["rgb", "bgr"]
    if pix_fmt not in valid_pix_fmts:
        raise ValueError(f"`pix_fmt` must be either {valid_pix_fmts}")

    # Note
    # FFmpeg's implementation applies BSF to all H264/HEVC formats,
    #
    # https://github.com/FFmpeg/FFmpeg/blob/5e2b0862eb1d408625232b37b7a2420403cd498f/libavcodec/cuviddec.c#L1185-L1191
    #
    # while NVidia SDK samples exclude those with the following substrings in
    # long_name attribute
    #
    #  "QuickTime / MOV", "FLV (Flash Video)", "Matroska / WebM"
    if (codec := packets.codec) is None:
        raise ValueError(
            "The packets must have codec. "
            "The packets object does not have codec when streaming demuxing. "
            "The `decode_packets_nvdec` function is for one-off decoding. "
            "If you want to use NVDEC with streaming demuxing, instantiate "
            "NvDecDecoder object manually."
        )

    filtered_packets: VideoPackets | None = packets
    match codec.name:
        case "h264":
            filtered_packets = apply_bsf(packets, "h264_mp4toannexb")
        case "hevc":
            filtered_packets = apply_bsf(packets, "hevc_mp4toannexb")
        case _:
            pass

    _cuda_video_decoders._shared_decoders(device_config)
    return _libspdl_cuda._decode_clip(  # type: ignore[attr-defined]
        filtered_packets,
        device_config,
        pix_fmt,
        crop_left,
        crop_top,
        crop_right,
        crop_bottom,
        scale_width,
        scale_height,
        odd_size,
        color_matrix,
        color_range,
    )


def _resolve_src2(obj: object) -> memoryview:
    src = _resolve_src(obj)
    if isinstance(src, str):
        with open(src, "rb") as f:
            return memoryview(f.read())
    else:
        return src


def decode_image_nvjpeg(
    src: str | bytes | memoryview | Sequence[bytes | memoryview],
    *,
    device_config: "CUDAConfig | None" = None,
    scale_width: int = -1,
    scale_height: int = -1,
    pix_fmt: str = "rgb",
) -> "CUDABuffer":
    """**[Experimental]** Decode image with nvJPEG.

    .. warning::

       This API is exmperimental. The performance is not probed, and the specification
       might change.

    .. note::

       Unlike FFmpeg-based decoding, nvJPEG returns GPU buffer directly.

    .. versionchanged:: 0.8.0
       A single ``memoryview`` is decoded as one image instead of a batch.

    .. versionchanged:: 0.10.0
       A batch without ``scale_width`` and ``scale_height`` is decoded
       without resizing (was an error).

    .. versionchanged:: 0.10.0
       The images are resized with a CUDA kernel of SPDL (was NPP's Lanczos
       interpolation). An axis that becomes smaller uses area interpolation,
       and an axis that becomes larger uses linear interpolation. The pixel
       values are slightly different.

    Args:
        src: File path to a JPEG image or data in bytes/memoryview,
            or a sequence of data in bytes/memoryview (a batch).
        device_config: The CUDA device to use for decoding.

        scale_width, scale_height (int): Resize image. Give both or neither.
            For a batch without these values, all the images must have the
            same size.
        pix_fmt (str): *Optional* Output pixel format.
            Supported values are ``"RGB"`` or ``"BGR"``.

    Returns:
        A CUDABuffer object. Shape is ``[C==3, H, W]`` for one image, and
        ``[N, C==3, H, W]`` for a batch.

    Raises:
        RuntimeError: If ``src`` is a batch without ``scale_width`` and
            ``scale_height``, and the images do not have the same size.
    """
    log_api_usage_once("spdl.io.decode_image_nvjpeg")

    if device_config is None:
        raise ValueError("device_config must be provided.")

    data: memoryview | Sequence[memoryview]
    if isinstance(src, Sequence) and not isinstance(src, (str, bytes, memoryview)):
        data = [_resolve_src2(s) for s in src]
    else:
        data = _resolve_src2(src)
    # pyrefly: ignore [no-matching-overload]
    return _libspdl_nvjpeg.decode_image_nvjpeg(
        data,  # pyre-ignore[6]
        device_config=device_config,
        scale_width=scale_width,
        scale_height=scale_height,
        pix_fmt=pix_fmt,
    )


_THREAD_LOCAL = threading.local()


def _get_decoder() -> "NvDecDecoder":
    if getattr(_THREAD_LOCAL, "_decoder", None) is None:
        _THREAD_LOCAL._decoder = _nvdec_decoder.NvDecDecoder()
    return _THREAD_LOCAL._decoder


def _del_cached_decoder() -> None:
    if hasattr(_THREAD_LOCAL, "_decoder"):
        delattr(_THREAD_LOCAL, "_decoder")


def nvdec_decoder(
    cuda_config: "CUDAConfig",
    codec: "VideoCodec",
    *,
    use_cache: bool = True,
    crop_left: int = 0,
    crop_top: int = 0,
    crop_right: int = 0,
    crop_bottom: int = 0,
    scale_width: int = -1,
    scale_height: int = -1,
    odd_size: str = "crop",
) -> "NvDecDecoder":
    """Instantiate an :py:class:`NvDecDecoder` object.

    Args:
        cuda_config: The device configuration. Specifies the GPU of which
            video decoder chip is used, the CUDA memory allocator and
            CUDA stream used to fetch the result from the decoder engine.
            If not provided, the decoder will not be initialized.

        codec: The information of the source video.
            If not provided, the decoder will not be initialized.

        use_cache: If ``True`` (default), the decoder instance cached in thread
            local storage is used. Otherwise a new decoder instance is created.
            Note: If crop parameters are provided, the decoder will always be
            recreated regardless of this flag.

        crop_left, crop_top, crop_right, crop_bottom (int):
            *Optional:* Crop the given number of pixels from each side.

        scale_width, scale_height (int): *Optional:* Resize the frame.
            Resizing is applied after cropping.

        odd_size (str): *Optional:* What to do when the size after cropping,
            without resizing, is odd. See :py:meth:`NvDecDecoder.init_decoder`.

            .. versionadded:: 0.10.0

    .. versionchanged:: 0.2.0

       The ``cuda_config`` and ``codec`` arguments are now required.
       The ``decoder.init()`` method was renamed to
       ``decoder.init_decoder()``, and it is called by this function,
       so it is no necessary to call it explicitly.

    .. versionchanged:: 0.1.7

        Calling ``nvdec_decoder()`` without ``cuda_config`` and ``codec`` is
        deprecated. Pass these parameters directly to initialize the decoder.
        The old pattern of calling ``decoder.init()`` after ``nvdec_decoder()``
        will be removed in a future version.
    """
    log_api_usage_once("spdl.io.NvDecDecoder")

    # Force recreation if crop is provided, regardless of use_cache
    crop_params = (crop_left, crop_top, crop_right, crop_bottom)
    if any(param != 0 for param in crop_params):
        use_cache = False

    if use_cache:
        decoder = _get_decoder()
        decoder._reset()
    else:
        _del_cached_decoder()
        decoder = _get_decoder()

    decoder.init_decoder(
        cuda_config,
        codec,
        crop_left=crop_left,
        crop_top=crop_top,
        crop_right=crop_right,
        crop_bottom=crop_bottom,
        scale_width=scale_width,
        scale_height=scale_height,
        odd_size=odd_size,
    )

    return decoder


################################################################################
# Frame conversion
################################################################################


def _resolve_storage(storage: "CPUStorage | memoryview | None") -> "CPUStorage | None":
    """The ``CPUStorage`` of a ``storage`` argument (see ``_as_storage``). A
    traced value (the argument of a fused function) is returned as is."""
    if _fuse._is_symbol(storage):
        # The traced value stands for the storage that the fused program
        # receives at run time.
        return cast("CPUStorage", storage)
    return _as_storage(storage)


def _check_storage_size(storage: "CPUStorage | None", needed: int) -> None:
    """Raise the error of a too small storage, before decoding."""
    if storage is not None and not _fuse._is_symbol(storage) and storage.size < needed:
        raise ValueError(
            f"storage is too small: the output needs {needed} bytes, "
            f"but storage has {storage.size} bytes"
        )


def convert_frames(
    frames: "AudioFrames | VideoFrames | ImageFrames | Sequence[AudioFrames] | Sequence[VideoFrames] | Sequence[ImageFrames]",
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer":
    """Convert the decoded frames to buffer.

    Args:
        frames: Frames objects.
        storage: *Optional:* The memory of the buffer: a storage object (see
            :py:func:`spdl.io.cpu_storage`), or a writable, C-contiguous
            ``memoryview`` of memory that the caller owns (for example,
            ``memoryview(array[i])`` for a slot of a NumPy array). The
            buffer starts at the first byte of the storage, with the layout
            below. If the storage is larger than the buffer, the buffer views
            only the bytes that it uses, and the other bytes of the storage
            do not change. A storage that is smaller than the buffer raises
            ``ValueError``. The buffer keeps the memory valid while it
            exists. A later call with the same storage overwrites it.

    Returns:
        A Buffer object.
            The shape of the buffer object is

            - ``AudioFrames`` -> ``[C, H]`` or ``[N, C]``.
            - ``VideoFrames`` -> ``[N, C, H, W]`` or ``[N, H, W, C]``.
            - ``ImageFrames`` -> ``[C, H, W]``.
            - ``list[AudioFrames]`` -> ``[B, C, H]`` or ``[B, N, C]``.
            - ``list[VideoFrames]`` -> ``[B, N, C, H, W]`` or ``[B, N, H, W, C]``.
            - ``list[ImageFrames]`` -> ``[B, C, H, W]``.

            where

            - ``B``: batch
            - ``C``: channel (color channel or audio channel)
            - ``N``: frames
            - ``W``: width
            - ``H``: height

            Frames in ``yuv420p``, ``yuv422p`` or ``nv12`` format (or their
            ``yuvj`` versions) have one channel. It holds the planes one after
            another, in rows of width ``W``. Zeros fill the last row.

    .. versionchanged:: 0.10.0
       A ``storage`` that is too small raises ``ValueError`` (was
       ``RuntimeError``).

       ``storage`` also takes a writable ``memoryview``.

       Frames in ``yuv420p``, ``yuv422p`` or ``nv12`` format (or their
       ``yuvj`` versions) of an odd width, and 4:2:0 frames of an odd height,
       are converted. They raised ``RuntimeError``.
    """
    frames_ = _fuse._unwrap_frames(frames)
    if _fuse._is_traced(frames_):
        return _fuse._record_convert(frames_, storage)
    storage_ = _resolve_storage(storage)
    return _libspdl.convert_frames(frames_, storage=storage_)  # type: ignore[arg-type]


def convert_array(
    vals: "NDArray[np.int64]", storage: "CPUStorage | memoryview | None" = None
) -> "CPUBuffer":
    """Convert the given array to buffer.

    This function is intended to be used when sending class labels (which is
    generated from list of integer) to GPU while overlapping the transfer with
    kernel execution. See :py:func:`spdl.io.cpu_storage` for the detail.

    Args:
        vals: NumPy array with int64 dtype..
        storage: *Optional:* The memory of the buffer: a storage object (see
            :py:func:`spdl.io.cpu_storage`) or a writable, C-contiguous
            ``memoryview``. The buffer starts at the first byte of the
            storage. If the storage is larger than the buffer, the buffer
            views only the bytes that it uses, and the other bytes of the
            storage do not change. A storage that is smaller than the buffer
            raises ``ValueError``. See :py:func:`convert_frames`.

    Returns:
        A Buffer object.

    .. versionchanged:: 0.10.0
       A ``storage`` that is too small raises ``ValueError`` (was
       ``RuntimeError``).

       ``storage`` also takes a writable ``memoryview``.
    """
    # pyrefly: ignore [bad-argument-type]
    return _libspdl.convert_array(vals, storage=_resolve_storage(storage))


def create_reference_audio_frame(
    array: "NDArray | Tensor", sample_fmt: str, sample_rate: int, pts: int
) -> "AudioFrames":
    """Create an AudioFrame object which refers to the given array/tensor.

    This function should be used when the media data processed in Python should
    be further processed by filter graph, and/or encoded.

    .. note::

       The resulting frame object references the memory region owned by the input
       array and keeps a reference to the original array to prevent it from being
       garbage collected. The original data will remain alive as long as the frame
       object is alive.

    Args:
        array: 2D array or tensor.
            The dtype and channel layout must match what is provided to
            ``sample_fmt``.

        sample_fmt: The format of sample. The valid values and corresponding data type is as follow.

            - ``"u8"``, ``"u8p"`` : 8-bit unsigned integer.
            - ``"s16"``, ``"s16p"`` : 16-bit signed integer.
            - ``"s32"``, ``"s32p"`` : 32-bit signed integer.
            - ``"s64"``, ``"s64p"`` : 64-bit signed integer.
            - ``"flt"``, ``"fltp"`` : 32-bit floating-point.
            - ``"dbl"``, ``"dblp"`` : 64-bit floating-point.

            The suffix ``"p"`` means planar format (channel-first), the input array is
            interpreted as ``(num_channels, num_frames)``.
            Otherwise it is interpreted as packed format (channel-last), i.e.
            ``(num_frames, num_channels)``.

        sample_rate: The sample rate of the audio

        pts: The time of the first sample, in the discrete time unit of sample rate.
            Usually it is the number of samples previously processed.

    Returns:
       Frames object that references the memory region of the input data.
    """
    frame = _libspdl.create_reference_audio_frame(
        # The native binding accepts the documented array/tensor interface.
        array=array,  # type: ignore[arg-type]
        sample_fmt=sample_fmt,
        sample_rate=sample_rate,
        pts=pts,
    )
    frame._array_ref = array  # type: ignore[attr-defined]
    return frame


def create_reference_video_frame(
    array: "NDArray | Tensor", pix_fmt: str, frame_rate: tuple[int, int], pts: int
) -> "VideoFrames":
    """Create an VideoFrame object which refers to the given array/tensor.

    This function should be used when the media data processed in Python should
    be further processed by filter graph, and/or encoded.

    .. note::

       The resulting frame object references the memory region owned by the input
       array and keeps a reference to the original array to prevent it from being
       garbage collected. The original data will remain alive as long as the frame
       object is alive.

    Args:
        array: 3D or 4D array or tensor.
            The dtype and channel layout must match what is provided to
            ``sample_fmt``.

        pix_fmt: The image format. The valid values and corresponding shape is as follow.

            - ``"rgb24"``, ``"bgr24"``: Interleaved RGB/BGR in shape of ``(N, H, W, C==3)``.
            - ``"gray8"``, ``"gray16"``: Grayscale image of 8bit unsigned integer or
              16 bit signed integer in shape of ``(N, H, W)``.
            - ``"yuv444p"``: Planar YUV format in shape of ``(N, C==3, H, W)``.

        frame_rate: The frame rate of the video expressed asfraction.
            ``(numerator, denominator)``.

        pts: The time of the first video frame, in the discrete time unit of frame rate.
            Usually it is the number of frames previously processed.

    Returns:
       Frames object that references the memory region of the input data.
    """
    frame = _libspdl.create_reference_video_frame(
        array=array,  # type: ignore[arg-type]
        pix_fmt=pix_fmt,
        frame_rate=frame_rate,
        pts=pts,
    )
    frame._array_ref = array  # type: ignore[attr-defined]
    return frame


################################################################################
# Device data transfer
################################################################################
def transfer_buffer(
    buffer: "CPUBuffer | NDArray | Tensor",
    *,
    device_config: "CUDAConfig",
) -> "CUDABuffer":
    """Move the given CPU buffer to CUDA device.

    Args:
        buffer: Source data.
        device_config: Target CUDA device configuration.

    Returns:
        Buffer data on the target GPU device.
    """
    buffer = _fuse._unwrap_materialized(buffer)
    if (
        _fuse._is_symbol(buffer)
        and (factory := getattr(_libspdl_cuda, "_fused_transfer_buffer", None))
        is not None
    ):
        return _fuse._record_cuda(
            buffer,
            factory(device_config),
            "buffer",
            consume="transfer to CUDA",
        )
    buffer = _fuse._actual(buffer, unrecorded=True)
    return _libspdl_cuda.transfer_buffer(buffer, device_config=device_config)  # type: ignore[arg-type]


def transfer_buffer_cpu(buffer: "CUDABuffer | Tensor") -> "CPUBuffer":
    """Move the given CUDA buffer to CPU.

    Args:
        buffer: Source data

    Returns:
        Buffer data on CPU.
    """
    return _libspdl_cuda.transfer_buffer_cpu(buffer)  # type: ignore[arg-type]


################################################################################
# Color conversion
################################################################################
# The H.273 matrix codes of the deprecated ``coeff`` argument. Unspecified
# (2) and reserved (3) keep their previous meaning, BT.709.
_COEFF_MATRIX: dict[int, str] = {
    1: "bt709",
    2: "bt709",
    3: "bt709",
    5: "bt601",
    6: "bt601",
    9: "bt2020",
    10: "bt2020",
}


def _nv12_convert(
    buffers: "CUDABuffer",
    device_config: "CUDAConfig",
    bgr: bool,
    coeff: int | None,
    color_matrix: str | None,
    color_range: str | None,
    sync: bool,
) -> "CUDABuffer":
    if coeff is not None:
        warnings.warn(
            "`coeff` is deprecated. Use `color_matrix` instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        if color_matrix is not None or color_range is not None:
            raise ValueError(
                "`coeff` cannot be combined with `color_matrix` or `color_range`."
            )
        if coeff not in _COEFF_MATRIX:
            raise ValueError(
                f"`coeff={coeff}` is not supported. Use `color_matrix` "
                '("bt601", "bt709" or "bt2020").'
            )
        color_matrix = _COEFF_MATRIX[coeff]
    color_matrix = color_matrix or "bt709"
    color_range = color_range or "limited"
    buffers = _fuse._unwrap_materialized(buffers)
    if (
        _fuse._is_symbol(buffers)
        and (factory := getattr(_libspdl_cuda, "_fused_nv12_convert", None)) is not None
    ):
        return _fuse._record_cuda(
            buffers,
            factory(device_config, bgr, color_matrix, color_range, sync),
            "cuda_buffer",
        )
    convert = (
        _libspdl_cuda.nv12_to_planar_bgr if bgr else _libspdl_cuda.nv12_to_planar_rgb
    )
    return convert(
        _fuse._actual(buffers, unrecorded=True),
        device_config=device_config,
        color_matrix=color_matrix,
        color_range=color_range,
        sync=sync,
    )


def nv12_to_rgb(
    buffers: "CUDABuffer",
    *,
    device_config: "CUDAConfig",
    color_matrix: str | None = None,
    color_range: str | None = None,
    coeff: int | None = None,
    sync: bool = False,
) -> "CUDABuffer":
    """Given a batched CUDA buffer of NV12 images, convert them to (planar) RGB.

    The pixel values are converted with the following formula, where
    ``Y0`` is 16 for limited range and 0 for full range;

    .. code-block::

       ┌ R ┐   ┌     ┐   ┌ Y - Y0  ┐
       │ G │ = │  M  │ * │ U - 128 │
       └ B ┘   └     ┘   └ V - 128 ┘

    The buffers carry no color tags, so the matrix ``M`` and the range are
    given: BT.709 limited range by default. Only the matrix and the range are
    applied: HDR transfer functions (PQ, HLG) are not, and there is no tone
    mapping. To follow a video's tags, decode it to RGB directly, e.g. with
    :py:meth:`CudaVideoDecoders.decode`.

    Args:
        buffers: A batched buffer with shape ``[num_frames, H*1.5, W]`` where H*1.5
            accounts for NV12 format.
        device_config: Specifies the target CUDA device, and stream to use.
        color_matrix: ``"bt601"``, ``"bt709"`` (``None``, the default) or
            ``"bt2020"`` (non-constant luminance).

            .. versionadded:: 0.10.0

        color_range: ``"limited"`` (``None``, the default; 16-235) or
            ``"full"`` (0-255).

            .. versionadded:: 0.10.0

        coeff: *Deprecated:* use ``color_matrix``. The H.273 code of the
            matrix: ``1``, ``2`` and ``3`` (BT.709, as before), ``5`` and
            ``6`` (BT.601), ``9`` and ``10`` (BT.2020), with limited range.
            Other values, or giving ``color_matrix`` or ``color_range`` too,
            raise ``ValueError``. Warns with ``DeprecationWarning``.

            .. deprecated:: 0.10.0
               Use ``color_matrix`` and ``color_range`` instead.

        sync: If True, the function waits for the completion after launching the kernel.

    Returns:
        A CUDA buffer object with the shape ``(num_frames, 3, height, width)``.

    .. versionchanged:: 0.10.0
       The chroma of the conversion was scaled slightly too much, so the
       output of saturated colors changes slightly. ``coeff`` values other
       than ``1``, ``2``, ``3``, ``5``, ``6``, ``9`` and ``10`` raise
       ``ValueError``.
    """
    return _nv12_convert(
        buffers, device_config, False, coeff, color_matrix, color_range, sync
    )


def nv12_to_bgr(
    buffers: "CUDABuffer",
    *,
    device_config: "CUDAConfig",
    color_matrix: str | None = None,
    color_range: str | None = None,
    coeff: int | None = None,
    sync: bool = False,
) -> "CUDABuffer":
    """Same as :py:func:`nv12_to_rgb`, but the order of the color channel is BGR.

    .. versionadded:: 0.10.0
       The ``color_matrix`` and ``color_range`` arguments.

    .. deprecated:: 0.10.0
       The ``coeff`` argument. Use ``color_matrix`` and ``color_range``
       instead.

    .. versionchanged:: 0.10.0
       The output changes in the same way as the output of
       :py:func:`nv12_to_rgb`.
    """
    return _nv12_convert(
        buffers, device_config, True, coeff, color_matrix, color_range, sync
    )


################################################################################
# Encoding
################################################################################
class Muxer:
    """Multiplexer that convines multiple packet streams. e.g. create a video

    Args:
        dst: The destination such as file path, pipe, URL (such as RTMP, UDP).
        format: *Optional* Override the output format, or specify the output media device.
            This argument serves two different use cases.

            1) Override the output format.
               This is useful when writing raw data or in a format different from the extension.

            2) Specify the output device.
               This allows to output media streams to hardware devices,
               such as speaker and video screen.

            .. note::

               This option roughly corresponds to ``-f`` option of ``ffmpeg`` command.
               Please refer to the ffmpeg documentations for possible values.

               https://ffmpeg.org/ffmpeg-formats.html#Muxers

               For device access, the available values vary based on hardware (AV device) and
               software configuration (ffmpeg build).
               Please refer to the ffmpeg documentations for possible values.

               https://ffmpeg.org/ffmpeg-devices.html#Output-Devices
    """

    def __init__(self, dst: str | Path, /, *, format: str | None = None) -> None:
        self._muxer: "_libspdl.Muxer" = _libspdl.muxer(str(dst), format=format)
        self._open = False

    @overload
    def add_encode_stream(
        self,
        config: "AudioEncodeConfig",
        *,
        encoder: str | None = None,
        encoder_config: dict[str, str] | None = None,
    ) -> "AudioEncoder": ...

    @overload
    def add_encode_stream(
        self,
        config: "VideoEncodeConfig",
        *,
        encoder: str | None = None,
        encoder_config: dict[str, str] | None = None,
    ) -> "VideoEncoder": ...

    def add_encode_stream(
        self,
        config: "AudioEncodeConfig | VideoEncodeConfig",
        *,
        encoder: str | None = None,
        encoder_config: dict[str, str] | None = None,
    ) -> "AudioEncoder | VideoEncoder":
        """Add an output stream with encoding.

        Use this method when you want to create a media from tensor/array.

        Args:
            config: Encoding (codec) configuration.
                See the corresponding factory functions for the detail.
                (:py:func:`audio_encode_config` and :py:func:`video_encode_config`)
            encoder: Specify or override the encoder to use.
                Use `ffmpeg -encoders` to list the available encoders.
            encoder_config: Encoder-specific options.
                Use `ffmpeg -h encoder=<ENCODER>` to list the available options.

        Returns:
            Encoder object which can be used to encode frames object into packets
                object.
        """
        return self._muxer.add_encode_stream(
            config=config,  # pyre-ignore[6]
            encoder=encoder,
            encoder_config=encoder_config,
        )

    @overload
    def add_remux_stream(self, codec: "AudioCodec") -> None: ...

    @overload
    def add_remux_stream(self, codec: "VideoCodec") -> None: ...

    def add_remux_stream(self, codec: "AudioCodec | VideoCodec") -> None:
        """Add an output stream without encoding.

        Use this method when you want to pass demuxed packets to output stream
        without decoding.

        Args:
            codec: Codec parameters from the source.

        .. admonition:: Example

           .. code-block::

              demuxer = spdl.io.Demuxer("source_video.mp4")

              muxer = spdl.io.Muxer("stripped_audio.aac")
              muxer.add_remux_stream(demuxer.audio_codec)

              with muxer.open():
                  index = demuxer.audio_stream_index
                  for packets in demuxer.streaming_demux(index, num_packets=5):
                      muxer.write(0, packets)
        """
        self._muxer.add_remux_stream(codec)  # pyre-ignore[6]

    def open(self, muxer_config: dict[str, str] | None = None) -> "Muxer":
        """Open the muxer (output file) for writing.

        Args:
            Options spefici to devices and muxers.


        .. admonition:: Example - Protocol option

           .. code-block::

              muxer = spdl.io.Muxer("rtmp://localhost:1234/live/app", format="flv")
              muxer.add_encode_stream(...)
              # Passing protocol option `listen=1` makes Muxer act as RTMP server.
              with muxer.open(muxer_config={"listen": "1"}):
                  muxer.write(0, video_packet)

        .. admonition:: Example - Device option

           .. code-block::

              muxer = spdl.io.Muxer("-", format="sdl")
              muxer.add_encode_stream(...)
              # Open SDL video player with fullscreen
              with muxer.open(muxer_config={"window_fullscreen": "1"}):
                  muxer.write(0, video_packet)

        """
        self._muxer.open(muxer_config)
        self._open = True
        return self

    def write(self, stream_index: int, packets: "AudioPackets | VideoPackets") -> None:
        """Write packets to muxer.

        Args:
            stream_index: The stream to write to.
            packets: Audio/video data.
        """
        self._muxer.write(stream_index, packets)  # pyre-ignore[6]

    def flush(self) -> None:
        """Notify the muxer that all the streams are written.

        This is automatically called when using `Muxer` as context manager.
        """
        self._muxer.flush()

    def close(self) -> None:
        """Close the resource.

        This is automatically called when using `Muxer` as context manager.
        """
        self._muxer.close()

    def __enter__(self) -> "Muxer":
        """Context manager to automatically clean up the resources.

        .. admobition::

           muxer = spdl.io.Muxer("foo.mp4")

           # ... configure the output stream

           with muxer.open():

                # ... write data
        """
        return self

    def __exit__(self, *_: object) -> None:
        """Flush the internally buffered packets and close the open resource.

        .. seealso::

           - :py:meth:`~Muxer.__enter__`

        """
        self.flush()
        self.close()
