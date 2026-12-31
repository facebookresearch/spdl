# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bulk video decoding with the NVDEC engines of a CUDA device."""

from __future__ import annotations

__all__ = [
    "CudaVideoDecoders",
    "cuda_video_decoders",
]

import asyncio
import atexit
import logging
import threading
import weakref
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator, Sequence
from typing import Any, Literal, TYPE_CHECKING

from spdl._internal import log_api_usage_once

from ._async_decoders import _EventLoops, _NativeFuture
from ._sampling import _resolve_sampling, SamplingConfig
from .lib import _libspdl_cuda

if TYPE_CHECKING:
    from ._sampling import IndexLike
    from .lib._libspdl_cuda import CUDABuffer, CUDAConfig
    from .lib._spdl_core import DecodersStats, VideoCodec, VideoPackets


PixFmt = Literal["nv12", "rgb", "bgr"]
OddSize = Literal["crop", "error"]
ColorMatrix = Literal["auto", "bt601", "bt709", "bt2020"]
ColorRange = Literal["auto", "limited", "full"]

_LG: logging.Logger = logging.getLogger(__name__)

# Seconds the interpreter waits at exit for background teardowns.
_EXIT_TIMEOUT = 60.0

_atexit_lock = threading.Lock()
_atexit_registered = False
_live: weakref.WeakSet[CudaVideoDecoders] = weakref.WeakSet()


def _wait_background_shutdowns() -> None:
    """Shut down the decoders still alive, then wait for every background
    teardown, before the interpreter finalizes, so that none of them is still
    releasing decoders or output buffers at process exit. (Decoders destroyed
    later, while modules are cleared, would start a teardown nothing waits
    for.)"""
    with _atexit_lock:
        live = list(_live)
    for decoders in live:
        decoders.shutdown(wait=False)
    if not _libspdl_cuda._wait_background_shutdowns(  # type: ignore[attr-defined]
        _EXIT_TIMEOUT
    ):
        _LG.warning(
            "CudaVideoDecoders: background teardown still running after %.0f seconds "
            "at exit.",
            _EXIT_TIMEOUT,
        )


def _register(decoders: CudaVideoDecoders) -> None:
    global _atexit_registered
    with _atexit_lock:
        _live.add(decoders)
        if not _atexit_registered:
            atexit.register(_wait_background_shutdowns)
            _atexit_registered = True


def _options(
    pix_fmt: str,
    frame_indices: Sequence[int] | None,
    crop: tuple[int, int, int, int],
    scale_width: int,
    scale_height: int,
    odd_size: str,
    color_matrix: str = "auto",
    color_range: str = "auto",
) -> Any:
    """The native per-clip options. Raises ``ValueError`` for invalid ones the
    native side cannot represent."""
    if frame_indices is not None and len(frame_indices) == 0:
        raise ValueError("`frame_indices` must not be empty. Pass `None` for all.")
    return _libspdl_cuda._CudaDecodeOptions(  # type: ignore[attr-defined]
        pix_fmt,
        [] if frame_indices is None else list(frame_indices),
        crop,
        scale_width,
        scale_height,
        odd_size,
        color_matrix,
        color_range,
    )


def _stream_options(
    pix_fmt: str,
    crop: tuple[int, int, int, int],
    scale_width: int,
    scale_height: int,
    max_frames: int | None,
    odd_size: str = "crop",
    color_matrix: str = "auto",
    color_range: str = "auto",
) -> Any:
    """The native options of a stream."""
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"`max_frames` must be positive or None. Found: {max_frames}")
    return _libspdl_cuda._CudaStreamOptions(  # type: ignore[attr-defined]
        pix_fmt,
        crop,
        scale_width,
        scale_height,
        max_frames or 0,
        odd_size,
        color_matrix,
        color_range,
    )


def _retrieve(future: asyncio.Future[Any]) -> None:
    if not future.cancelled():
        future.exception()


def _check_in_flight(chunks_in_flight: int) -> None:
    if chunks_in_flight <= 0:
        raise ValueError(
            f"`chunks_in_flight` must be positive. Found: {chunks_in_flight}"
        )


_END = object()


async def _aiter(packets: AsyncIterable[Any] | Iterable[Any]) -> AsyncIterator[Any]:
    if isinstance(packets, AsyncIterable):
        async for item in packets:
            yield item
        return
    # Reading the next item (e.g. demuxing) can block, so it runs in a thread,
    # not on the event loop.
    it = iter(packets)
    while (item := await asyncio.to_thread(next, it, _END)) is not _END:
        yield item


class CudaVideoDecoders:
    """CudaVideoDecoders()

    Interface to the NVDEC hardware video decoders of one CUDA device.

    Decoding is its main feature: clips are decoded concurrently, as fast as
    the device allows, whether they come from many threads calling
    :py:meth:`decode` or from one thread keeping many clips in flight with
    :py:meth:`decode_future` or :py:meth:`decode_async`. Create one with
    :py:func:`cuda_video_decoders`, and use one object per GPU, shared by threads and
    event loops.

    .. code-block:: text

        decode() / decode_future() / decode_async()
        from any number of threads or event loops
                      |
                      v
    +---------------------------------------------------------------+
    | CudaVideoDecoders (one per CUDA device)                       |
    |                                                               |
    | Clip queue      [clip] [clip] [clip] ...                      |
    |                   |                                           |
    |                   v                                           |
    | Thread pool     [lane 1] [lane 2] ... [lane L]                |
    |                   |   ^                                       |
    |             lease |   | return                                |
    |                   v   |                                       |
    | Decoder pool    [decoder] [decoder] [decoder] ...             |
    |                   |   |                                       |
    |          pictures |   | evict                                 |
    |                   |   v                                       |
    |                   |  Destroyer thread                         |
    | - - - - - - - - - | - - - - - - - - - - - - - - - - - - - - - |
    |                   v                                           |
    | NVDEC engines   [engine 1] [engine 2] ... [engine E]          |
    +---------------------------------------------------------------+
                      | frames, copied by the lanes
                      v
        CUDABuffer (on the GPU, one buffer per clip)

    - **Clip queue**: the decoding methods only append a clip to this FIFO
      queue, after allocating its output buffer on the calling thread.
      :py:meth:`decode` then waits for the clip with the GIL released.
    - **Thread pool**: a fixed pool of ``L`` worker threads, called lanes
      (``num_lanes``, by default ``6 x E``). Each lane takes the next clip from
      the queue and decodes it: it parses the bitstream (with one parser per
      codec, kept across clips), leases a decoder, submits the pictures and
      copies the frames into the output. So up to ``L`` clips are decoded
      concurrently, however many threads call the decoding methods. By
      default, how many of them run at once depends on the picture size (see
      ``num_lanes`` of :py:func:`cuda_video_decoders`). The lanes never take
      the GIL.
    - **Decoder pool**: the NVDEC decoders, shared by all lanes. A decoder can
      decode any stream of its codec, chroma format and bit depth up to the
      size it was created for, and reconfiguring it for another size takes
      microseconds, while creating one takes tens of milliseconds. For each
      clip, a lane leases the smallest idle decoder that fits the stream and
      reconfigures it, or, if none fits, creates one at the smallest of the
      ``size_buckets`` covering the stream. It returns the decoder to the pool
      when the clip is done, ready for any lane. The pool grows only when no
      idle decoder fits, so clips of similar codecs and sizes share a few
      decoders.
    - **Destroyer thread**: destroying a decoder takes hundreds of
      milliseconds. When the estimated memory of the idle decoders exceeds
      ``max_memory_bytes``, the least recently used ones are evicted and
      destroyed on this thread, so no lane waits for it. Without
      ``max_memory_bytes`` (the default), the pool keeps its decoders until
      :py:meth:`shutdown`.
    - **NVDEC engines**: the ``E`` hardware decode engines of the GPU, shared
      with other processes. Lanes are not bound to engines: the driver
      spreads the pictures of all decoders over all engines. One decoder
      leaves its engine idle between pictures, longer for small pictures,
      which decode fast, hence several lanes per engine by default.

    The device side is initialized when the object is entered as a context
    manager, or at the first decoding call otherwise.

    .. admonition:: Threads used

       ``num_lanes`` worker threads (by default, six times the number of
       NVDEC engines of the device) and one thread that destroys evicted
       decoders. A busy worker uses about 0.1 CPU core, mostly for bitstream
       parsing. The worker threads never take the GIL.

    .. admonition:: Compared with :py:class:`NvDecDecoder`

       With warm decoders, both decode at the same speed for the same number
       of decoder threads (lanes here, Python threads there). This class is
       easier to use: one object manages the threads and decoders for the
       whole GPU, creates far fewer decoders when clips vary, and destroys
       evicted decoders off the decoding path. The outputs of queued clips
       are allocated at submission, so bound the clips in flight to bound
       memory. See :ref:`cuda-decoders-vs-nvdec-decoder`.

    .. seealso::

       :ref:`example-benchmark-video-training`: end-to-end training throughput
       with these decoders, and where to place them.

    .. versionadded:: 0.10.0
    """

    def __init__(self, native: Any) -> None:
        self._native = native
        # Completes the futures of clips (a buffer) and of stream chunks (a list
        # of buffers); future IDs are unique across both.
        self._loops: _EventLoops[Any] = _EventLoops(
            _libspdl_cuda._CompletionQueue  # type: ignore[attr-defined]
        )
        _register(self)

    def __enter__(self) -> CudaVideoDecoders:
        self._native.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown(wait=True)

    def decode(
        self,
        packets: VideoPackets,
        *,
        pix_fmt: PixFmt = "nv12",
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> CUDABuffer:
        """Decode one clip and wait for it.

        The calling thread waits with the GIL released, and no Python future
        is created. The output is allocated by the calling thread with the
        allocator of the CUDA config. Call it from as many threads as needed:
        the clips are queued and decoded by the worker threads.

        Args:
            packets: Video packets of one clip. The packets are consumed. H.264
                and HEVC packets must be in Annex B format, which
                :py:func:`demux_video` produces with ``bsf="h264_mp4toannexb"``
                or ``bsf="hevc_mp4toannexb"``. Frames outside of the time
                window of the packets are dropped.
            pix_fmt: Pixel format of the output.

                - ``"nv12"``: ``uint8`` ``[num_frames, height * 3 // 2, width]``.
                  The samples of 10-bit 4:2:0 streams are rounded to 8 bits.
                  NVDEC converts 12-bit streams to 8 bits.
                - ``"rgb"``, ``"bgr"``: planar ``uint8``
                  ``[num_frames, 3, height, width]``, converted directly from
                  the decoder output with ``color_matrix`` and
                  ``color_range``, as SPDL's CPU decoding converts them by
                  default (``chroma_upsampling="bilinear"`` of
                  :py:func:`decode_config`: the chroma interpolated at the
                  stream's chroma location), so the output is the same as
                  the CPU's. 10-bit 4:2:0 streams are converted from their
                  10-bit samples.

                4:4:4 streams keep the full chroma in RGB and BGR. In NV12,
                each chroma sample is the mean of a 2x2 block.

                The format is chosen per clip; the decoders are shared by all
                formats.
            crop_left, crop_top, crop_right, crop_bottom: Pixels removed from
                each side of the frame by the decoder, before scaling.
            scale_width, scale_height: Size of the output frames, after
                cropping, resized by the decoder. Must be even. ``-1`` keeps
                the cropped size. The output shapes of ``pix_fmt`` use this
                size.

                Crop and scale are chosen per clip, like ``pix_fmt``, and
                match those of :py:func:`decode_packets_nvdec`.
            odd_size: What to do when the output size after cropping, without
                scaling, is odd, which NV12 (and the RGB converted from it)
                cannot represent.

                - ``"crop"``: Drop the last column or row, so the size is
                  even. A warning is logged the first time.
                - ``"error"``: Raise ``ValueError``.

                An explicit odd ``scale_width`` or ``scale_height`` always
                raises. (Before this option, odd sizes were output with a
                corrupted last row and column.)
            color_matrix: The matrix of the RGB/BGR conversion: ``"bt601"``,
                ``"bt709"`` or ``"bt2020"`` (non-constant luminance).
                ``"auto"`` follows the stream's tags: the container's, else
                the bitstream's. An untagged stream uses BT.601, like FFmpeg
                (and so SPDL's CPU decoding), and other matrices (e.g. FCC or
                YCgCo) use BT.601 with a warning logged once.
            color_range: The range of the YUV samples: ``"limited"`` (16-235)
                or ``"full"`` (0-255). ``"auto"`` follows the stream's tags,
                and is limited when untagged.

                Only the matrix and the range are applied: HDR transfer
                functions (PQ, HLG) are not, and there is no tone mapping.
                (Before these options, the conversion always used BT.709
                limited range, with chroma scaled slightly too much.)

        Returns:
            The decoded frames. ``buffer.metadata``
            (:py:class:`FramesMetadata`) holds the presentation timestamp of
            each frame.

        Raises:
            NvDecUnsupportedStreamError: The GPU does not support the stream.
            ValueError: The packets are not in Annex B format, the crop is
                negative or leaves no pixels, the scale is not positive and
                even, ``odd_size="error"`` and the cropped size is odd, or
                ``color_matrix`` or ``color_range`` is not one of the values
                above.
            RuntimeError: Decoding failed.

        The frames are ordered on the stream of the CUDA config on the device:
        no host synchronization is needed. If that stream is the per-thread
        default stream (the default of :py:func:`cuda_config`), it is the one of
        the thread that receives the result.

        .. versionchanged:: 0.11.0
           RGB and BGR interpolate the chroma of 4:2:0 streams bilinearly at
           the stream's chroma location, as the CPU decoding does by default
           (8-bit streams took the nearest chroma sample, and 10-bit streams
           interpolated only the chroma rows). The conversion of 8-bit
           streams uses the fixed-point arithmetic of the CPU decoding (it
           used floating point), so the output is the same as the CPU's.
        """
        options = _options(
            pix_fmt,
            None,
            (crop_left, crop_top, crop_right, crop_bottom),
            scale_width,
            scale_height,
            odd_size,
            color_matrix,
            color_range,
        )
        return self._native.decode(packets, options)

    def decode_future(
        self,
        packets: VideoPackets,
        *,
        pix_fmt: PixFmt = "nv12",
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> _NativeFuture[CUDABuffer]:
        """Like :py:meth:`decode`, but return a future without waiting.

        The queue is unbounded, so bound the clips in flight on the caller side
        (e.g. with the concurrency of a pipeline stage).

        Args:
            packets: See :py:meth:`decode`.
            pix_fmt: See :py:meth:`decode`.
            crop_left, crop_top, crop_right, crop_bottom: See :py:meth:`decode`.
            scale_width, scale_height: See :py:meth:`decode`.
            odd_size, color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            The future of the clip. It implements
            :py:meth:`~concurrent.futures.Future.result`,
            :py:meth:`~concurrent.futures.Future.exception` and
            :py:meth:`~concurrent.futures.Future.done` of
            :py:class:`concurrent.futures.Future` (``result`` and ``exception``
            take a ``timeout`` and wait with the GIL released). The lanes
            complete it without taking the GIL. A clip that cannot be decoded
            fails only its own future. The result is ordered like that of
            :py:meth:`decode`.
        """
        options = _options(
            pix_fmt,
            None,
            (crop_left, crop_top, crop_right, crop_bottom),
            scale_width,
            scale_height,
            odd_size,
            color_matrix,
            color_range,
        )
        return self._native.decode_future(packets, options, None)

    def decode_async(
        self,
        packets: VideoPackets,
        *,
        pix_fmt: PixFmt = "nv12",
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> asyncio.Future[CUDABuffer]:
        """Like :py:meth:`decode`, but return an asyncio future.

        Must be called from a running event loop. The future is completed on
        that loop; the decoding threads only signal the loop (through a file
        descriptor, or a socket pair on Windows), and no thread waits per clip.

        Example:

            .. code-block:: python

               async def decode(packets):
                   return await decoders.decode_async(packets, pix_fmt="rgb")

        Args:
            packets: See :py:meth:`decode`.
            pix_fmt: See :py:meth:`decode`.
            crop_left, crop_top, crop_right, crop_bottom: See :py:meth:`decode`.
            scale_width, scale_height: See :py:meth:`decode`.
            odd_size, color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            An awaitable future of the decoded frames.
        """
        options = _options(
            pix_fmt,
            None,
            (crop_left, crop_top, crop_right, crop_bottom),
            scale_width,
            scale_height,
            odd_size,
            color_matrix,
            color_range,
        )
        return self._loops.submit(
            lambda queue: self._native.decode_future(packets, options, queue)
        )

    def sample_decode(
        self,
        packets: VideoPackets,
        *,
        sampling_config: "SamplingConfig | IndexLike",
        pix_fmt: PixFmt = "nv12",
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> CUDABuffer:
        """Decode the selected frames of one clip and wait for them.

        The GPU counterpart of :py:func:`sample_decode_video`, with the same
        selection: ``sampling_config`` gives all the frames
        (:py:class:`AllFrames`), the frames by index (:py:class:`IndexSampling`,
        or a plain list of indices), by time (:py:class:`TimestampSampling`)
        or as clips (:py:class:`ClipSampling`), on the frames of the video or
        on ticks at a ``frame_rate``, trimmed to ``start`` and ``end``.
        The output is the same as decoding all the frames with
        :py:meth:`decode` and selecting them, but only what the selected
        frames need is decoded. The packets are split
        at the keyframes that decoding can start from (H.264 and HEVC IDR
        pictures, VP9 and AV1 keyframes), and the parts with no selected frame
        are skipped. Within a part, decoding stops after the last selected
        frame. Of the frames before it, those that later frames refer to are
        decoded, and the other frames are not mapped, converted or copied. So
        decoding a few frames of a long video costs at most one group of
        pictures per frame (about half of one on average), and when a clip
        samples a few of its frames (e.g. 16 of 64 for training), this saves
        GPU work and CUDA calls.

        Args:
            packets: See :py:meth:`decode`.
            sampling_config: The frames to output (keyword only):
                :py:class:`AllFrames`, :py:class:`IndexSampling`,
                :py:class:`TimestampSampling`, :py:class:`ClipSampling`, or a
                sequence of frame indices (``[0, 30, 60]`` is
                ``IndexSampling([0, 30, 60])``). Each frame is decoded once; a
                frame output several times (a repeated index or time,
                overlapping clips, a tick rate above the frame rate) is
                copied.
            pix_fmt: See :py:meth:`decode`.
            crop_left, crop_top, crop_right, crop_bottom: See :py:meth:`decode`.
            scale_width, scale_height: See :py:meth:`decode`.
            odd_size, color_matrix, color_range: See :py:meth:`decode`.

        Example:
            .. code-block:: python

               # Frames 0, 30 and 60.
               buffer = decoders.sample_decode(packets, sampling_config=[0, 30, 60])
               # The frames displayed at 1.0 and 2.5 seconds.
               buffer = decoders.sample_decode(
                   packets, sampling_config=spdl.io.TimestampSampling([1.0, 2.5]))
               # 4 random clips of 8 frames, as [4, 8, 3, H, W].
               buffer = decoders.sample_decode(
                   packets,
                   sampling_config=spdl.io.ClipSampling(4, 8, seed=0),
                   pix_fmt="rgb",
               )
               frames = spdl.io.to_torch(buffer)
               clips = frames.reshape(4, 8, *frames.shape[1:])

        Returns:
            The selected frames, in the order of ``sampling_config``.
            ``buffer.metadata`` (:py:class:`FramesMetadata`) holds the
            presentation timestamp of each frame, in the same order.

        Raises:
            NvDecUnsupportedStreamError: The GPU does not support the stream.
            ValueError: The selection is invalid (an empty list, a non-finite
                time, a video too short for a clip), or the options are
                invalid (see :py:meth:`decode`).
            IndexError: An index is beyond the frames of the time window, or a
                time is before its first frame, or at or after the end of its
                last frame.
            RuntimeError: Decoding failed.

        .. versionadded:: 0.10.0
        """
        options = _options(
            pix_fmt,
            _resolve_sampling(packets, sampling_config),
            (crop_left, crop_top, crop_right, crop_bottom),
            scale_width,
            scale_height,
            odd_size,
            color_matrix,
            color_range,
        )
        return self._native.decode(packets, options)

    def sample_decode_future(
        self,
        packets: VideoPackets,
        *,
        sampling_config: "SamplingConfig | IndexLike",
        pix_fmt: PixFmt = "nv12",
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> _NativeFuture[CUDABuffer]:
        """Like :py:meth:`sample_decode`, but return a future without
        waiting, like :py:meth:`decode_future`.

        Args:
            packets, sampling_config, pix_fmt: See :py:meth:`sample_decode`.
            crop_left, crop_top, crop_right, crop_bottom: See :py:meth:`decode`.
            scale_width, scale_height: See :py:meth:`decode`.
            odd_size, color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            The future of the clip. See :py:meth:`decode_future`.

        .. versionadded:: 0.10.0
        """
        options = _options(
            pix_fmt,
            _resolve_sampling(packets, sampling_config),
            (crop_left, crop_top, crop_right, crop_bottom),
            scale_width,
            scale_height,
            odd_size,
            color_matrix,
            color_range,
        )
        return self._native.decode_future(packets, options, None)

    def sample_decode_async(
        self,
        packets: VideoPackets,
        *,
        sampling_config: "SamplingConfig | IndexLike",
        pix_fmt: PixFmt = "nv12",
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> asyncio.Future[CUDABuffer]:
        """Like :py:meth:`sample_decode`, but return an asyncio future, like
        :py:meth:`decode_async`.

        Args:
            packets, sampling_config, pix_fmt: See :py:meth:`sample_decode`.
            crop_left, crop_top, crop_right, crop_bottom: See :py:meth:`decode`.
            scale_width, scale_height: See :py:meth:`decode`.
            odd_size, color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            An awaitable future of the decoded frames.

        .. versionadded:: 0.10.0
        """
        options = _options(
            pix_fmt,
            _resolve_sampling(packets, sampling_config),
            (crop_left, crop_top, crop_right, crop_bottom),
            scale_width,
            scale_height,
            odd_size,
            color_matrix,
            color_range,
        )
        return self._loops.submit(
            lambda queue: self._native.decode_future(packets, options, queue)
        )

    def _streaming_decode(
        self,
        codec: VideoCodec,
        packets: Iterable[VideoPackets],
        *,
        pix_fmt: PixFmt = "nv12",
        max_frames: int | None = None,
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
        chunks_in_flight: int = 2,
    ) -> Iterator[CUDABuffer]:
        """Private. Decode the chunks of one stream in order, yielding buffers.

        Each item of ``packets`` is the next chunk (H.264 and HEVC in Annex B).
        One decoder is kept for the whole stream. Without ``max_frames``, each
        chunk yields one buffer with the frames it completed; with it, buffers
        of at most ``max_frames`` frames. Frames held back by the decoder come
        with a later chunk, the last ones after ``packets`` is exhausted, so a
        chunk can yield any number of frames, including none. Up to
        ``chunks_in_flight`` chunks are queued ahead.

        The first decoding error ends the stream (later chunks fail with it).
        Leaving early returns the decoder to the pool once the chunks in
        flight are decoded. Not public: the error policy of streaming is not
        settled.
        """
        _check_in_flight(chunks_in_flight)
        stream = self._native.open_stream(
            codec,
            _stream_options(
                pix_fmt,
                (crop_left, crop_top, crop_right, crop_bottom),
                scale_width,
                scale_height,
                max_frames,
                odd_size,
                color_matrix,
                color_range,
            ),
        )
        pending: deque[_NativeFuture[list[CUDABuffer]]] = deque()
        for chunk in packets:
            pending.append(stream.push(chunk, None))
            while pending and (pending[0].done() or len(pending) > chunks_in_flight):
                yield from pending.popleft().result()
        pending.append(stream.flush(None))
        while pending:
            yield from pending.popleft().result()

    async def _streaming_decode_async(
        self,
        codec: VideoCodec,
        packets: AsyncIterable[VideoPackets] | Iterable[VideoPackets],
        *,
        pix_fmt: PixFmt = "nv12",
        max_frames: int | None = None,
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: OddSize = "crop",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
        chunks_in_flight: int = 2,
    ) -> AsyncIterator[CUDABuffer]:
        """Private. :py:meth:`_streaming_decode` as an asynchronous generator.

        Chunks complete on the running event loop. The items of a plain
        iterable are read in a thread so that demuxing does not block the
        loop.
        """
        _check_in_flight(chunks_in_flight)
        stream = self._native.open_stream(
            codec,
            _stream_options(
                pix_fmt,
                (crop_left, crop_top, crop_right, crop_bottom),
                scale_width,
                scale_height,
                max_frames,
                odd_size,
                color_matrix,
                color_range,
            ),
        )
        pending: deque[asyncio.Future[list[CUDABuffer]]] = deque()
        source = _aiter(packets)
        # The next chunk is awaited together with the oldest chunk in flight,
        # so frames are yielded as soon as they are decoded, even while the
        # source waits (e.g. for the network).
        next_chunk: asyncio.Future[Any] = asyncio.ensure_future(anext(source))
        try:
            while True:
                if len(pending) > chunks_in_flight or (pending and pending[0].done()):
                    for buffer in await pending.popleft():
                        yield buffer
                    continue
                waiters: set[asyncio.Future[Any]] = {next_chunk}
                if pending:
                    waiters.add(pending[0])
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
                if not next_chunk.done():
                    continue
                try:
                    chunk = next_chunk.result()
                except StopAsyncIteration:
                    break
                pending.append(
                    self._loops.submit(lambda queue, c=chunk: stream.push(c, queue))
                )
                next_chunk = asyncio.ensure_future(anext(source))
            pending.append(self._loops.submit(lambda queue: stream.flush(queue)))
            while pending:
                for buffer in await pending.popleft():
                    yield buffer
        finally:
            # Left early: the stream returns its decoder once it is released.
            # Retrieve the errors of the source and of the chunks still in
            # flight, which follow the first one.
            next_chunk.cancel()
            for future in (next_chunk, *pending):
                future.add_done_callback(_retrieve)

    def supports(self, codec: VideoCodec) -> bool:
        """Return whether the GPU can decode the stream.

        Args:
            codec: The codec of the stream, e.g. ``packets.codec``.
        """
        return self._native.supports(codec)

    def stats(self) -> DecodersStats:
        """Return a snapshot of the counters for performance analysis.

        See :py:class:`DecodersStats` for what they mean and how to read them.
        """
        return self._native.stats()

    def shutdown(self, wait: bool = True) -> None:
        """Finish the queued clips, then release the decoders and threads.

        Args:
            wait: Wait for the teardown. Destroying a decoder takes about
                0.2 seconds. If ``False``, the teardown runs in the background,
                and the interpreter waits for it at exit (up to 60 seconds).
                Decoders still alive at exit are shut down the same way.

        Later submissions raise ``RuntimeError``.
        """
        self._native.shutdown(wait)
        self._loops.close(wait)


def cuda_video_decoders(
    device_config: CUDAConfig,
    *,
    frames_in_flight: int = 2,
    size_buckets: Sequence[tuple[int, int]] | None = None,
    max_memory_bytes: int | None = None,
    num_lanes: int | None = None,
) -> CudaVideoDecoders:
    """Create a :py:class:`CudaVideoDecoders` for bulk decoding on one GPU.

    Construction is cheap: nothing is allocated until the object is entered as
    a context manager or the first clip is decoded.

    Example:

        .. code-block:: python

           cfg = spdl.io.cuda_config(
               device_index=0,
               stream=torch.cuda.current_stream().cuda_stream,
               allocator=(
                   torch.cuda.caching_allocator_alloc,
                   torch.cuda.caching_allocator_delete,
               ),
           )
           with spdl.io.cuda_video_decoders(cfg) as decoders:
               packets = spdl.io.demux_video(src, bsf="h264_mp4toannexb")
               buffer = decoders.decode(packets, pix_fmt="rgb")
               frames = torch.from_dlpack(buffer)

    Args:
        device_config: The GPU, the consumer stream and the allocator. See
            :py:func:`cuda_config`. Outputs are allocated on, and ordered on,
            the stream.
        frames_in_flight: How many decoded frames may wait to be copied out
            while the engine keeps decoding. Higher values hide the wait for
            each frame's decoding; each costs one output surface per decoder
            (about 4 MB at 1080p).
        size_buckets: Sizes ``(width, height)`` new decoders are created at.
            A new decoder gets the smallest-area bucket covering the coded size
            of the stream (or the coded size, if no bucket does). Any decoder
            at least as large as a stream of the same codec, chroma format and
            bit depth decodes it after a reconfiguration that takes
            microseconds, so buckets only bound memory. Default:
            1280x720, 1920x1088 and 3840x2160, in both orientations.
        max_memory_bytes: Cap on the estimated GPU memory held by idle
            decoders. The least recently used idle decoders beyond it are
            destroyed in the background. ``None`` means no cap.
        num_lanes: Number of clips decoded concurrently, each on a worker
            thread with its own decoder. One decoder leaves its engine idle
            between pictures, longer for small pictures, which decode fast.
            So by default (``None``), the number of clips decoded at once
            depends on their size: up to 6 per NVDEC engine for pictures up to
            about 1366x768, 3 per engine for 1080p, and always at least 2 per
            engine (the earlier default). There are 6 worker threads per
            engine, and a clip starts only when the total size of the
            pictures being decoded allows it. So the extra decoders, and
            their GPU memory, are created only where they add throughput, and
            only when enough clips are in flight. An explicit value decodes
            exactly that many clips at once, whatever their size. Fewer lanes
            use less GPU memory (one decoder each).

            The outputs of the clips in flight usually take more memory than
            the decoders, so bound the clips in flight on the caller side.

    Returns:
        The decoders.

    .. versionadded:: 0.10.0

    .. versionchanged:: 0.11.0

       By default, the number of clips decoded at once depends on the picture
       size, up to 6 per engine. It was 2 per engine for all sizes.
    """
    log_api_usage_once("spdl.io.cuda_video_decoders")
    native = _libspdl_cuda._CudaVideoDecoders(  # type: ignore[attr-defined]
        device_config,
        frames_in_flight,
        list(size_buckets or []),
        max_memory_bytes,
        num_lanes,
    )
    return CudaVideoDecoders(native)


_shared_lock = threading.Lock()
_shared: dict[int, CudaVideoDecoders] = {}


def _shared_decoders(device_config: CUDAConfig) -> CudaVideoDecoders:
    """Private. The :py:class:`CudaVideoDecoders` of the device of ``device_config``
    that SPDL functions share (``shared_cuda_video_decoders`` in C++), wrapped once
    so that it is shut down at exit like any other. Its outputs are
    intermediate: callers copy them into buffers of their own config."""
    index = _libspdl_cuda._device_index(device_config)  # type: ignore[attr-defined]
    with _shared_lock:
        decoders = _shared.get(index)
        # Once shut down (e.g. by the exit hook, which tests call), the
        # native side creates a new one.
        if decoders is None or decoders._native.is_shut_down():
            native = _libspdl_cuda._shared_cuda_video_decoders(device_config)  # type: ignore[attr-defined]
            decoders = _shared[index] = CudaVideoDecoders(native)
        return decoders


def _legacy_post_processing(
    codec: VideoCodec | None,
    *,
    crop_left: int = 0,
    crop_top: int = 0,
    crop_right: int = 0,
    crop_bottom: int = 0,
    scale_width: int = -1,
    scale_height: int = -1,
    odd_size: str = "crop",
) -> dict[str, Any]:
    """Private. Check the crop and scale of the functions that keep the
    behavior of the per-thread ``NvDecDecoder``: invalid values raise
    ``RuntimeError`` with its messages, and a non-positive size keeps the
    cropped size. The crop is checked against the frame size if ``codec`` is
    given. Returns the options for :py:class:`CudaVideoDecoders`."""
    if odd_size not in ("crop", "error"):
        raise RuntimeError(f'`odd_size` must be "crop" or "error". Found: "{odd_size}"')
    crop = {
        "left": crop_left,
        "top": crop_top,
        "right": crop_right,
        "bottom": crop_bottom,
    }
    for side, v in crop.items():
        if v < 0:
            raise RuntimeError(f"crop.{side} must be non-negative. Found: {v}")
    for name, v in (("width", scale_width), ("height", scale_height)):
        if v > 0 and v % 2:
            raise RuntimeError(f"{name} must be positive and even. Found: {v}")
    if codec is None:
        pass
    elif (width := codec.width - crop_left - crop_right) <= 0:
        raise RuntimeError(
            f"Invalid image width: {width} (source width: {codec.width}, "
            f"crop.left: {crop_left}, crop.right: {crop_right})"
        )
    elif (height := codec.height - crop_top - crop_bottom) <= 0:
        raise RuntimeError(
            f"Invalid image height: {height} (source height: {codec.height}, "
            f"crop.top: {crop_top}, crop.bottom: {crop_bottom})"
        )
    elif odd_size == "error":
        for name, size, scale in (
            ("width", width, scale_width),
            ("height", height, scale_height),
        ):
            if scale <= 0 and size % 2:
                raise RuntimeError(
                    f"The output {name} ({size}) is odd. Crop one more pixel, "
                    'or use `odd_size="crop"`.'
                )
    return {
        "crop_left": crop_left,
        "crop_top": crop_top,
        "crop_right": crop_right,
        "crop_bottom": crop_bottom,
        "scale_width": scale_width if scale_width > 0 else -1,
        "scale_height": scale_height if scale_height > 0 else -1,
        "odd_size": odd_size,
    }


def _streaming_decode_batches(
    device_config: CUDAConfig,
    codec: VideoCodec,
    packets: Iterable[VideoPackets],
    num_frames: int,
    **post_processing: Any,
) -> Iterator[CUDABuffer]:
    """Private. Decode a stream to NV12 batches of exactly ``num_frames`` frames
    (the last one holds the rest), allocated with the allocator of
    ``device_config`` and complete when yielded, as
    ``NvDecDecoder.streaming_decode_packets`` and ``flush`` do."""
    options = _legacy_post_processing(codec, **post_processing)
    batcher = _libspdl_cuda._FrameBatcher(device_config, num_frames)  # type: ignore[attr-defined]
    decoders = _shared_decoders(device_config)
    for buffer in decoders._streaming_decode(codec, packets, pix_fmt="nv12", **options):
        yield from batcher.push(buffer)
    if (last := batcher.flush()) is not None:
        yield last
