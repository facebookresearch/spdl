# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Video decoding on the hardware decode engines of AMD GPUs."""

__all__ = [
    "DEFAULT_SIZE_BUCKETS",
    "RocmDecoders",
    "rocm_config",
    "rocm_decoders",
]

import asyncio
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Any, Literal, TYPE_CHECKING

from spdl._internal import log_api_usage_once

from ._async_decoders import _EventLoops, _NativeFuture
from ._common import _select_frames
from .lib import _libspdl_rocm

if TYPE_CHECKING:
    from .lib._libspdl import VideoPackets
    from .lib._libspdl_rocm import ROCmBuffer, ROCmConfig
    from .lib._spdl_core import DecodersStats, VideoCodec


PixFmt = Literal["nv12", "rgb", "bgr"]
ColorMatrix = Literal["auto", "bt601", "bt709", "bt2020"]
ColorRange = Literal["auto", "limited", "full"]

DEFAULT_SIZE_BUCKETS: tuple[tuple[int, int], ...] = (
    (640, 480),
    (480, 640),
    (1280, 720),
    (720, 1280),
    (1920, 1088),
    (1088, 1920),
    (3840, 2160),
    (2160, 3840),
)
"""The default surface sizes ``(width, height)`` of :py:func:`rocm_decoders`:
both orientations of the common video sizes."""


def rocm_config(
    device_index: int,
    stream: int = 0x2,
    allocator: tuple[Callable[[int, int, int], int], Callable[[int], None]]
    | None = None,
) -> "ROCmConfig":
    """Specify the AMD GPU and memory management for decoding.

    Args:
        device_index: The HIP device to decode on.

        stream: *Optional:* The HIP stream the decoded frames are ordered
            against when no stream is given to ``__dlpack__``. The value is
            the ``uintptr_t`` of the stream.
            By default, the per-thread default stream (``hipStreamPerThread``,
            ``0x2``) of the calling thread.

            To order against PyTorch's current stream, pass
            ``torch.cuda.current_stream().cuda_stream`` (on a ROCm build of
            PyTorch, ``torch.cuda`` drives the AMD GPU).

        allocator: *Optional:* A pair of allocator and deleter of the output
            memory, as in :py:func:`cuda_config`. For example,
            :py:func:`torch.cuda.caching_allocator_alloc` and
            :py:func:`torch.cuda.caching_allocator_delete`.
            The allocator is called by the thread that submits a clip; the
            decode threads never call it.

    .. versionadded:: 0.10.0
    """
    return _libspdl_rocm.rocm_config(device_index, stream=stream, allocator=allocator)


def _options(
    pix_fmt: str,
    frame_indices: Sequence[int] | None,
    color_matrix: str = "auto",
    color_range: str = "auto",
) -> Any:
    """The native per-clip options. Raises ``ValueError`` for invalid ones the
    native side cannot represent."""
    if frame_indices is not None and len(frame_indices) == 0:
        raise ValueError("`frame_indices` must not be empty. Pass `None` for all.")
    return _libspdl_rocm._RocmDecodeOptions(
        pix_fmt,
        [] if frame_indices is None else list(frame_indices),
        color_matrix,
        color_range,
    )


class RocmDecoders:
    """RocmDecoders()

    Decodes many videos on the hardware video decode engines of one AMD GPU.

    Create it with :py:func:`rocm_decoders`.

    It works like an executor: :py:meth:`decode_future` (or
    :py:meth:`decode_async`) takes the packets of one clip and returns a future
    of the decoded frames, and the object decodes the submitted clips as fast
    as the device allows. :py:meth:`decode` decodes one clip and waits for it.
    It is designed for bulk decoding of many clips of different sizes and
    codecs, such as datasets of short videos.

    Internally, worker threads ("lanes") take clips from a shared queue.
    Each lane drives one decode engine. Decode surfaces are allocated per size
    bucket (see ``size_buckets`` of :py:func:`rocm_decoders`) and kept across
    clips, so a clip only creates a lightweight decoding context. The frames
    are copied out asynchronously into one buffer per clip.

    .. code-block:: text

        decode() / decode_future() / decode_async()
        from any number of threads or event loops
                      |
                      v
    +---------------------------------------------------------------+
    | RocmDecoders (one per AMD GPU)                                |
    |                                                               |
    | Clip queue      [clip] [clip] [clip] ...                      |
    |                   |                                           |
    |                   v                                           |
    | Lanes           [lane 1]   [lane 2]   ...   [lane L]          |
    |                   |          |                |               |
    |                   v          v                v               |
    | VA-API          [display]  [display]  ...   [display]         |
    | (one per lane,  [surfaces] [surfaces] ...   [surfaces]        |
    |  surface sets     |          |                |               |
    |  per size)        |          |                |               |
    | - - - - - - - - - | - - - - -|- - - - - - - - | - - - - - - - |
    |                   v          v                v               |
    | Decode engines  [engine 1] [engine 2]  ...  [engine E]        |
    |                 (the kernel binds each display to one)        |
    +---------------------------------------------------------------+
                      | frames, copied (or converted to RGB) by the lanes
                      v
        ROCmBuffer (on the GPU, one buffer per clip)

    .. rubric:: Threads and memory

    - It uses ``num_lanes`` decode threads (by default, twice the number of
      decode engines of the device) and one thread that releases evicted
      surfaces.
      The threads mostly wait for the hardware: decoding 1080p video takes
      about 0.1 CPU core per lane. They never take the GIL, so the caller's
      Python threads are not slowed down.
    - Each lane holds the decode surfaces of the size buckets it has used. A
      set is about 26 MB for 720p, 60 MB for 1080p and 240 MB for 4K (twice
      that for 10-bit). Cap the total with ``max_memory_bytes``.
    - The output of each clip is one allocation, made by the thread calling
      :py:meth:`decode` (or :py:meth:`decode_future`,
      :py:meth:`decode_async`), from the allocator of the device config.

    .. rubric:: Number of lanes

    The target GPU has about 4 video decode engines. The kernel binds each
    lane to one engine when it starts decoding. A lane alternates between
    work on the host (parsing, submitting, copying out) and waiting for its
    engine, so with one lane per engine the engines are idle part of the time.
    The default, two lanes per engine, keeps them busy: on short clips (the
    64-frame windows of a video training example) 8 lanes decode about 20%
    more clips per second than 4 on an MI300X. In partition modes (e.g. DPX,
    CPX) each partition has its own subset of the engines; choosing the device
    is the only way to choose the engines.

    .. rubric:: Supported streams

    H.264 (8-bit), HEVC (8/10-bit), VP9 (8/10-bit) and AV1 (8/10-bit), 4:2:0.
    Other streams (4:2:2, 4:4:4, 12-bit, 10-bit H.264, H.264 above 4096 pixels,
    MPEG-2, MPEG-4 Part 2, VC-1, ...) fail their future with
    :py:class:`RocDecUnsupportedStreamError`, so that the clip can be decoded
    on the CPU instead.

    H.264 and HEVC packets must be in Annex B format. Demux them with
    ``bsf="h264_mp4toannexb"`` (or ``"hevc_mp4toannexb"``), e.g.
    ``spdl.io.demux_video(src, bsf="h264_mp4toannexb")``.

    .. rubric:: Output

    Each clip becomes one :py:class:`ROCmBuffer` of NV12 frames (``uint8``),
    or P016 (``uint16``, 10-bit samples in the high bits) for 10-bit video,
    shaped ``[num_frames, height * 3 // 2, width]``, or of planar RGB/BGR
    ``uint8`` frames ``[num_frames, 3, height, width]`` (``pix_fmt``). Odd
    widths and heights are rounded up to even. Only frames inside the time
    window of the packets are kept. Pass the buffer to ``torch.from_dlpack``.

    Use the frames in the process that decodes them. Sending them to another
    process (for example as PyTorch tensors through
    :py:mod:`torch.multiprocessing`, which shares GPU memory with IPC) is not
    supported: in such a setup, the receiving process failed with GPU memory
    access faults.

    .. rubric:: Prerequisites

    - The HIP runtime SPDL was built with (the one PyTorch uses).
    - rocDecode (for its bitstream parser), libva and Mesa's VA-API driver for
      AMD GPUs (radeonsi): the copies in TheRock's Python packages
      (``rocm-sdk-core``) if installed, else the system's, e.g. the
      ``libva-amdgpu`` and ``mesa-amdgpu-va-drivers`` packages from AMD's
      ``amdgpu`` repository.

    .. admonition:: Example

       .. code-block:: python

          import spdl.io
          import torch

          decoders = spdl.io.rocm_decoders(spdl.io.rocm_config(device_index=0))
          with decoders:
              packets = spdl.io.demux_video(src, bsf="h264_mp4toannexb")
              buffer = decoders.decode(packets)
          frames = torch.from_dlpack(buffer)  # [T, H * 3 // 2, W], uint8, on the GPU

    .. seealso::

       :ref:`example-benchmark-video-training`: end-to-end training throughput
       with these decoders, and where to place them.

    .. versionadded:: 0.10.0
    """

    def __init__(
        self,
        device_config: "ROCmConfig",
        *,
        size_buckets: Sequence[tuple[int, int]] | None,
        frames_in_flight: int,
        max_memory_bytes: int | None,
        num_lanes: int | None,
    ) -> None:
        log_api_usage_once("spdl.io.rocm_decoders")
        self._impl: Any = _libspdl_rocm._rocm_decoders(
            device_config,
            size_buckets=None if size_buckets is None else list(size_buckets),
            frames_in_flight=frames_in_flight,
            max_memory_bytes=max_memory_bytes,
            num_lanes=num_lanes,
        )
        self._loops: "_EventLoops[ROCmBuffer]" = _EventLoops(
            _libspdl_rocm._CompletionQueue
        )

    def __enter__(self) -> "RocmDecoders":
        """Initialize the device side (decode threads and their connections to
        the video driver)."""
        self._impl.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Wait for the submitted clips, then release everything."""
        self.shutdown(wait=True)

    def decode(
        self,
        packets: "VideoPackets",
        *,
        pix_fmt: PixFmt = "nv12",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> "ROCmBuffer":
        """Decode the packets of one clip and return its frames.

        Waits with the GIL released, so other Python threads keep running.
        The packets are consumed. The first call initializes the device
        side if :py:meth:`__enter__` was not used.

        Args:
            packets: The packets of one video clip.
            pix_fmt: Pixel format of the output, chosen per clip.

                - ``"nv12"``: ``[num_frames, height * 3 // 2, width]``, ``uint8``
                  (NV12), or ``uint16`` (P016) for 10-bit streams.
                - ``"rgb"``, ``"bgr"``: planar ``uint8``
                  ``[num_frames, 3, height, width]``, converted on the GPU
                  from the decoder output with ``color_matrix`` and
                  ``color_range``; the conversion of :py:class:`CudaDecoders`.
            color_matrix: The matrix of the RGB/BGR conversion: ``"auto"``
                (follow the stream's tags; BT.601 when untagged), ``"bt601"``,
                ``"bt709"`` or ``"bt2020"``. See
                :py:meth:`CudaDecoders.decode`.
            color_range: The range of the YUV samples: ``"auto"`` (follow the
                stream's tags; limited when untagged), ``"limited"`` or
                ``"full"``.

        Returns:
            The decoded frames. ``buffer.metadata``
            (:py:class:`FramesMetadata`) holds the presentation timestamp of
            each frame.

        Raises:
            RocDecUnsupportedStreamError: The hardware cannot decode the stream.
            ValueError: ``color_matrix`` or ``color_range`` is not one of the
                values above.
            RuntimeError: Decoding failed.
        """
        return self._impl.decode(
            packets, _options(pix_fmt, None, color_matrix, color_range)
        )

    def decode_future(
        self,
        packets: "VideoPackets",
        *,
        pix_fmt: PixFmt = "nv12",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> "_NativeFuture[ROCmBuffer]":
        """Submit the packets of one clip for decoding, without waiting.

        The packets are consumed. The first call initializes the device
        side if :py:meth:`__enter__` was not used.

        The output memory of the clip is allocated here, on the calling
        thread, so bound the number of clips submitted ahead of the ones being
        consumed (a few per lane keeps the lanes busy).

        Args:
            packets: The packets of one video clip.
            pix_fmt: See :py:meth:`decode`.
            color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            A future of the frames. It implements ``result(timeout)``,
            ``exception(timeout)`` and ``done()`` of
            :py:class:`concurrent.futures.Future`; ``result`` can be called
            more than once.
        """
        return self._impl.decode_future(
            packets, _options(pix_fmt, None, color_matrix, color_range), None
        )

    def decode_async(
        self,
        packets: "VideoPackets",
        *,
        pix_fmt: PixFmt = "nv12",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> "asyncio.Future[ROCmBuffer]":
        """Like :py:meth:`decode_future`, but return an asyncio future.

        Must be called from a running event loop. The future is completed on
        that loop: the decode threads only signal a file descriptor that the
        loop watches, one per event loop (not per clip), so any number of clips
        can be in flight.

        Example:
            .. code-block:: python

               async def decode(packets):
                   return await decoders.decode_async(packets)

        Args:
            packets: The packets of one video clip. See :py:meth:`decode_future`.
            pix_fmt: See :py:meth:`decode`.
            color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            An awaitable future of the decoded frames.
        """
        options = _options(pix_fmt, None, color_matrix, color_range)
        return self._loops.submit(
            lambda queue: self._impl.decode_future(packets, options, queue)
        )

    def sample_decode(
        self,
        packets: "VideoPackets",
        indices: Sequence[int] | None = None,
        *,
        timestamps: Sequence[float] | None = None,
        pix_fmt: PixFmt = "nv12",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> "ROCmBuffer":
        """Decode the selected frames of one clip and return them.

        The AMD counterpart of :py:meth:`CudaDecoders.sample_decode`, with
        the same selection: give the frames either by ``indices`` or by
        ``timestamps``. The output is the same as decoding all the frames
        with :py:meth:`decode` and selecting them, but only the decoding
        groups (keyframe to keyframe) of the selected frames are decoded, and
        within them, H.264 and HEVC pictures that are neither selected nor
        referenced are skipped.

        Args:
            packets: The packets of one video clip. See :py:meth:`decode`.
            indices: The frames of the time window to output, as indices from
                its first frame (in presentation order), non-negative and
                non-decreasing. A repeated index outputs its frame again
                (copied, not decoded again).
            timestamps: The frames to output by time, instead of ``indices``:
                for each time (in seconds), the frame displayed at that time,
                that is, the last frame whose presentation time is at or before
                it. The times must be non-decreasing.
            pix_fmt, color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            One frame per index or time, in order. ``buffer.metadata``
            (:py:class:`FramesMetadata`) holds the presentation timestamp of
            each frame.

        Raises:
            RocDecUnsupportedStreamError: The hardware cannot decode the stream.
            ValueError: Neither or both of ``indices`` and ``timestamps`` are
                given, they are empty, an index is negative, they are
                decreasing, or the options are invalid.
            IndexError: A time is before the first frame of the time window,
                or at or after the end of its last frame.
            RuntimeError: Decoding failed, e.g. an index is beyond the frames
                of the time window.

        .. versionadded:: 0.10.0
        """
        options = _options(
            pix_fmt,
            _select_frames(packets, indices, timestamps),
            color_matrix,
            color_range,
        )
        return self._impl.decode(packets, options)

    def sample_decode_future(
        self,
        packets: "VideoPackets",
        indices: Sequence[int] | None = None,
        *,
        timestamps: Sequence[float] | None = None,
        pix_fmt: PixFmt = "nv12",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> "_NativeFuture[ROCmBuffer]":
        """Like :py:meth:`sample_decode`, but return a future without
        waiting, like :py:meth:`decode_future`.

        Args:
            packets, indices, timestamps: See :py:meth:`sample_decode`.
            pix_fmt, color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            A future of the frames. See :py:meth:`decode_future`.

        .. versionadded:: 0.10.0
        """
        options = _options(
            pix_fmt,
            _select_frames(packets, indices, timestamps),
            color_matrix,
            color_range,
        )
        return self._impl.decode_future(packets, options, None)

    def sample_decode_async(
        self,
        packets: "VideoPackets",
        indices: Sequence[int] | None = None,
        *,
        timestamps: Sequence[float] | None = None,
        pix_fmt: PixFmt = "nv12",
        color_matrix: ColorMatrix = "auto",
        color_range: ColorRange = "auto",
    ) -> "asyncio.Future[ROCmBuffer]":
        """Like :py:meth:`sample_decode`, but return an asyncio future, like
        :py:meth:`decode_async`.

        Args:
            packets, indices, timestamps: See :py:meth:`sample_decode`.
            pix_fmt, color_matrix, color_range: See :py:meth:`decode`.

        Returns:
            An awaitable future of the decoded frames.

        .. versionadded:: 0.10.0
        """
        options = _options(
            pix_fmt,
            _select_frames(packets, indices, timestamps),
            color_matrix,
            color_range,
        )
        return self._loops.submit(
            lambda queue: self._impl.decode_future(packets, options, queue)
        )

    def supports(self, codec: "VideoCodec") -> bool:
        """Return whether the GPU can decode the stream: its codec, bit depth
        and size.

        Clips that it cannot decode fail with
        :py:class:`RocDecUnsupportedStreamError`; decode them on the CPU.

        Args:
            codec: The codec of the stream, e.g. ``packets.codec``.
        """
        return self._impl.supports(codec)

    def stats(self) -> "DecodersStats":
        """Return a snapshot of the counters for performance analysis.

        See :py:class:`DecodersStats` for what they mean and how to read them.
        Here, a decoder is a lane's set of decode surfaces of one size bucket
        (``decoders``, ``memory_bytes``); decoders are released on a separate
        thread without being counted (``pending_destroys`` and ``destroy_ns``
        are zero).
        """
        return self._impl.stats()

    def shutdown(self, wait: bool = True) -> None:
        """Stop the decode threads and release the device resources.

        Every submitted clip is completed when this returns, so the futures
        of :py:meth:`decode_async` are resolved on their event loops soon
        after.

        Args:
            wait: If ``True``, the queued clips are decoded first. Otherwise
                they fail with ``RuntimeError``.
        """
        self._impl.shutdown(wait)
        # Every clip is completed (decoded, or failed if `wait` is False).
        self._loops.close(wait=True)


def rocm_decoders(
    device_config: "ROCmConfig",
    *,
    size_buckets: Sequence[tuple[int, int]] | None = None,
    frames_in_flight: int = 2,
    max_memory_bytes: int | None = None,
    num_lanes: int | None = None,
) -> RocmDecoders:
    """Create a :py:class:`RocmDecoders`, which decodes videos on the
    hardware video decode engines of an AMD GPU.

    Construction is cheap: nothing is allocated until the first
    :py:meth:`~RocmDecoders.decode` (or ``decode_future``, ``decode_async``) or
    :py:meth:`~RocmDecoders.__enter__`.
    Create one object per device and share it; it is thread-safe.

    Args:
        device_config: The device, stream and output allocator. See
            :py:func:`rocm_config`.

        size_buckets: Surface sizes ``(width, height)`` to allocate decode
            surfaces at. A clip uses the smallest-area size that covers its
            coded width and height. A clip larger than every size gets its own
            surfaces at its coded size (rounded up to 16); a lane keeps only
            the last of these. A larger surface costs memory but not speed.
            Default: :py:data:`DEFAULT_SIZE_BUCKETS`.

        frames_in_flight: How many decoded frames may wait to be copied out
            while the engine keeps decoding. Higher hides the wait for each
            frame's decode; each costs one more surface per set.

        max_memory_bytes: Cap on the GPU memory of cached decode surfaces.
            The least recently used sets beyond it are released in the
            background. ``None``: no cap.

        num_lanes: The number of decode threads, each decoding one clip at a
            time. A lane also parses, submits and copies on the host, so the
            default is twice the device's number of video decode engines
            (``amdgpu_query_hw_ip_count`` of the video decode IP on the
            device's render node), which keeps the engines busy with short
            clips. Fewer lanes use less GPU memory for surfaces, or leave
            engines to other processes.

    Returns:
        The decoder object.

    .. versionadded:: 0.10.0
    """
    return RocmDecoders(
        device_config,
        size_buckets=size_buckets,
        frames_in_flight=frames_in_flight,
        max_memory_bytes=max_memory_bytes,
        num_lanes=num_lanes,
    )
