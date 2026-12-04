# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bulk video decoding with the NVDEC engines of a CUDA device."""

from __future__ import annotations

__all__ = [
    "CudaDecoders",
    "cuda_decoders",
]

import asyncio
import socket
import sys
import threading
from collections.abc import Sequence
from typing import Any, Literal, Protocol, TYPE_CHECKING

from spdl._internal import log_api_usage_once

from .lib import _libspdl_cuda

if TYPE_CHECKING:
    from .lib._libspdl_cuda import CUDABuffer, CUDAConfig
    from .lib._spdl_core import DecodersStats, VideoCodec, VideoPackets

    class _CudaFuture(Protocol):
        """The part of :py:class:`concurrent.futures.Future` that the native
        future of a clip implements."""

        def result(self, timeout: float | None = None) -> CUDABuffer: ...
        def exception(self, timeout: float | None = None) -> BaseException | None: ...
        def done(self) -> bool: ...
        @property
        def id(self) -> int: ...


PixFmt = Literal["nv12", "rgb", "bgr"]


class _LoopState:
    """Completion queue and pending futures of one event loop.

    The decoding threads signal completions without the GIL: through a file
    descriptor (``"fd"``, the default on POSIX), or by sending one byte on one
    end of a socket pair (``"socket"``, the default on Windows). The loop
    watches the descriptor or the other socket with ``add_reader``, or, if
    the loop has no ``add_reader`` (the proactor loop of Windows), with one
    reader task. Either way, the loop does not use a thread per clip.

    The queue reports the IDs of the completed clips; ``pending`` maps each ID
    to the asyncio future to complete and the native future that holds the
    result.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, transport: str) -> None:
        self.loop = loop
        self.pending: dict[int, tuple[asyncio.Future[CUDABuffer], _CudaFuture]] = {}
        self._fd = -1
        self._sock: socket.socket | None = None
        self._task: asyncio.Task[None] | None = None
        if transport == "fd":
            self.queue: Any = _libspdl_cuda._CompletionQueue()  # type: ignore[attr-defined]
            self._fd = self.queue.fileno()
            loop.add_reader(self._fd, self.on_ready)
            return
        rsock, wsock = socket.socketpair()
        rsock.setblocking(False)
        wsock.setblocking(False)
        # The native queue owns the sending end, so that the decoding threads
        # never send on a closed (or reused) socket.
        self.queue = _libspdl_cuda._CompletionQueue(wsock.detach())  # type: ignore[attr-defined]
        self._sock = rsock
        try:
            loop.add_reader(rsock, self._on_readable)
        except NotImplementedError:
            self._task = loop.create_task(self._read())

    def _on_readable(self) -> None:
        sock = self._sock
        assert sock is not None
        try:
            while sock.recv(4096):
                pass
        except BlockingIOError:
            pass
        self.on_ready()

    async def _read(self) -> None:
        sock = self._sock
        assert sock is not None
        while await self.loop.sock_recv(sock, 4096):
            self.on_ready()

    def on_ready(self) -> None:
        for clip_id in self.queue.drain():
            entry = self.pending.pop(clip_id, None)
            if entry is None:
                continue
            fut, native = entry
            if fut.done():
                continue
            try:
                fut.set_result(native.result(0))
            except Exception as e:
                fut.set_exception(e)

    def detach(self) -> None:
        self.on_ready()
        if self._task is not None:
            self._task.cancel()
        elif self._fd >= 0:
            self.loop.remove_reader(self._fd)
        elif self._sock is not None:
            self.loop.remove_reader(self._sock)
        self.close()

    def close(self) -> None:
        # Drops the completions not drained yet and the pending results.
        self.queue.close()
        self.pending.clear()
        if self._sock is not None:
            self._sock.close()


def _indices(frame_indices: Sequence[int] | None) -> list[int]:
    """The native form of ``frame_indices``, where an empty list means all."""
    if frame_indices is None:
        return []
    if len(frame_indices) == 0:
        raise ValueError("`frame_indices` must not be empty. Pass `None` for all.")
    return list(frame_indices)


class CudaDecoders:
    """CudaDecoders()

    Interface to the NVDEC hardware video decoders of one CUDA device.

    Decoding is its main feature: clips are decoded concurrently, as fast as
    the device allows, whether they come from many threads calling
    :py:meth:`decode` or from one thread keeping many clips in flight with
    :py:meth:`decode_future` or :py:meth:`decode_async`. Create one with
    :py:func:`cuda_decoders`, and use one object per GPU, shared by threads and
    event loops.

    .. code-block:: text

        decode() / decode_future() / decode_async()
        from any number of threads or event loops
                      |
                      v
    +---------------------------------------------------------------+
    | CudaDecoders (one per CUDA device)                            |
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
      (``num_lanes``, by default ``2 x E``). Each lane takes the next clip from
      the queue and decodes it: it parses the bitstream (with one parser per
      codec, kept across clips), leases a decoder, submits the pictures and
      copies the frames into the output. So ``L`` clips are decoded
      concurrently, however many threads call the decoding methods. The lanes
      never take the GIL.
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
      spreads the pictures of all decoders over all engines. A lane also
      spends time on the host for each clip (parsing, waiting for decoded
      frames, setup), hence two lanes per engine by default.

    The device side is initialized when the object is entered as a context
    manager, or at the first decoding call otherwise.

    .. admonition:: Threads used

       ``num_lanes`` worker threads (by default, twice the number of NVDEC
       engines of the device) and one thread that destroys evicted decoders.
       A busy worker uses about 0.1 CPU core, mostly for bitstream parsing.
       The worker threads never take the GIL.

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
        self._loops: dict[asyncio.AbstractEventLoop, _LoopState] = {}
        self._loops_lock = threading.Lock()
        self._async_transport: str = "socket" if sys.platform == "win32" else "fd"

    def __enter__(self) -> CudaDecoders:
        self._native.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown(wait=True)

    def decode(
        self,
        packets: VideoPackets,
        *,
        pix_fmt: PixFmt = "nv12",
        frame_indices: Sequence[int] | None = None,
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
                  10/12-bit 4:2:0 streams are converted to 8 bits.
                - ``"rgb"``, ``"bgr"``: planar ``uint8``
                  ``[num_frames, 3, height, width]`` (BT.709), converted
                  directly from the decoder output.

                The format is chosen per clip; the decoders are shared by all
                formats.
            frame_indices: The frames of the time window to output, as
                indices from its first frame (in presentation order),
                non-negative and strictly increasing. ``None`` outputs all
                frames. The other frames are still decoded, because later
                frames can refer to them, but they are not mapped, converted
                or copied. When a clip samples a few of its frames (e.g. 16 of
                64 for training), this saves GPU work and CUDA calls, and the
                output holds only ``len(frame_indices)`` frames.

        Returns:
            The decoded frames.

        Raises:
            NvDecUnsupportedStreamError: The GPU does not support the stream.
            ValueError: The packets are not in Annex B format, or
                ``frame_indices`` is empty, negative or not strictly
                increasing.
            RuntimeError: Decoding failed, e.g. an index in ``frame_indices``
                is beyond the frames of the time window.

        The frames are ordered on the stream of the CUDA config on the device:
        no host synchronization is needed. If that stream is the per-thread
        default stream (the default of :py:func:`cuda_config`), it is the one of
        the thread that receives the result.
        """
        return self._native.decode(packets, pix_fmt, _indices(frame_indices))

    def decode_future(
        self,
        packets: VideoPackets,
        *,
        pix_fmt: PixFmt = "nv12",
        frame_indices: Sequence[int] | None = None,
    ) -> _CudaFuture:
        """Like :py:meth:`decode`, but return a future without waiting.

        The queue is unbounded, so bound the clips in flight on the caller side
        (e.g. with the concurrency of a pipeline stage).

        Args:
            packets: See :py:meth:`decode`.
            pix_fmt: See :py:meth:`decode`.
            frame_indices: See :py:meth:`decode`.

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
        return self._native.decode_future(
            packets, pix_fmt, None, _indices(frame_indices)
        )

    def decode_async(
        self,
        packets: VideoPackets,
        *,
        pix_fmt: PixFmt = "nv12",
        frame_indices: Sequence[int] | None = None,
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
            frame_indices: See :py:meth:`decode`.

        Returns:
            An awaitable future of the decoded frames.
        """
        loop = asyncio.get_running_loop()
        state = self._get_loop_state(loop)
        fut = loop.create_future()
        native = self._native.decode_future(
            packets, pix_fmt, state.queue, _indices(frame_indices)
        )
        state.pending[native.id] = (fut, native)
        return fut

    def _get_loop_state(self, loop: asyncio.AbstractEventLoop) -> _LoopState:
        with self._loops_lock:
            # Forget the loops that were closed (e.g. by earlier `asyncio.run`
            # calls), so that their queues and file descriptors are released.
            for closed in [lp for lp in self._loops if lp.is_closed()]:
                self._loops.pop(closed).close()
            if (state := self._loops.get(loop)) is None:
                state = self._loops[loop] = _LoopState(loop, self._async_transport)
            return state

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
                0.2 seconds. If ``False``, the teardown runs in the background.

        Later submissions raise ``RuntimeError``.
        """
        self._native.shutdown(wait)
        if not wait:
            return
        with self._loops_lock:
            states, self._loops = list(self._loops.values()), {}
        for state in states:
            if state.loop.is_closed():
                state.close()
            else:
                state.loop.call_soon_threadsafe(state.detach)


def cuda_decoders(
    device_config: CUDAConfig,
    *,
    frames_in_flight: int = 2,
    size_buckets: Sequence[tuple[int, int]] | None = None,
    max_memory_bytes: int | None = None,
    num_lanes: int | None = None,
) -> CudaDecoders:
    """Create a :py:class:`CudaDecoders` for bulk decoding on one GPU.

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
           with spdl.io.cuda_decoders(cfg) as decoders:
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
            thread. A clip never uses more than one engine, and a worker also
            spends time on the host per clip, so the default is twice the
            number of NVDEC engines of the device. Fewer lanes use less GPU
            memory; more help when clips are very short.

    Returns:
        The decoders.

    .. versionadded:: 0.10.0
    """
    log_api_usage_once("spdl.io.cuda_decoders")
    native = _libspdl_cuda._CudaDecoders(  # type: ignore[attr-defined]
        device_config,
        frames_in_flight,
        list(size_buckets or []),
        max_memory_bytes,
        num_lanes,
    )
    return CudaDecoders(native)
