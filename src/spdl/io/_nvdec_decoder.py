# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

__all__ = ["NvDecDecoder"]

from collections.abc import Iterator
from typing import Any, TYPE_CHECKING

from . import _cuda_video_decoders
from .lib import _libspdl, _libspdl_cuda

if TYPE_CHECKING:
    from .lib._libspdl_cuda import CUDABuffer, CUDAConfig
    from .lib._spdl_core import VideoCodec, VideoPackets


_NO_BUFFER = "Frame buffer is not initialized. Did you call `init_buffer`?"


class NvDecDecoder:
    """Decodes video packets using NVDEC hardware acceleration.

    Use :py:func:`nvdec_decoder` to instantiate.

    This decoder supports two decoding workflows:

    1. **Batch decoding** - Decode all packets at once:

       .. code-block:: python

          decoder = spdl.io.nvdec_decoder(cuda_config, codec)
          nv12_buffer = decoder.decode_packets(packets)
          rgb = spdl.io.nv12_to_rgb(nv12_buffer, device_config=cuda_config)
          # Buffer shape: [num_frames, height*1.5, width]

    2. **Streaming decoding** - Process packets incrementally with batched output:

       .. code-block:: python

          decoder = spdl.io.nvdec_decoder(cuda_config, codec)
          decoder.init_buffer(num_frames)  # Initialize frame buffer

          for packets in packet_stream:
              for batch in decoder.streaming_decode_packets(packets):
                  # batch is CUDABuffer with shape [num_frames, h*1.5, w]
                  rgb = spdl.io.nv12_to_rgb(batch, device_config=cuda_config)
                  # Process rgb frames

          # Flush and get remaining frames
          for batch in decoder.flush():
              rgb = spdl.io.nv12_to_rgb(batch, device_config=cuda_config)
              # Process final frames

    .. note::

       When feeding packets from concurrent demux workers, keep demux
       concurrency low (2--3 threads).  See :py:class:`~spdl.io.Demuxer`
       for details.

    .. note::

       To decode H264 and HEVC videos, packets must be in Annex B format.
       Use :py:func:`~spdl.io.apply_bsf` to convert:

       .. code-block:: python

          if codec.name in ("h264", "hevc"):
              packets = spdl.io.apply_bsf(packets, f"{codec.name}_mp4toannexb")

    .. note::

       The decoding runs on the decoders of the GPU that
       :py:func:`cuda_video_decoders` uses, shared by all ``NvDecDecoder`` objects.
       To decode many clips, :py:func:`cuda_video_decoders` is easier to use.
       See :ref:`cuda-decoders-vs-nvdec-decoder`.

    .. versionchanged:: 0.9.0

       - AV1 videos are decoded on GPUs whose NVDEC supports AV1.
       - 10-bit and 12-bit 4:2:0 videos (e.g. HEVC Main10) are decoded into
         8-bit NV12. Previously they failed.
       - The decoder keeps the underlying decoders of recently used codecs and
         reconfigures them for new resolutions, instead of re-creating them.

    .. versionchanged:: 0.10.0

       - ``NvDecDecoder`` is a Python class with the same methods. It decodes
         on the decoders of the GPU that :py:func:`cuda_video_decoders` uses.
       - A stream that the GPU cannot decode raises
         :py:class:`NvDecUnsupportedStreamError`, a subclass of
         ``RuntimeError``.
       - :py:meth:`streaming_decode_packets` can yield a batch one call
         earlier or later. The sequence of batches does not change.
       - The frames of decode-only packets (for example, at the start of an
         MP4 file cut with stream copy) are not output.

    .. seealso::

       - :py:func:`decode_packets_nvdec`: Decode video packets using NVDEC
       - :py:func:`streaming_load_video_nvdec`: Decode video frames in streaming fashion
       - :py:mod:`streaming_nvdec_decoding`: Tutorial for streaming video decode
       - :py:func:`cuda_video_decoders`: Bulk decoding of many clips
    """

    def __init__(self) -> None:
        self._config: CUDAConfig | None = None
        self._codec: VideoCodec | None = None
        self._options: dict[str, Any] = {}
        self._num_frames = 0
        self._batcher: Any = None
        self._stream: Any = None

    def _reset(self) -> None:
        """End the stream, discarding the frames it holds."""
        self._stream = None
        if self._batcher is not None:
            self._batcher = _libspdl_cuda._FrameBatcher(self._config, self._num_frames)  # type: ignore[attr-defined]

    def init_decoder(
        self,
        device_config: CUDAConfig,
        codec: VideoCodec,
        *,
        crop_left: int = 0,
        crop_top: int = 0,
        crop_right: int = 0,
        crop_bottom: int = 0,
        scale_width: int = -1,
        scale_height: int = -1,
        odd_size: str = "crop",
    ) -> None:
        """Initialize the decoder.

        .. versionchanged:: 0.2.0

           This method was renamed from ``init()``.

        .. deprecated:: 0.1.7

           This method was merged with :py:func:`nvdec_decoder()`.
           Pass these parameters directly to initialize the decoder.
           The old pattern of calling ``decoder.init()`` after ``nvdec_decoder()``
           will be removed in a future version.

        Args:
            cuda_config: The device configuration. Specifies the GPU of which
                video decoder chip is used, the CUDA memory allocator and
                CUDA stream used to fetch the result from the decoder engine.

            codec: The information of the source video.

            crop_left, crop_top, crop_right, crop_bottom (int):
                *Optional:* Crop the given number of pixels from each side.

            scale_width, scale_height (int): *Optional:* Resize the frame.
                Resizing is applied after cropping.

            odd_size (str): *Optional:* What to do when the size after
                cropping, without resizing, is odd. ``"crop"`` (default)
                drops the last column or row; ``"error"`` raises
                ``RuntimeError``. Before this option, odd sizes were output
                with a corrupted last row and column.

                .. versionadded:: 0.10.0
        """
        options: dict[str, Any] = {
            "crop_left": crop_left,
            "crop_top": crop_top,
            "crop_right": crop_right,
            "crop_bottom": crop_bottom,
            "scale_width": scale_width,
            "scale_height": scale_height,
            "odd_size": odd_size,
        }
        _cuda_video_decoders._legacy_post_processing(None, **options)
        self._stream = None
        self._config, self._codec, self._options = device_config, codec, options
        if self._batcher is not None:
            self._batcher = _libspdl_cuda._FrameBatcher(device_config, self._num_frames)  # type: ignore[attr-defined]

    def _checked_options(self) -> dict[str, Any]:
        if self._config is None or self._codec is None:
            raise RuntimeError(
                "Decoder is not initialized. Did you call `init_decoder`?"
            )
        return _cuda_video_decoders._legacy_post_processing(
            self._codec, **self._options
        )

    def decode_packets(self, packets: VideoPackets) -> CUDABuffer:
        """Decode all packets and return NV12 buffer.

        This method decodes all packets and flushes the decoder in one operation,
        and returns the resulting frames as one contiguous memory buffer.

        Args:
            packets: Video packets to decode.

        Returns:
            A :py:class:`~spdl.io.CUDABuffer` containing NV12 frames with shape
            ``[num_frames, h*1.5, width]``, where ``num_frames`` reflects
            the actual number of decoded frames, which should match
            the number of packets.
        """
        options = self._checked_options()
        # As before, one-off decoding ends the stream and the frame buffer.
        self._stream = self._batcher = None
        _cuda_video_decoders._shared_decoders(self._config)  # type: ignore[arg-type]
        return _libspdl_cuda._decode_clip(  # type: ignore[attr-defined]
            packets, self._config, "nv12", *options.values()
        )

    def init_buffer(self, num_frames: int) -> None:
        """Initialize frame buffer for streaming decode.

        This must be called before using :py:meth:`streaming_decode_packets`
        for streaming decode.

        Args:
            num_frames: The number of frames per batch.
        """
        self._checked_options()
        self._num_frames = num_frames
        self._batcher = _libspdl_cuda._FrameBatcher(self._config, num_frames)  # type: ignore[attr-defined]

    def _push(self, packets: VideoPackets | None) -> Iterator[CUDABuffer]:
        if self._batcher is None:
            raise _libspdl.InternalError(_NO_BUFFER)
        if self._stream is None:
            options = self._checked_options()
            decoders = _cuda_video_decoders._shared_decoders(self._config)  # type: ignore[arg-type]
            self._stream = decoders._native.open_stream(
                self._codec,
                _cuda_video_decoders._stream_options(
                    "nv12",
                    tuple(options.values())[:4],  # type: ignore[arg-type]
                    options["scale_width"],
                    options["scale_height"],
                    None,
                    options["odd_size"],
                ),
            )
        stream, batcher = self._stream, self._batcher
        if packets is None:
            self._stream = None
            future = stream.flush(None)
        else:
            future = stream.push(packets, None)
        batches = [b for buffer in future.result() for b in batcher.push(buffer)]
        yield from batches

    def streaming_decode_packets(self, packets: VideoPackets) -> Iterator[CUDABuffer]:
        """Streaming decode packets and yield batches.

        This method decodes packets and yields batches of frames as they become ready.
        The frame buffer must be initialized with init_buffer() before calling this.

        Args:
            packets: Video packets to decode.

        Returns:
            Iterator that yields CUDABuffer batches in NV12 format.
        """
        yield from self._push(packets)

    def flush(self) -> Iterator[CUDABuffer]:
        """Flush the decoder and yield remaining batches.

        Call this method at the end of video stream to flush the decoder
        and retrieve any remaining buffered frames as batches.

        Returns:
            Iterator that yields remaining CUDABuffer batches in NV12 format.
        """
        if self._stream is not None:
            yield from self._push(None)
        elif self._batcher is None:
            raise _libspdl.InternalError(_NO_BUFFER)
        if (last := self._batcher.flush()) is not None:
            yield last
