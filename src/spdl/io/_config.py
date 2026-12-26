# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


__all__ = [
    "demux_config",
    "decode_config",
    "video_encode_config",
    "audio_encode_config",
    "webp_encode_config",
    "cuda_config",
    "cpu_storage",
]

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from .lib import _libspdl, _libspdl_cuda

if TYPE_CHECKING:
    AudioEncodeConfig = _libspdl.AudioEncodeConfig
    CPUStorage = _libspdl.CPUStorage
    DecodeConfig = _libspdl.DecodeConfig
    DemuxConfig = _libspdl.DemuxConfig
    VideoEncodeConfig = _libspdl.VideoEncodeConfig

    CUDAConfig = _libspdl_cuda.CUDAConfig

    from .lib._spdl_webp import (  # pyrefly: ignore [missing-import]
        WebPEncodeConfig,
    )


def demux_config(
    format: str | None = None,
    format_options: Mapping[str, str] | None = None,
    buffer_size: int = 8096,
) -> "DemuxConfig":
    """Customize demuxing behavior.

    Args:
        format (str):
            *Optional* Overwrite format. Can be used if the source file does not have
            a header.

        format_options (dict[str, str]):
            *Optional* Provide demuxer options

        buffer_size (int):
            *Opitonal* Override the size of internal buffer used for demuxing.

    Returns:
        Config object.

    .. admonition:: Example: Loading headeless audio file (raw PCM)

       >>> import spdl.io
       >>>
       >>> # Say, this file contains raw PCM samples.
       >>> # One way to generate such a file is,
       >>> # ffmpeg -f lavfi -i 'sine=duration=3' -f s16le -c:a pcm_s16le sample.raw
       >>> src = "sample.raw"
       >>>
       >>> # This won't work
       >>> # packets = spdl.io.demux_audio(src)
       >>>
       >>> # This works.
       >>> cfg = demux_config(format="s16le")
       >>> packets = spdl.io.demux_audio(src, demux_config=cfg)
       >>>
    """
    return _libspdl.DemuxConfig(
        format=format, format_options=format_options, buffer_size=buffer_size
    )


def decode_config(
    decoder: str | None = None,
    decoder_options: Mapping[str, str] | None = None,
) -> "DecodeConfig":
    """Customize decoding behavior.

    Args:
        decoder (str):
            *Optional* Override decoder.

        decoder_options (dict[str, str]):
            *Optional* Provide decoder options

    Returns:
        Config object.

    .. admonition:: Example: Specifying the decoder for H264

       >>> # Use libopenh264 decoder to decode video
       >>> cfg = spdl.io.decode_config(decoder="libopenh264")
       >>>
       >>> frames = spdl.io.decode_packets(
       ...     spdl.io.demux_video(src),
       ...     decode_config=cfg)

    .. admonition:: Example: Change the number of threads internal to FFmpeg decoder

       >>> # Let FFmpeg chose the optimal number of threads for decoding.
       >>> # Note: By default, SPDL specifies decoders to use a single thread.
       >>> cfg = DecodeConfig(decoder_options={"threads": "0"})
       >>>
       >>> frames = spdl.io.decode_packets(
       ...     spdl.io.demux_video(src),
       ...     decode_config=cfg)
    """
    return _libspdl.DecodeConfig(decoder=decoder, decoder_options=decoder_options)


def cuda_config(
    device_index: int,
    stream: int = 0x2,
    allocator: tuple[Callable[[int, int, int], int], Callable[[int], None]]
    | None = None,
) -> "CUDAConfig":
    """Specify the CUDA device and memory management.

    Args:
        device_index (int): The device to move the data to.

        stream (int):
            *Optional:* Pointer to a custom CUDA stream.
            The value corresponds to ``uintptr_t`` of CUDA API.

            By default, SPDL uses the per-thread default stream
            (``cudaStreamPerThread``, value ``0x2``).
            To use the legacy default stream, explicitly pass ``stream=0``.
            To use a custom stream, pass the stream's ``uintptr_t`` value.

            .. admonition:: Using PyTorch CUDA stream

                You can create a custom CUDA stream and use it with SPDL:

                >>> import torch
                >>> stream = torch.cuda.Stream()  # Creates a new CUDA stream
                >>> cuda_stream = stream.cuda_stream  # Get the stream handle
                >>> cuda_config = spdl.io.cuda_config(device_index=0, stream=cuda_stream)

                To use PyTorch's current stream (the stream PyTorch operations use by default):

                >>> import torch
                >>> current_stream = torch.cuda.current_stream()
                >>> cuda_stream = current_stream.cuda_stream
                >>> cuda_config = spdl.io.cuda_config(device_index=0, stream=cuda_stream)

                .. warning::

                   Using the same stream as a model is running might introduce
                   undesired synchronization between SPDL operations and model operations.

        allocator (tuple[Callable[[int, int, int], int], Callable[[int], None]]):
            *Optional:* A pair of custom CUDA memory allocator and deleter functions.

            .. rubric:: Allocator

            The allocator function takes the following arguments, and
            return the address of the allocated memory.

            - Size: ``int``
            - CUDA device index: ``int``
            - CUDA stream address: ``int`` (``uintptr_t``)

            .. rubric:: Deleter

            The deleter takes the address of memory allocated
            by the allocator and free the memory.


            An example of such functions are PyTorch's
            :py:func:`~torch.cuda.caching_allocator_alloc` and
            :py:func:`~torch.cuda.caching_allocator_delete`.

            .. rubric:: Default allocator and throughput

            The default allocator uses ``cudaMalloc`` and ``cudaFree``.
            ``cudaFree`` waits until all the work on the device completes.
            This makes it safe to free memory that a consumer on another
            stream still uses, but the wait slows down decoding, in particular
            when several threads decode at the same time.
            For better throughput, use PyTorch's caching allocator:

            >>> import torch
            >>> cuda_config = spdl.io.cuda_config(
            ...     device_index=0,
            ...     allocator=(
            ...         torch.cuda.caching_allocator_alloc,
            ...         torch.cuda.caching_allocator_delete,
            ...     ),
            ... )

            PyTorch's caching allocator can reuse freed memory as soon as the
            work queued on the allocating stream completes. If a consumer uses
            the buffer on another stream, keep the buffer alive until that
            consumer's work completes.
    """
    return _libspdl_cuda.cuda_config(device_index, stream=stream, allocator=allocator)


def video_encode_config(
    *,
    height: int,
    width: int,
    frame_rate: tuple[int, int] | None = None,
    pix_fmt: str = "rgb24",
    bit_rate: int = -1,
    compression_level: int = -1,
    qscale: int = -1,
    gop_size: int = -1,
    max_b_frames: int = -1,
    colorspace: str | None = None,
    color_primaries: str | None = None,
    color_trc: str | None = None,
) -> "VideoEncodeConfig":
    """Customize encoding behavior.

    Args:
        height,width (int): The size of the image to encode.

        frame_rate: *Optional* The frame rate.
            If not provided, the default value of encoder is used.

        pix_fmt (str): *Optional* The pixel format of the input frames.
            The default ``"rgb24"`` is for RGB array in NHWC format.
            If using format that is more suitable for video production like
            ``"yuv420p"``, the frame data must be converted to the target
            format before it is fed to encoder.

        bit_rate (int): *Optional* Override bit rate.

        compression_level (int): *Optional* Override compression level.

        sqcale (int): *Optional* Override scale.

        gop_size (int): *Optional* Override GOP size.

        max_bframes (int): *Optional* Override maximum number of B-Frames.

        colorspace,color_primmaries,color_trc (str): *Optional* Override the
            color space, color primaries, and color transftransformation
            characteristics (color linearization function). An example value is
            ``"bt709"``.

            .. seealso::

               - https://trac.ffmpeg.org/wiki/colorspace
    """
    return _libspdl.video_encode_config(
        height=height,
        width=width,
        frame_rate=frame_rate,
        pix_fmt=pix_fmt,
        bit_rate=bit_rate,
        compression_level=compression_level,
        qscale=qscale,
        gop_size=gop_size,
        max_b_frames=max_b_frames,
        colorspace=colorspace,
        color_primaries=color_primaries,
        color_trc=color_trc,
    )


def webp_encode_config(
    *,
    lossless: bool = True,
    quality: float | None = None,
    effort: int | None = None,
) -> "WebPEncodeConfig":
    """Customize WebP encoding.

    The configuration is for :py:func:`encode_image`, :py:func:`encode_images`,
    :py:func:`save_image` (with a path that ends with ``.webp``) and
    :py:func:`save_images`. Without it, they encode without loss, as fast as
    possible.

    Args:
        lossless: Encode without loss. If ``False``, the lossy format is used.

        quality: The quality of lossy encoding, from 0 to 100. The default is
            90. For lossless encoding, it must be ``None``.

        effort: How much CPU time the encoder spends to make the output
            smaller. For lossless encoding, from 0 to 9 (the default is 0,
            the fastest). For lossy encoding, from 0 to 6 (the default is 4).

            For smaller lossless output, use 2: on rendered frames, the
            output is within about 4% of the output of 6, at about twice the
            speed of 6. The output of 0 is about 20% larger than that of 6,
            and it is encoded about 4 times as fast.

    Returns:
        The configuration.

    Raises:
        ValueError: If a value is out of its range, or ``quality`` is given
            for lossless encoding.
        RuntimeError: If SPDL is built without libwebp.

    Example:

        .. code-block:: python

           config = spdl.io.webp_encode_config(effort=2)
           data = spdl.io.encode_image(frame, "webp", encode_config=config)

    .. versionadded:: 0.10.0
    """
    from ._image_encoding import _get_webp_ext

    return _get_webp_ext().WebPEncodeConfig(
        lossless=lossless, quality=quality, effort=effort
    )


def audio_encode_config(
    *,
    num_channels: int,
    sample_rate: int,
    sample_fmt: str = "fltp",
    bit_rate: int = -1,
    compression_level: int = -1,
    qscale: int = -1,
) -> "AudioEncodeConfig":
    """Customize encoding behavior.

    Args:

        num_channels: The number of channels.

        sample_rate: The sample rate.

        sample_fmt: The sample format. This corresponds to channel order
            and data type.

            The following list shows the values for each data type.

            - ``"u8"``; Unsigned 8-bit integer.
            - ``"s16"``: Signed 16-bit integer.
            - ``"s32"``: Signed 32-bit integer.
            - ``"flt"``: 32-bit floating point.
            - ``"dbl"``: 63-bit floating point.

            For planar format (a.k.a channel-first), suffix with ``"p"``.

            e.g.

            - ``"fltp"``: 32bit float, channel-first.
            - ``"s16"``: Signed 16-bit integer, channel-last.

        bit_rate (int): *Optional* Override bit rate.

        compression_level (int): *Optional* Override compression level.

        sqcale (int): *Optional* Override scale.
    """
    return _libspdl.audio_encode_config(
        num_channels=num_channels,
        sample_fmt=sample_fmt,
        sample_rate=sample_rate,
        bit_rate=bit_rate,
        compression_level=compression_level,
        qscale=qscale,
    )


def cpu_storage(size: int, pin_memory: bool = True) -> "CPUStorage":
    """Allocate a block of memory.

    This function allocates a block of memory. The intended usage is to make
    the data transfer from CPU to GPU faster and overlaps the data tansfer
    and GPU computation.

    .. admonition:: Example: Use page-locked memory for faster CUDA transfer.

       >>> packets = spdl.io.demux_image(sample.path)
       >>> frames = spdl.io.decode_packets(packets)

       >>> size = frames.width * frames.height * 3
       >>> storage = spdl.io.cpu_storage(size, pin_memory=True)

       >>> buffer = spdl.io.convert_frames(frames, storage=storage)
       >>> stream = torch.cuda.Stream(device=0)
       >>> cuda_config = spdl.io.cuda_config(device_index=0, stream=stream.cuda_stream)
       >>> buffer = spdl.io.transfer_buffer(buffer, device_config=cuda_config)
       >>> tensor = spdl.io.to_torch(buffer)

    Args:
        size: The size of memory to allocate in bytes.
        pin_memory: If ``True``, the memory region is page-locked, so that GPUs
            can access them independently without help from CPU.

    Returns:
        The resulting memory block.
    """
    if pin_memory:
        return _libspdl_cuda.cpu_storage(size=size)
    else:
        return _libspdl.cpu_storage(size=size)
