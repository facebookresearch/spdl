# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


__all__ = [
    "load_audio",
    "load_video",
    "load_image",
    "save_image",
    "load_image_batch",
    "load_image_batch_nvjpeg",
    "streaming_load_video_nvdec",
    "sample_decode_video",
]

import builtins
import functools
import logging
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import cast, overload, TYPE_CHECKING

from . import (
    _config,
    _core,
    _cuda_video_decoders,
    _fuse,
    _image_encoding,
    _preprocessing,
    _sampling,
    _webp,
)
from ._common import _check_no_overlap, _resolve_src
from ._core import _FILTER_DESC_DEFAULT, TimeWindow
from .lib import _libspdl, _libspdl_cuda

_LG: logging.Logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from numpy.typing import NDArray as Array
    from torch import Tensor

    from ._core import SourceType
    from ._sampling import IndexLike, SamplingConfig
    from .lib._spdl_webp import (  # pyrefly: ignore [missing-import]
        WebPEncodeConfig,
    )

    AudioPackets = _libspdl.AudioPackets
    CPUBuffer = _libspdl.CPUBuffer
    CPUStorage = _libspdl.CPUStorage
    DecodeConfig = _libspdl.DecodeConfig
    DemuxConfig = _libspdl.DemuxConfig
    ImagePackets = _libspdl.ImagePackets
    ImageFrames = _libspdl.ImageFrames
    VideoFrames = _libspdl.VideoFrames
    VideoPackets = _libspdl.VideoPackets

    CUDABuffer = _libspdl_cuda.CUDABuffer
    CUDAConfig = _libspdl_cuda.CUDAConfig


################################################################################
# Load
################################################################################
def _load_packets(
    packets: "AudioPackets | ImagePackets | VideoPackets",
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig | None" = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer | CUDABuffer":
    storage_ = _core._resolve_storage(storage)
    if isinstance(
        packets,
        (_libspdl.AudioPackets, _libspdl.VideoPackets, _libspdl.ImagePackets),
    ):
        cpu_buffer = _core._decode_packets_to_buffer(
            packets, decode_config, filter_desc, storage_
        )
    else:
        frames = _core.decode_packets(
            packets,  # pyre-ignore[6]
            decode_config=decode_config,
            filter_desc=filter_desc,
        )
        cpu_buffer = _core.convert_frames(frames, storage=storage_)
    if device_config is not None:
        return _core.transfer_buffer(cpu_buffer, device_config=device_config)
    return cpu_buffer


@overload
def load_audio(
    src: "SourceType",
    timestamp: TimeWindow | None = None,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: None = None,
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer": ...


@overload
def load_audio(
    src: "SourceType",
    timestamp: TimeWindow | None = None,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig",
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CUDABuffer": ...


@_fuse.fuse(cache=True, sources=("src", "storage"))
def load_audio(
    src: "SourceType",
    timestamp: TimeWindow | None = None,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig | None" = None,
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer | CUDABuffer":
    """Load audio from source into buffer.

    This function combines :py:func:`~spdl.io.demux_audio`,
    :py:func:`~spdl.io.decode_packets`, :py:func:`~spdl.io.convert_frames`,
    and optionally, :py:func:`~spdl.io.transfer_buffer`, to produce
    buffer object from source in one step.

    .. versionchanged:: 0.8.0
       Removed unused arbitrary keyword arguments.

    .. versionchanged:: 0.10.0
       The IO operations are executed with :py:func:`~spdl.io.fuse`, that is,
       in one native call, and the recorded program is cached for each
       combination of the arguments other than the source. If decoding fails,
       the function runs again without fusion to raise the error, so the
       source is decoded twice.

    .. versionadded:: 0.10.0
       The ``storage`` argument.

    Args:
        src, timestamp, demux_config: See :py:func:`~spdl.io.demux_audio`.
        decode_config, filter_desc: See :py:func:`~spdl.io.decode_packets`.
        device_config: See :py:func:`~spdl.io.transfer_buffer`.
            Providing this argument will move the buffer to CUDA device.
        name: Optional custom name for the source. Used in error messages to
            provide better context when demuxing fails.
        storage: *Optional:* The memory of the buffer: a storage object or a
            writable, C-contiguous ``memoryview``, as
            :py:func:`~spdl.io.convert_frames` takes. The buffer starts at
            the first byte of the storage. If the storage is larger than the
            buffer, the buffer views only the bytes that it uses, and the
            other bytes of the storage do not change. A storage that is
            smaller than the buffer raises ``ValueError``. With
            ``device_config``, the buffer is written into the storage, then
            transferred.

    Returns:
        Buffer object.

    See Also:
        - :doc:`../io/basic` - High-level loading functions documentation
        - :doc:`../io/decoding_overview` - Understanding the decoding pipeline
        - :doc:`../io/filtering` - Customizing output with filters
    """
    _core.log_api_usage_once("spdl.io.load_audio")
    _check_no_overlap([src], storage)

    packets = _core.demux_audio(
        src, timestamp=timestamp, demux_config=demux_config, name=name
    )
    return _load_packets(
        packets,
        decode_config=decode_config,
        filter_desc=filter_desc,
        device_config=device_config,
        storage=storage,
    )


@overload
def load_video(
    src: "SourceType",
    timestamp: TimeWindow | None = None,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: None = None,
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer": ...


@overload
def load_video(
    src: "SourceType",
    timestamp: TimeWindow | None = None,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig",
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CUDABuffer": ...


@_fuse.fuse(cache=True, sources=("src", "storage"))
def load_video(
    src: "SourceType",
    timestamp: TimeWindow | None = None,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig | None" = None,
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer | CUDABuffer":
    """Load video from source into buffer.

    This function combines :py:func:`~spdl.io.demux_video`,
    :py:func:`~spdl.io.decode_packets`, :py:func:`~spdl.io.convert_frames`,
    and optionally, :py:func:`~spdl.io.transfer_buffer`, to produce
    buffer object from source in one step.

    .. versionchanged:: 0.8.0
       Removed unused arbitrary keyword arguments.

    .. versionchanged:: 0.10.0
       With the default filter (RGB24), 8-bit and 10-bit YUV frames are
       converted to RGB straight into the buffer by SPDL's own kernel, instead
       of the filter graph. The values can differ from the filter graph's by
       up to 3 for 8-bit frames, and by up to 13 for 10-bit frames, whose
       values are closer to the exact conversion; see :ref:`rgb-conversion`.

       The IO operations are executed with :py:func:`~spdl.io.fuse`, that is,
       in one native call, and the recorded program is cached for each
       combination of the arguments other than the source. If decoding fails,
       the function runs again without fusion to raise the error, so the
       source is decoded twice.

    .. versionadded:: 0.10.0
       The ``storage`` argument.

    Args:
        src, timestamp, demux_config: See :py:func:`~spdl.io.demux_video`.
        decode_config, filter_desc: See :py:func:`~spdl.io.decode_packets`.
        device_config: See :py:func:`~spdl.io.transfer_buffer`.
            Providing this argument will move the buffer to CUDA device.
        name: Optional custom name for the source. Used in error messages to
            provide better context when demuxing fails.
        storage: *Optional:* The memory of the buffer: a storage object or a
            writable, C-contiguous ``memoryview``, as
            :py:func:`~spdl.io.convert_frames` takes. The buffer starts at
            the first byte of the storage. If the storage is larger than the
            buffer, the buffer views only the bytes that it uses, and the
            other bytes of the storage do not change. A storage that is
            smaller than the buffer raises ``ValueError``. With
            ``device_config``, the buffer is written into the storage, then
            transferred.

    Returns:
        Buffer object.

    Note:
        The decoder thread configuration can significantly affect video decoding
        performance. By default, SPDL uses a single thread for decoding. You can
        customize this via ``decode_config`` using
        ``decoder_options={"threads": "X"}``, where ``X`` is the number of threads
        (or ``"0"`` to let FFmpeg choose automatically).

        The optimal configuration depends on your workload's characteristics.
        For benchmarking different thread configurations, see
        :doc:`./benchmark_video`.

    See Also:
        - :doc:`../io/basic` - High-level loading functions documentation
        - :doc:`../io/decoding_overview` - Understanding the decoding pipeline
        - :doc:`../io/filtering` - Customizing output with filters
        - :doc:`./benchmark_video` - Benchmark for thread configuration
    """
    _core.log_api_usage_once("spdl.io.load_video")
    _check_no_overlap([src], storage)

    packets = _core.demux_video(
        src, timestamp=timestamp, demux_config=demux_config, name=name
    )
    return _load_packets(
        packets,
        decode_config=decode_config,
        filter_desc=filter_desc,
        device_config=device_config,
        storage=storage,
    )


@overload
def load_image(
    src: "SourceType",
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: None = None,
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer": ...


@overload
def load_image(
    src: "SourceType",
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig",
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CUDABuffer": ...


# A WebP image runs without fusion (see `_webp.uses_libwebp`), so that libwebp
# decodes it: the fused program records the source as a placeholder, so it
# cannot look at the data.
@functools.partial(
    _fuse._cached, sources=("src", "storage"), run_eagerly_if=_webp.uses_libwebp
)
def load_image(
    src: "SourceType",
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig | None" = None,
    name: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> "CPUBuffer | CUDABuffer":
    """Load image from source into buffer.

    This function combines :py:func:`~spdl.io.demux_image`,
    :py:func:`~spdl.io.decode_packets`, :py:func:`~spdl.io.convert_frames`,
    and optionally, :py:func:`~spdl.io.transfer_buffer`, to produce
    buffer object from source in one step.

    .. versionchanged:: 0.8.0
       Removed unused arbitrary keyword arguments.

    .. versionchanged:: 0.10.0
       The IO operations are executed with :py:func:`~spdl.io.fuse`, that is,
       in one native call, and the recorded program is cached for each
       combination of the arguments other than the source. If decoding fails,
       the function runs again without fusion to raise the error, so the
       source is decoded twice.

       The RGB24 output of 8-bit JPEG images (4:2:0 and 4:2:2) comes from
       SPDL's SIMD YUV-to-RGB kernel, not from the filter graph. The values
       can differ by up to 3 from version 0.9.0. Images with an odd width or
       height (4:2:0), or an odd width (4:2:2), also use the kernel. The
       kernel uses the nearest chroma sample, so near sharp color edges, the
       values of these images can differ more.

    .. versionadded:: 0.10.0
       The ``storage`` argument.

    .. versionchanged:: 0.10.0
       Still WebP images are decoded with libwebp instead of FFmpeg, when the
       output is the default RGB24 (``filter_desc``, ``demux_config`` and
       ``decode_config`` at their defaults) and the source is in memory or is
       a path ending with ``.webp``. Decoding is faster, especially for
       lossless images. The output of lossless images does not change. The
       output of lossy images is the same as libwebp's, and it
       can differ from that of FFmpeg near sharp color edges, because libwebp
       interpolates the chroma samples. The buffer has no metadata
       (``metadata`` is ``None``). To decode with FFmpeg, set the environment
       variable ``SPDL_USE_LIBWEBP=0`` before the first WebP image is loaded.

    Args:
        src, demux_config: See :py:func:`~spdl.io.demux_video`.
        decode_config, filter_desc: See :py:func:`~spdl.io.decode_packets`.
        device_config: See :py:func:`~spdl.io.transfer_buffer`.
            Providing this argument will move the buffer to CUDA device.
        name: Optional custom name for the source. Used in error messages to
            provide better context when demuxing fails.
        storage: *Optional:* The memory of the buffer: a storage object or a
            writable, C-contiguous ``memoryview``, as
            :py:func:`~spdl.io.convert_frames` takes. The buffer starts at
            the first byte of the storage. If the storage is larger than the
            buffer, the buffer views only the bytes that it uses, and the
            other bytes of the storage do not change. A storage that is
            smaller than the buffer raises ``ValueError``. With
            ``device_config``, the buffer is written into the storage, then
            transferred.

    Returns:
        Buffer object.

    See Also:
        - :doc:`../io/basic` - High-level loading functions documentation
        - :doc:`../io/decoding_overview` - Understanding the decoding pipeline
        - :doc:`../io/filtering` - Customizing output with filters
    """
    buffer = _load_webp(
        src, demux_config, decode_config, filter_desc, device_config, storage
    )
    if buffer is not None:
        return buffer
    _core.log_api_usage_once("spdl.io.load_image")
    _check_no_overlap([src], storage)

    packets = _core.demux_image(src, demux_config=demux_config, name=name)
    return _load_packets(
        packets,
        decode_config=decode_config,
        filter_desc=filter_desc,
        device_config=device_config,
        storage=storage,
    )


def _load_webp(
    src: "SourceType",
    demux_config: "DemuxConfig | None",
    decode_config: "DecodeConfig | None",
    filter_desc: str | None,
    device_config: "CUDAConfig | None",
    storage: "CPUStorage | memoryview | None",
) -> "CPUBuffer | CUDABuffer | None":
    """Decode a still WebP image with libwebp, when the output is the default
    RGB24. ``None`` when FFmpeg decodes the source (see `_webp.load_webp`)."""
    if (
        demux_config is not None
        or decode_config is not None
        or filter_desc != _FILTER_DESC_DEFAULT
    ):
        return None
    buffer = _webp.load_webp(src, storage)
    if buffer is None:
        return None
    _core.log_api_usage_once("spdl.io.load_image")
    if device_config is not None:
        return _core.transfer_buffer(buffer, device_config=device_config)
    return buffer


################################################################################
#
################################################################################


# The bytes per pixel of the buffer of each pixel format (see `convert_frames`).
_BYTES_PER_PIXEL: dict[str, float] = {
    "rgb24": 3,
    "rgba": 4,
    "gray": 1,
    "gray16le": 2,
    "gray16be": 2,
    "yuv444p": 3,
    "yuv420p": 1.5,
    "nv12": 1.5,
    "yuv422p": 2,
}


def _frame_bytes(
    width: int | None, height: int | None, pix_fmt: str | None
) -> int | None:
    """The bytes of a frame of the buffer, if the arguments give them."""
    if width is None or height is None or pix_fmt not in _BYTES_PER_PIXEL:
        return None
    return int(width * height * _BYTES_PER_PIXEL[pix_fmt])


def _get_err_msg(src: "SourceType", err: Exception) -> str:
    match type(src):
        case builtins.bytes:
            src_ = f"bytes object at {id(src)}"
        case _:
            src_ = f"'{str(src)}'"
    return f"Failed to decode an image from {src_}: {err}."


def _decode(
    src: "SourceType",
    demux_config: "DemuxConfig | None",
    decode_config: "DecodeConfig | None",
    filter_desc: str | None,
) -> "_libspdl.ImageFrames":
    pkts = _core.demux_image(src, demux_config=demux_config)
    return _core.decode_packets(
        pkts, decode_config=decode_config, filter_desc=filter_desc
    )


@overload
def load_image_batch(
    srcs: Sequence["SourceType"],
    *,
    width: int | None,
    height: int | None,
    pix_fmt: str | None = "rgb24",
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: None = None,
    storage: "CPUStorage | memoryview | None" = None,
    strict: bool = True,
) -> "CPUBuffer": ...


@overload
def load_image_batch(
    srcs: Sequence["SourceType"],
    *,
    width: int | None,
    height: int | None,
    pix_fmt: str | None = "rgb24",
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig",
    storage: "CPUStorage | memoryview | None" = None,
    strict: bool = True,
) -> "CUDABuffer": ...


@_fuse.fuse(cache=True, sources=("srcs", "storage"))
def load_image_batch(
    srcs: Sequence["SourceType"],
    *,
    width: int | None,
    height: int | None,
    pix_fmt: str | None = "rgb24",
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    device_config: "CUDAConfig | None" = None,
    storage: "CPUStorage | memoryview | None" = None,
    strict: bool = True,
) -> "CPUBuffer | CUDABuffer":
    """Batch load images.

    This function combines :py:func:`~spdl.io.demux_image`,
    :py:func:`~spdl.io.decode_packets`, :py:func:`~spdl.io.convert_frames`,
    and optionally, :py:func:`~spdl.io.transfer_buffer`, to produce
    buffer object from source in one step.

    .. versionchanged:: 0.8.0
       Removed unused arbitrary keyword arguments.

    .. versionchanged:: 0.10.0
       The IO operations are executed with :py:func:`~spdl.io.fuse`, that is,
       in one native call, and the recorded program is cached for each
       combination of the arguments other than the source. If decoding fails,
       the function runs again without fusion to raise the error, so the
       source is decoded twice.
       With ``strict=False``, the images are decoded without fusion, so that
       the images that fail to decode can be skipped.

       A ``storage`` that is too small raises ``ValueError`` (was
       ``RuntimeError``). When the arguments give the size of the buffer,
       the size of ``storage`` is checked before decoding (see
       ``storage``). Before, it was checked after decoding all the images.

       ``storage`` also takes a writable ``memoryview``.

       The RGB24 output of 8-bit JPEG images (4:2:0 and 4:2:2) that are not
       resized comes from SPDL's SIMD YUV-to-RGB kernel, not from the filter
       graph. The values can differ by up to 3 from version 0.9.0. Images
       with an odd width or height (4:2:0), or an odd width (4:2:2), also
       use the kernel. The kernel uses the nearest chroma sample, so near
       sharp color edges, the values of these images can differ more.

    Args:
        srcs: List of source identifiers.

        width: *Optional:* Resize the frame.

        height: *Optional:* Resize the frame.

        pix_fmt:
            *Optional:* The output pixel format.

        demux_config:
            *Optional:* Demux configuration passed to
            :py:func:`~spdl.io.demux_image`.

        decode_config:
            *Optional:* Decode configuration passed to
            :py:func:`~spdl.io.decode_packets`.

        filter_desc:
            *Optional:* Filter description passed to
            :py:func:`~spdl.io.decode_packets`.

        device_config:
            *Optional:* The CUDA device passed to
            :py:func:`~spdl.io.transfer_buffer`.
            Providing this argument will move the resulting buffer to
            the CUDA device.

        storage:
            *Optional:* The memory of the buffer: a storage object or a
            writable, C-contiguous ``memoryview``, as
            :py:func:`~spdl.io.convert_frames` takes. The buffer starts at
            the first byte of the storage. If the storage is larger than the
            buffer, the buffer views only the bytes that it uses, and the
            other bytes of the storage do not change. A storage that is
            smaller than the buffer raises ``ValueError``.

            The size is checked before decoding when the arguments give the
            size of the buffer: the default ``filter_desc``, ``width`` and
            ``height``, and one of these ``pix_fmt`` values: ``"rgb24"``,
            ``"rgba"``, ``"gray"``, ``"gray16le"``, ``"gray16be"``,
            ``"yuv444p"``, ``"yuv420p"``, ``"nv12"`` or ``"yuv422p"``. The
            buffer then needs ``len(srcs) * width * height * B`` bytes,
            where ``B`` is the number of bytes per pixel of ``pix_fmt``.
            Otherwise, the size is checked after decoding.

        strict:
            *Optional:* If True, raise an error if any of the images failed to load.

    Returns:
        A buffer object.

    Raises:
        ValueError: ``srcs`` is empty, or ``storage`` is smaller than the
            buffer.

    .. admonition: Example

        >>> srcs = [
        ...     "sample1.jpg",
        ...     "sample2.png",
        ... ]
        >>> buffer = load_image_batch(
        ...     srcs,
        ...     width=124,
        ...     height=96,
        ...     pix_fmt="rgb24",
        ... )
        >>> array = spdl.io.to_numpy(buffer)
        >>> # An array with shape HWC==[2, 96, 124, 3]
        >>>
    """
    _core.log_api_usage_once("spdl.io.load_image_batch")

    if not srcs:
        raise ValueError("`srcs` must not be empty.")

    sized = filter_desc == _FILTER_DESC_DEFAULT
    if sized:
        filter_desc = _preprocessing.get_video_filter_desc(
            scale_width=width,
            scale_height=height,
            pix_fmt=pix_fmt,
        )

    _check_no_overlap(srcs, storage)
    storage = _core._resolve_storage(storage)
    # The default filter gives the size of the buffer.
    if sized and (frame_bytes := _frame_bytes(width, height, pix_fmt)) is not None:
        _core._check_storage_size(storage, len(srcs) * frame_bytes)

    traced = _fuse._is_traced(srcs)
    if traced and not strict:
        _fuse._fallback("Skipping images that fail to decode (`strict=False`)")
    if strict and (traced or _fuse._active_graph() is not None):
        frames = [_decode(s, demux_config, decode_config, filter_desc) for s in srcs]
    else:
        frames = []
        # Decode eagerly to skip the images that fail to decode.
        with _fuse._suspend():
            for src in srcs:
                try:
                    frame = _decode(src, demux_config, decode_config, filter_desc)
                except Exception as err:
                    _LG.error(_get_err_msg(src, err))
                else:
                    frames.append(frame)

    if strict and len(frames) != len(srcs):
        raise RuntimeError("Failed to load some images.")

    if not frames:
        raise RuntimeError("Failed to load all the images.")

    cpu_buffer = _core.convert_frames(frames, storage=storage)

    if device_config is not None:
        return _core.transfer_buffer(cpu_buffer, device_config=device_config)

    return cpu_buffer


def _get_bytes(
    srcs: Sequence[str | bytes | memoryview],
) -> list[memoryview]:
    ret: list[memoryview] = []
    for src in srcs:
        if isinstance(src, (bytes, memoryview)):
            ret.append(memoryview(src))
        elif isinstance(src, str):
            with open(src, "rb") as f:
                ret.append(memoryview(f.read()))
        else:
            raise TypeError(
                f"Source must be `str` (path), `bytes` (data),"
                f" or `memoryview`. Found: {type(src)}"
            )
    return ret


def load_image_batch_nvjpeg(
    srcs: Sequence[str | bytes | memoryview],
    *,
    device_config: "CUDAConfig",
    width: int | None = None,
    height: int | None = None,
    pix_fmt: str = "rgb",
) -> "CUDABuffer":
    """**[Experimental]** Batch load images with nvJPEG.

    This function decodes images using nvJPEG and resizes them with a CUDA
    kernel. If the GPU has hardware JPEG decoders, the images are decoded with
    them. If not, the images are decoded with the CUDA implementation of nvJPEG
    (CUDA kernels on the GPU), one at a time, which is slower. It uses the :py:class:`CudaJpegDecoders` that SPDL shares for
    each GPU.

    .. versionchanged:: 0.10.0
       ``width`` and ``height`` are optional (were required).

    .. versionchanged:: 0.10.0
       The images are resized with a CUDA kernel of SPDL (was NPP's Lanczos
       interpolation). An axis that becomes smaller uses area interpolation,
       and an axis that becomes larger uses linear interpolation. The pixel
       values are slightly different.

    Args:
        srcs: Input images.
        device_config: The CUDA device to use for decoding images.
            For better throughput, pass PyTorch's caching allocator with
            the ``allocator`` argument of :py:func:`spdl.io.cuda_config`.
            The default allocator waits for the device each time it frees
            memory.
        width, height: *Optional:* Resize the images to this size.
            Give both or neither. If not given, all the images must have
            the same size.

        pix_fmt:
            *Optional:* Change the format of the pixel.

    Returns:
        A buffer object. Shape is ``[N, C, H, W]``
        (``[N, H, W, C]`` for ``"rgb24"`` and ``"bgr24"``).

    Raises:
        RuntimeError: If ``width`` and ``height`` are not given and
            the images do not have the same size.
    """
    _core.log_api_usage_once("spdl.io.load_image_batch_nvjpeg")

    srcs_ = _get_bytes(srcs)
    return _core.decode_image_nvjpeg(
        srcs_,
        scale_width=-1 if width is None else width,
        scale_height=-1 if height is None else height,
        device_config=device_config,
        pix_fmt=pix_fmt,
    )


def _packet_stream(
    demuxer: "_core.Demuxer", num_frames: int
) -> "Iterator[_core.VideoPackets]":
    codec = demuxer.video_codec

    bsf = (
        _core.BSF(codec, f"{codec.name}_mp4toannexb")
        if codec.name in ("h264", "hevc")
        else None
    )

    # Use streaming_demux with video stream index
    packet_stream = demuxer.streaming_demux(
        demuxer.video_stream_index, num_packets=num_frames
    )

    for packets in packet_stream:
        # Apply bitstream filter if needed
        if bsf is None:
            yield packets  # type: ignore[misc]
        elif filtered := bsf.filter(packets):  # type: ignore[arg-type]
            yield filtered

    # Flush BSF if needed
    if bsf is not None:
        if flushed := bsf.flush():
            # Decode flushed packets and yield remaining batches
            yield flushed


def streaming_load_video_nvdec(
    src: "SourceType",
    device_config: "CUDAConfig",
    *,
    num_frames: int,
    post_processing_params: Mapping[str, int | bool | str] | None = None,
    use_cache: bool = True,
) -> "Iterator[CUDABuffer]":
    """Load video from source chunk by chunk using NVDEC.

    .. seealso::

       - :py:mod:`streaming_nvdec_decoding`: Demonstrates how to
         decode a long video using NVDEC.

    Args:
        src: The source URI. Passed to :py:class:`Demuxer`.

        device_config: The CUDA device config.
            See :py:class:`NvDecDecoder` for details.

        num_frames: The number of frames per batch.

        post_processing_params: The post processing parameters
            passed to :py:meth:`NvDecDecoder.init_decoder`: crop, scale and
            ``odd_size``.

        use_cache: Has no effect. The decoders are shared per device and
            reused across calls.

    Yields:
        CUDA buffers in batches of ``num_frames``.
        Each yielded CUDA buffer contains ``num_frames`` frames in NV12 format.
        The shape is ``(num_frames, height + height // 2, width)``.
        The bottom one-third contains interleaved UV plane,
        and the top part contains the Y plane.

        Use :py:func:`nv12_to_rgb` or :py:func:`nv12_to_bgr`
        to convert to RGB frames.

    .. versionchanged:: 0.2.0

       The return type was changed from a list of CUDABuffer (single frames) to
       a single CUDABuffer (a batch of frames).

    .. versionchanged:: 0.10.0

       The decoding runs on the decoders of the GPU that
       :py:func:`cuda_video_decoders` uses. ``use_cache`` has no effect.
       ``post_processing_params`` accepts ``odd_size``. The frames of
       decode-only packets (for example, at the start of an MP4 file cut with
       stream copy) are not output.
    """
    _core.log_api_usage_once("spdl.io.streaming_load_video_nvdec")

    demuxer = _core.Demuxer(src)
    yield from _cuda_video_decoders._streaming_decode_batches(
        device_config,
        demuxer.video_codec,
        _packet_stream(demuxer, num_frames),
        num_frames,
        **(post_processing_params if post_processing_params is not None else {}),
    )


################################################################################
# Streaming
################################################################################


def _streaming_load(
    media: str,
    loader: type,
    src: "SourceType",
    num_frames: int,
    demux_config: "DemuxConfig | None",
    decode_config: "DecodeConfig | None",
    filter_desc: str | None,
    storage: "CPUStorage | memoryview | None",
    name: str | None,
) -> "Iterator[CPUBuffer]":
    return loader(
        _resolve_src(src),
        num_frames,
        demux_config=demux_config,
        decode_config=decode_config,
        filter_desc=(
            None
            if filter_desc is None
            else _core._resolve_filter_body(filter_desc, media)
        ),
        storage=_core._resolve_storage(storage),
        name=name,
    )


def streaming_load_video(
    src: "SourceType",
    num_frames: int,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    storage: "CPUStorage | memoryview | None" = None,
    name: str | None = None,
) -> "Iterator[CPUBuffer]":
    """Load video chunk by chunk.

    Returns an iterator of buffers of ``num_frames`` frames each (the last one
    can have fewer). Each step of the iteration demuxes and decodes as many
    packets as needed, applies the filter and converts the frames, in one
    native call, so it waits for the GIL once per chunk. This is the
    streaming counterpart of :py:func:`load_video`, for videos too long to
    decode at once.

    The equivalent with streaming demuxing and decoding in Python
    (:py:meth:`Demuxer.streaming_demux`, :py:class:`Decoder`,
    :py:func:`convert_frames`) makes a native call for each step, and the
    chunks follow the demuxed packets rather than ``num_frames``.

    Private for now; not part of the public API.

    Args:
        src: Source identifier, such as path, URL or in-memory data.
        num_frames: The number of frames in a chunk.
        demux_config: *Optional:* Demux configuration passed to
            :py:class:`Demuxer`.
        decode_config: *Optional:* Decode configuration passed to
            :py:class:`Decoder`.
        filter_desc: *Optional:* Filter description passed to
            :py:class:`Decoder`. See :py:func:`load_video`.
        storage: *Optional:* The memory of the buffers (a storage object or
            a writable ``memoryview``), as :py:func:`convert_frames` takes.
            Every buffer starts at the first byte of the storage, and is valid
            until the next chunk. If the storage is larger than a buffer, the
            buffer views only the bytes that it uses, and the other bytes of
            the storage do not change. A storage that is smaller than a chunk
            raises ``ValueError``.
        name: *Optional:* Override the source name used in error messages.

    Returns:
        An iterator of buffers with shape ``[num_frames, height, width,
        channel]`` (for the default filter).

    .. admonition:: Example

       .. code-block::

          for buffer in streaming_load_video("sample.mp4", 32):
              frames = spdl.io.to_torch(buffer)  # [32, H, W, 3]
    """
    _core.log_api_usage_once("spdl.io.streaming_load_video")
    return _streaming_load(
        "video",
        _libspdl.StreamingVideoLoader,
        src,
        num_frames,
        demux_config,
        decode_config,
        filter_desc,
        storage,
        name,
    )


def streaming_load_audio(
    src: "SourceType",
    num_frames: int,
    *,
    demux_config: "DemuxConfig | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
    storage: "CPUStorage | memoryview | None" = None,
    name: str | None = None,
) -> "Iterator[CPUBuffer]":
    """Load audio chunk by chunk.

    Returns an iterator of buffers of ``num_frames`` audio frames each (the
    last one can have fewer). An audio frame is a unit of decoded samples,
    whose size depends on the codec. To fix the number of samples per chunk,
    add ``asetnsamples`` to the filter, e.g.
    ``get_audio_filter_desc(...) + ",asetnsamples=n=1024:p=0"`` for chunks of
    ``num_frames * 1024`` samples. Each step of the iteration demuxes,
    decodes, filters and converts in one native call, like
    ``streaming_load_video``. Private for now; not part of the public API.

    Args:
        src: Source identifier, such as path, URL or in-memory data.
        num_frames: The number of audio frames in a chunk.
        demux_config: *Optional:* Demux configuration passed to
            :py:class:`Demuxer`.
        decode_config: *Optional:* Decode configuration passed to
            :py:class:`Decoder`.
        filter_desc: *Optional:* Filter description passed to
            :py:class:`Decoder`. See :py:func:`load_audio`.
        storage: *Optional:* The memory of the buffers (a storage object or
            a writable ``memoryview``), as :py:func:`convert_frames` takes.
            Every buffer starts at the first byte of the storage, and is valid
            until the next chunk. If the storage is larger than a buffer, the
            buffer views only the bytes that it uses, and the other bytes of
            the storage do not change. A storage that is smaller than a chunk
            raises ``ValueError``.
        name: *Optional:* Override the source name used in error messages.

    Returns:
        An iterator of buffers with shape ``[num_channels, num_samples]``
        (for the default filter, which outputs planar samples).

    .. admonition:: Example

       .. code-block::

          desc = spdl.io.get_audio_filter_desc() + ",asetnsamples=n=1024:p=0"
          for buffer in streaming_load_audio(
              "sample.wav", 16, filter_desc=desc
          ):
              samples = spdl.io.to_torch(buffer)  # [num_channels, 16 * 1024]
    """
    _core.log_api_usage_once("spdl.io.streaming_load_audio")
    return _streaming_load(
        "audio",
        _libspdl.StreamingAudioLoader,
        src,
        num_frames,
        demux_config,
        decode_config,
        filter_desc,
        storage,
        name,
    )


################################################################################
# Sample decode
################################################################################


def sample_decode_video(
    packets: "VideoPackets",
    indices: "IndexLike | None" = None,
    *,
    sampling_config: "SamplingConfig | IndexLike | None" = None,
    decode_config: "DecodeConfig | None" = None,
    filter_desc: str | None = _FILTER_DESC_DEFAULT,
) -> "list[ImageFrames]":
    """Decode specified frames from the packets.

    This function decodes the input video packets and returns the frames
    that ``sampling_config`` selects: all (:py:class:`AllFrames`), by index
    (:py:class:`IndexSampling`, or a plain list of indices), by time
    (:py:class:`TimestampSampling`) or as clips (:py:class:`ClipSampling`),
    with the same selection as :py:meth:`CudaVideoDecoders.sample_decode`. Every
    config selects on a timeline: the frames of the video, or ticks at a
    ``frame_rate``, trimmed to ``start`` and ``end``. Internally, it splits
    the packets into
    smaller set of packets and decode the minimum number of frames to
    retrieve the specified frames. H.264 recovery-point keyframes retain
    their preceding dependencies; only verified IDR packets (with their
    parameter sets, when the packets carry them in band) start a new decoding
    group. Uncertain framing or parameter-set updates retain a larger group.
    Leading pictures, which are decoded after a keyframe but presented before
    it (e.g. the RASL pictures of HEVC open GOPs), are decoded with the group
    before the keyframe.

    Within a group, decoding stops after the last selected frame, and H.264
    pictures that are neither selected nor referenced by another picture are
    not decoded. Only the selected frames go through ``filter_desc``, each
    once, in display order. Filters that process each frame on their own (the
    default pixel format conversion, ``scale``, ``crop``, ``pad``, ...) give
    the same frames as filtering the whole video and selecting. Other filters
    (temporal ones, frame-rate and trimming filters such as ``fps`` and
    ``trim``, or unknown ones) emit a ``UserWarning`` and see only the
    selected frames; use ``frame_rate``, ``start`` and ``end`` of the
    sampling config to resample or trim. See :ref:`decoding-selected-frames`.

    In a function fused with :py:func:`~spdl.io.fuse`,
    ``sample_decode_video(demux_video(src), ...)`` reads only the groups that
    it decodes, when nothing else uses the packets: for MP4 and MOV with a
    complete sample index, demuxing reads only the metadata of the packets,
    and decoding reads only the payloads of the decoded groups. Other sources
    are demuxed in full. The frames are the same. See
    :ref:`sample-decoding-from-source`.

    .. versionchanged:: 0.10.0
       H.264 pictures that are neither selected nor referenced are not
       decoded. Fused with ``demux_video``, only the decoded groups are read.

    .. mermaid::

       block-beta
         columns 15
           A["Input Packets"]:15

           space:15

           block:B1:3
             columns 3
             P1["1"] P2["2"] P3["3"]
           end
           block:B2:3
             columns 3
             P4["4"] P5["5"] P6["6"]
           end
           block:B3:3
             columns 3
             P7["7"] P8["8"] P9["9"]
           end
           block:B4:3
             columns 3
             P10["10"] P11["11"] P12["12"]
           end
           block:B5:3
             columns 3
             P13["13"] P14["14"] P15["15"]
           end

           space:15

           block:d1:3
             columns 3
             F1["Frame 1"] space:2
           end
           space:3
           block:d2:3
             columns 3
             F7["Frame 7"] F8["Frame 8"] space
           end
           space:3
           block:d3:3
             columns 3
             F13["Frame 13"] F14["Frame 14"] F15["Frame 15"]
           end

           space:15

           space:6
           block:out:3
             columns 3
             O1["Frame 1"] O8["Frame 8"] O15["Frame 15"]
           end
           space:6
           A -- "Split 1" --> B1
           A -- "Split 2" --> B2
           A -- "Split 3" --> B3
           A -- "Split 4" --> B4
           A -- "Split 5" --> B5

           B1 -- "Decode 1" --> d1
           B3 -- "Decode 3" --> d2
           B5 -- "Decode 5" --> d3

           F1 --> O1
           F8 --> O8
           F15 --> O15


    Example:
        .. code-block:: python

           # Frames 0, 30 and 60.
           frames = spdl.io.sample_decode_video(packets, sampling_config=[0, 30, 60])
           # The frames displayed at 1.0 and 2.5 seconds.
           frames = spdl.io.sample_decode_video(
               packets, sampling_config=spdl.io.TimestampSampling([1.0, 2.5]))
           # 4 random clips of 8 frames: 32 frames, clip by clip.
           frames = spdl.io.sample_decode_video(
               packets, sampling_config=spdl.io.ClipSampling(4, 8, seed=0))
           # The video resampled to 15 frames per second, from 2 to 5 seconds.
           frames = spdl.io.sample_decode_video(
               packets,
               sampling_config=spdl.io.AllFrames(frame_rate=15, start=2.0, end=5.0),
           )

    Args:
        packets: The input video packets.
        indices: *Deprecated:* use ``sampling_config``. Indices of the frames
            to decode, as :py:class:`IndexSampling`.

            .. deprecated:: 0.10.0
               Use ``sampling_config`` instead.

        sampling_config: The frames to decode (keyword only):
            :py:class:`AllFrames`, :py:class:`IndexSampling`,
            :py:class:`TimestampSampling`, :py:class:`ClipSampling`, or a
            sequence of frame indices. Each frame is decoded once; a frame
            output several times (a repeated index or time, overlapping
            clips, a tick rate above the frame rate) is a copy.

            .. versionadded:: 0.10.0

        decode_config:
            *Optional:* Decode config.
            See :py:func:`~spdl.io.decode_config`.
        filter_desc: *Optional:* Filter description, applied to the
            selected frames. See :py:func:`~spdl.io.decode_packets` for
            detail. Filters that do not process each frame on their own emit
            a ``UserWarning`` (see above).

    Returns:
        The selected frames, in the order of ``sampling_config``. (If a
        filter changes the number of frames, the frames it outputs.)

    Raises:
        ValueError: Neither ``sampling_config`` nor ``indices`` is given, or
            both are; or the selection is invalid (an empty list, a
            non-finite time, a timeline with no frame or too short for a
            clip).
        IndexError: An index is beyond the timeline, or a time is outside of
            it.

    .. versionchanged:: 0.10.0
       Indices can be in any order and can repeat, and the frames are output
       in the order of the selection. Before, the indices had to be unique
       and in ascending order.

       Only the selected frames go through ``filter_desc``. Before, the
       filter received all the decoded frames of each decoding group. Thus,
       the output of a filter that does not process each frame on its own
       can change.

       Decode-only packets (for example, at the start of an MP4 file cut
       with stream copy) do not count as frames. Before, each packet counted
       as a frame, so in such files an index selected a different frame.
    """
    _core.log_api_usage_once("spdl.io.sample_decode_video")
    if indices is not None:
        if sampling_config is not None:
            raise ValueError("`indices` and `sampling_config` are mutually exclusive.")
        warnings.warn(
            "`indices` is deprecated. Use `sampling_config=` instead "
            "(e.g. `sampling_config=[0, 30, 60]`).",
            DeprecationWarning,
            stacklevel=2,
        )
        sampling_config = indices
    if sampling_config is None:
        raise ValueError("`sampling_config` is required.")
    config = _sampling._as_config(sampling_config)
    if filter_desc == _FILTER_DESC_DEFAULT:
        filter_desc = _preprocessing.get_video_filter_desc()
    _sampling._check_filters(filter_desc, stacklevel=2)

    packets = _fuse._unwrap_materialized(packets)
    if _fuse._is_symbol(packets):
        # The selection is resolved natively when the packets are known. When
        # the number of frames is known without them, and the filter keeps it,
        # there is one output per frame. Otherwise, with `AllFrames`, the
        # output is the list of all the frames, of any number. With other
        # configs, the packets are needed.
        num_frames = _sampling._num_selected(config)
        if num_frames is None or (
            filter_desc is None or _sampling._is_per_frame(filter_desc)
        ):
            return _fuse._record_sample_decode(
                packets,
                _sampling._native_args(config),
                num_frames,
                filter_desc=filter_desc,
                decode_config=decode_config,
                optimized=_core._SAMPLE_DECODE_ENABLED,
            )
        packets = cast("VideoPackets", _fuse._actual(packets, unrecorded=True))

    selected = _sampling._resolve_sampling(packets, config)
    if filter_desc is not None:
        assert (codec := packets.codec) is not None
        filter_desc = _core._resolve_filter_graph(filter_desc, codec)
    enabled = _core._SAMPLE_DECODE_ENABLED
    frames = _libspdl._decode_frames_at(
        packets,
        selected,
        decode_config=decode_config,
        filter_desc=filter_desc,
        h264_idr_split=enabled,
        selected=enabled,
    )
    return [frames[i] for i in range(len(frames))]


def save_image(
    path: str | Path,
    data: "Array | Tensor",
    pix_fmt: str = "rgb24",
    *,
    bit_rate: int = -1,
    compression_level: int = -1,
    qscale: int = -1,
    gop_size: int = -1,
    max_b_frames: int = -1,
    colorspace: str | None = None,
    color_primaries: str | None = None,
    color_trc: str | None = None,
    encode_config: "WebPEncodeConfig | None" = None,
) -> None:
    """Save the given image tensor.

    A path that ends with ``.webp`` (in any case) is saved as WebP with
    libwebp, with the same encoder as :py:func:`encode_image`. ``pix_fmt``
    must be ``"rgb24"`` (``(height, width, 3)``) or ``"rgba"``
    (``(height, width, 4)``), and the data 8-bit unsigned integers.
    ``encode_config`` (from :py:func:`webp_encode_config`) configures the
    encoder; the FFmpeg arguments (``bit_rate`` to ``color_trc``) do not
    apply. To save many WebP images, use :py:func:`save_images`.

    Other paths are saved with FFmpeg.

    .. note::

       For other formats than WebP, the current implementation only supports
       writing data without changing the pixel format. If you need to apply
       preprocessing including pixel format conversion or rescaling, then
       construct such pipeline using :py:class:`FilterGraph` and
       :py:class:`Muxer`.

    Args:
        path: The output path
        data: The data to write.
            The shape must be one of the following and must match the
            value of ``pix_fmt``.

            - ``"rgb24"``, ``"bgr24"``: ``(height, width, channel==3)``
            - ``"gray"``, ``"gray16be"``: ``(height, width)``
            - ``"yuv444p"``: ``(channel==3, height, width)``

            If writing ``"gray16be"``, the dtype must be 16-bit signed integer.
            Otherwise it must be 8-bit unsigned integer.

        pix_fmt: The pixel format used to write data.
            Supported values are, ``"rgb24"``, ``"bgr24"``, ``"gray"``,
            ``"gray16be"``, ``"gray16le"``, ``"gray"``, ``"yuv444p"``.

        **kwargs: Extra arguments passed to :py:func:`video_encode_config`.
            They do not apply to WebP.

        encode_config: WebP only. The configuration of the encoder, from
            :py:func:`webp_encode_config`. The default encodes without loss,
            as fast as possible.

    Raises:
        ValueError: If an argument does not apply to the format of the path.
        RuntimeError: If the path ends with ``.webp`` and SPDL is built
            without libwebp.

    .. versionchanged:: 0.10.0
       Paths that end with ``.webp`` are encoded with libwebp, from RGB and
       RGBA data, configured with ``encode_config``. Before, they were
       encoded with FFmpeg, which fails when FFmpeg has no WebP encoder (as
       in most builds) and for RGB data.
    """
    ffmpeg_args = {
        "bit_rate": bit_rate != -1,
        "compression_level": compression_level != -1,
        "qscale": qscale != -1,
        "gop_size": gop_size != -1,
        "max_b_frames": max_b_frames != -1,
        "colorspace": colorspace is not None,
        "color_primaries": color_primaries is not None,
        "color_trc": color_trc is not None,
    }
    if _image_encoding._is_webp_path(path):
        if given := [k for k, v in ffmpeg_args.items() if v]:
            raise ValueError(
                "These arguments do not apply to WebP: "
                + ", ".join(f"`{k}`" for k in given)
            )
        channels = {"rgb24": 3, "rgba": 4}.get(pix_fmt)
        if channels is None:
            raise ValueError(
                f'For WebP, `pix_fmt` must be "rgb24" or "rgba". Found: "{pix_fmt}"'
            )
        _image_encoding._save_webp(path, data, channels, encode_config)
        return

    if encode_config is not None:
        raise ValueError(
            "`encode_config` applies to WebP only (a path that ends with "
            f'".webp"). Found: "{path}"'
        )

    match pix_fmt:
        case "rgb24" | "bgr24":
            if data.ndim != 3 or data.shape[2] != 3:
                raise ValueError(
                    f"The input shape must be [H, W, C==3]. Found: {data.shape}"
                )
            if data.dtype.itemsize != 1:
                raise ValueError(f"The input dtype must be 8bit. Found: {data.dtype}")

            height, width = data.shape[:2]

        case "gray":
            if data.ndim != 2:
                raise ValueError(f"The input shape must be [H, W]. Found: {data.shape}")
            if data.dtype.itemsize != 1:
                raise ValueError(f"The input dtype must be 8bit. Found: {data.dtype}")

            height, width = data.shape[:2]

        case "gray16" | "gray16be" | "gray16le":
            if data.ndim != 2:
                raise ValueError(f"The input shape must be [H, W]. Found: {data.shape}")
            if data.dtype.itemsize != 2:
                raise ValueError(f"The input dtype must be 16-bit. Found: {data.dtype}")

            height, width = data.shape[:2]

        case "yuv444p":
            if data.ndim != 3 or data.shape[0] != 3:
                raise ValueError(
                    f"The input shape must be [C==3, H, W]. Found: {data.shape}"
                )
            if data.dtype.itemsize != 1:
                raise ValueError(f"The input dtype must be 8bit. Found: {data.dtype}")

            height, width = data.shape[1:]

        case _:
            raise ValueError(f"Unsupported pix_fmt: {pix_fmt}")

    muxer = _core.Muxer(path)
    encoder = muxer.add_encode_stream(
        config=_config.video_encode_config(
            height=height,
            width=width,
            frame_rate=(1, 1),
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
    )

    with muxer.open() as muxer:
        frames = _core.create_reference_video_frame(
            data[None, ...], pix_fmt=pix_fmt, frame_rate=(1, 1), pts=0
        )

        if (packets := encoder.encode(frames)) is not None:
            muxer.write(0, packets)
        if (packets := encoder.flush()) is not None:
            muxer.write(0, packets)
