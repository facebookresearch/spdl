# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What the hardware decoders of a GPU support.

Each function loads the extension of its decoder only when it is called.
"""

from dataclasses import dataclass

__all__ = [
    "NvJpegCaps",
    "VideoDecoderCaps",
    "get_nvdec_caps",
    "get_nvjpeg_caps",
    "get_rocm_decoder_caps",
]


@dataclass(frozen=True)
class VideoDecoderCaps:
    """What the video decoder of a GPU supports for one combination of codec,
    chroma format and bit depth.

    ``print`` shows it on one line.

    .. versionadded:: 0.10.0
    """

    codec: str
    """The FFmpeg name of the codec, such as ``"h264"`` or ``"hevc"``.

    It is the same as the ``name`` of the codec of the packets that
    :py:func:`spdl.io.demux_video` returns."""

    chroma_format: str
    """``"4:0:0"`` (gray), ``"4:2:0"``, ``"4:2:2"`` or ``"4:4:4"``."""

    bit_depth: int
    """The bit depth of the samples: 8, 10 or 12."""

    supported: bool
    """The hardware can decode it."""

    spdl_supported: bool
    """SPDL sends it to this decoder: the hardware can decode it, and SPDL
    converts one of its output formats. A stream must also be within the size
    limits below. SPDL decodes other streams on the CPU, or raises an error."""

    num_engines: int
    """The number of decoder engines of the GPU."""

    min_width: int | None
    """The minimum width, or ``None`` if the driver does not report it."""

    min_height: int | None
    """The minimum height, or ``None`` if the driver does not report it."""

    max_width: int | None
    """The maximum width, or ``None`` if the driver does not report it."""

    max_height: int | None
    """The maximum height, or ``None`` if the driver does not report it."""

    max_macroblocks: int | None
    """The maximum number of 16x16 macroblocks of a picture, or ``None`` if the
    driver does not report it."""

    output_formats: tuple[str, ...]
    """The formats that the decoder writes the frames in, such as ``"NV12"``
    (8-bit 4:2:0) and ``"P016"`` (16-bit 4:2:0)."""

    def __str__(self) -> str:
        name = f"{self.codec} {self.chroma_format} {self.bit_depth}-bit"
        if not self.supported:
            return f"{name}: not supported"
        size = _size_range(
            self.min_width, self.min_height, self.max_width, self.max_height
        )
        mbs = (
            ""
            if self.max_macroblocks is None
            else f", at most {self.max_macroblocks} macroblocks"
        )
        formats = ", ".join(self.output_formats) or "-"
        spdl = "SPDL uses it" if self.spdl_supported else "SPDL does not use it"
        return (
            f"{name}: {spdl}; {_count(self.num_engines, 'engine')}, "
            f"{size}{mbs}; "
            f"output: {formats}"
        )


def _count(n: int | None, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _size_range(
    min_width: int | None,
    min_height: int | None,
    max_width: int | None,
    max_height: int | None,
) -> str:
    has_min = min_width is not None and min_height is not None
    has_max = max_width is not None and max_height is not None
    if has_min and has_max:
        return f"{min_width}x{min_height} to {max_width}x{max_height}"
    if has_max:
        return f"up to {max_width}x{max_height}"
    if has_min:
        return f"from {min_width}x{min_height}"
    return "size limits not reported"


def get_nvdec_caps(device_index: int = 0) -> list[VideoDecoderCaps]:
    """Get what the video decoder (NVDEC) of a GPU supports.

    Use it to check whether :py:func:`spdl.io.cuda_video_decoders` can decode
    a kind of video on the GPU, before sending data there.

    There is one record for each codec that SPDL sends to the GPU, in each
    chroma format and bit depth. A codec that is not in the list is always
    decoded on the CPU.

    Args:
        device_index: The index of the GPU.

    Returns:
        The capabilities, one record for each combination of codec, chroma
        format and bit depth.

    Raises:
        RuntimeError: If SPDL is not built with NVCODEC support, or the GPU or
            its driver cannot be used.

    Example:

        .. code-block:: python

           for caps in spdl.io.utils.get_nvdec_caps():
               if caps.spdl_supported:
                   print(caps)

    .. versionadded:: 0.10.0
    """
    from spdl.io.lib import _spdl_core

    if not _spdl_core.built_with_nvcodec():
        raise RuntimeError("SPDL is not built with NVCODEC support.")

    from spdl.io.lib import _libspdl_cuda

    caps = _libspdl_cuda._get_nvdec_caps(device_index)  # type: ignore[attr-defined]
    return [VideoDecoderCaps(**c) for c in caps]


@dataclass(frozen=True)
class NvJpegCaps:
    """What the JPEG decoding of :py:func:`spdl.io.cuda_jpeg_decoders` uses on
    a GPU.

    .. versionadded:: 0.10.0
    """

    hardware_available: bool
    """The GPU has hardware JPEG decoders, and nvJPEG can use them."""

    num_engines: int | None
    """The number of hardware JPEG decoder engines, or ``None`` if there is no
    hardware decoder or nvJPEG does not report it."""

    num_cores_per_engine: int | None
    """The number of cores of each engine, or ``None`` if there is no hardware
    decoder or nvJPEG does not report it."""

    default_backend: str
    """The backend that the decoders use without the ``backend`` argument:
    ``"hardware"`` or ``"single"`` (the GPU-and-CPU decoder of nvJPEG, one
    image at a time)."""

    hardware_inputs: tuple[tuple[str, str], ...]
    """The kinds of images that the ``"hardware"`` backend sends to the
    hardware decoder, as pairs of the encoding (``"baseline"`` or
    ``"progressive"``) and the chroma subsampling (``"4:4:4"``, ``"4:2:2"``,
    ``"4:2:0"``, ``"4:4:0"``, ``"4:1:1"`` or ``"gray"``).

    The decoders ask nvJPEG about each image, and decode the other images with
    the GPU-and-CPU decoder of nvJPEG. This list comes from the same question,
    asked about small images of each kind."""

    def __str__(self) -> str:
        if not self.hardware_available:
            return "nvJPEG: no hardware decoder; default backend: single"
        inputs = ", ".join(f"{e} {s}" for e, s in self.hardware_inputs) or "-"
        return (
            f"nvJPEG: {_count(self.num_engines, 'hardware engine')}, "
            f"{_count(self.num_cores_per_engine, 'core')} each; "
            f"default backend: {self.default_backend}; "
            f"hardware inputs: {inputs}"
        )


def get_nvjpeg_caps(device_index: int = 0) -> NvJpegCaps:
    """Get what the JPEG decoding of a GPU uses.

    Use it to check whether :py:func:`spdl.io.cuda_jpeg_decoders` decodes a
    kind of image with the hardware JPEG decoder, before sending data there.

    The result is computed once for each device.

    Args:
        device_index: The index of the GPU.

    Returns:
        The capabilities.

    Raises:
        RuntimeError: If SPDL is not built with NVJPEG support, nvJPEG cannot
            be loaded, or the GPU or its driver cannot be used.

    Example:

        .. code-block:: python

           caps = spdl.io.utils.get_nvjpeg_caps()
           print(caps)
           if ("baseline", "4:2:0") in caps.hardware_inputs:
               ...

    .. versionadded:: 0.10.0
    """
    from spdl.io.lib import _libspdl_nvjpeg

    caps = _libspdl_nvjpeg._get_nvjpeg_caps(device_index)  # type: ignore[attr-defined]
    return NvJpegCaps(**caps)


def get_rocm_decoder_caps(device_index: int = 0) -> list[VideoDecoderCaps]:
    """Get what the video decoder of an AMD GPU supports.

    Use it to check whether :py:func:`spdl.io.rocm_video_decoders` decodes a
    kind of video on the GPU, before sending data there.

    There is one record for each codec that SPDL sends to the GPU, in 8-bit
    and 10-bit 4:2:0. SPDL decodes other codecs, chroma formats and bit depths
    on the CPU.

    The records come from the kernel driver, as the decoders use it.
    ``supported`` is whether the driver reports that the hardware decodes the
    codec. ``spdl_supported`` is whether the decoders send the stream to the
    GPU: the hardware decodes the codec, and SPDL decodes the bit depth on the
    GPU (10-bit H.264 is decoded on the CPU). With an older driver that
    reports no capabilities, ``supported`` is ``False`` for every codec, and
    the decoders send the streams to the GPU anyway.

    The driver reports the maximum size, but not the minimum size or the
    maximum number of macroblocks, so those fields are ``None``.

    Args:
        device_index: The index of the GPU.

    Returns:
        The capabilities, one record for each combination of codec and bit
        depth.

    Raises:
        RuntimeError: If SPDL is not built with ROCm support, or the GPU or
            its driver cannot be used.

    Example:

        .. code-block:: python

           for caps in spdl.io.utils.get_rocm_decoder_caps():
               print(caps)

    .. versionadded:: 0.10.0
    """
    from spdl.io.lib import _spdl_core

    if not _spdl_core.built_with_rocm():
        raise RuntimeError("SPDL is not built with ROCm support.")

    from spdl.io.lib import _libspdl_rocm

    caps = _libspdl_rocm._get_rocm_decoder_caps(device_index)  # type: ignore[attr-defined]
    return [
        VideoDecoderCaps(
            codec=c["codec"],
            chroma_format=c["chroma_format"],
            bit_depth=c["bit_depth"],
            supported=c["supported"],
            spdl_supported=c["spdl_supported"],
            num_engines=c["num_engines"],
            min_width=None,
            min_height=None,
            max_width=c["max_width"] or None,
            max_height=c["max_height"] or None,
            max_macroblocks=None,
            output_formats=(c["output_format"],),
        )
        for c in caps
    ]
