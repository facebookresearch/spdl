# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""WAV audio processing utilities."""

__all__ = [
    "load_wav",
    "parse_wav",
]

from typing import Any, TYPE_CHECKING, TypeAlias

# Importing `spdl.io.lib` instead of `spdl.io.lilb._archive`
# so as to delay the import of C++ extension module
from . import lib as _libspdl
from ._convert import ArrayInterface

if TYPE_CHECKING:
    CPUStorage = _libspdl._libspdl.CPUStorage
    WAVHeader = _libspdl._wav.WAVHeader


_Buffer: TypeAlias = bytes | bytearray | memoryview


def __dir__() -> list[str]:
    return __all__


class _WAVArrayInterface(ArrayInterface):
    """Wrapper class that exposes WAV data through the Array Interface Protocol.

    This class holds the array interface dictionary returned by the C++ binding
    and exposes it through the __array_interface__ property, making it compatible
    with NumPy and other libraries that support the array interface protocol.
    """

    def __init__(self, array_interface_dict: dict[str, Any]) -> None:
        """Initialize with an array interface dictionary.

        Args:
            array_interface_dict: Dictionary containing array interface metadata
                from the C++ binding, including version, shape, typestr, data, and owner.
        """
        self._array_interface = array_interface_dict
        # The C++ dictionary exposes its owner for introspection. Keep a
        # separate export so releasing that public memoryview cannot allow a
        # mutable source to resize while this object still exposes its pointer.
        self._owner = memoryview(array_interface_dict["owner"])

    @property
    def __array_interface__(self) -> dict[str, Any]:
        """Return the array interface dictionary for NumPy compatibility.

        Returns:
            Dictionary containing array interface metadata:
                - version: Protocol version (3)
                - shape: Tuple of array dimensions
                - typestr: Data type string
                - data: Tuple of (data_pointer, read_only_flag)
                - owner: Object owning the data buffer
        """
        return self._array_interface


def load_wav(
    data: _Buffer,
    time_offset_seconds: float | None = None,
    duration_seconds: float | None = None,
    *,
    sample_fmt: str | None = None,
    storage: "CPUStorage | memoryview | None" = None,
) -> ArrayInterface:
    """Extract audio samples from WAV data.

    .. versionchanged:: 0.8.0
       Malformed or unsupported sample layouts and non-finite time windows are
       rejected instead of constructing an invalid array view. The ``data``
       argument now accepts mutable ``bytearray`` inputs, and zero-copy views
       inherit the source buffer's writability.

    .. versionchanged:: 0.10.0
       24-bit PCM is supported when ``sample_fmt`` is given.
       ``WAVE_FORMAT_EXTENSIBLE`` data with a PCM or IEEE float sub-format is
       supported.

    Args:
        data: Binary WAV data as bytes, bytearray, or memoryview
        time_offset_seconds: Optional starting time in seconds (default: 0.0)
        duration_seconds: Optional duration in seconds (default: until end)
        sample_fmt: The sample format of the output.

            - ``None`` (default): A view of the samples in the input, with
              their native dtype (see below). No copy.
            - ``"flt"``: float32 samples in a new buffer, with shape
              ``(num_samples, num_channels)``.
            - ``"fltp"``: float32 samples in a new buffer, with shape
              ``(num_channels, num_samples)``.

            The float32 values are the same as the values of
            :py:func:`load_audio` with the same ``sample_fmt``. Integer
            samples are scaled to ``[-1, 1)``: unsigned 8-bit samples as
            ``(x - 128) / 2**7``, and signed 16-, 24- and 32-bit samples as
            ``x / 2**15``, ``x / 2**23`` and ``x / 2**31``. A 32-bit sample
            of ``2**31 - 64`` or more rounds to ``1.0``. Float samples keep their
            values (64-bit samples are rounded to float32), and values out of
            ``[-1, 1]`` are not clipped.

            .. versionadded:: 0.10.0

        storage: The memory to write the float32 samples to: a
            :py:class:`CPUStorage` (see :py:func:`cpu_storage`, for example
            page-locked memory for the transfer to GPU), or a writable,
            C-contiguous ``memoryview`` (for example, of a slot of a batch
            array). The samples are written from the first byte of the
            memory, and the returned array views only the bytes that it
            uses. The other bytes do not change. It needs ``sample_fmt``.

            .. versionadded:: 0.10.0

    Returns:
        ArrayInterface: Object exposing audio samples through the Array Interface Protocol.
            The object can be consumed by NumPy (np.asarray) and other libraries supporting
            the array interface. Without ``sample_fmt``, the underlying array has shape
            (num_samples, num_channels), and the dtype depends on bits_per_sample:

            - 8 bits: uint8
            - 16 bits: int16
            - 32 bits: int32 or float32
            - 64 bits: float64

            24-bit PCM has no native dtype, so it needs ``sample_fmt``.

    Raises:
        ValueError: If the WAV data is invalid or time range is out of bounds,
            if ``sample_fmt`` is not one of the values above, or if the data
            is 24-bit PCM and ``sample_fmt`` is ``None``. Also if ``storage``
            is given without ``sample_fmt``, is too small, overlaps ``data``,
            or is a ``memoryview`` that is read-only, not C-contiguous or
            released.
        TypeError: If ``storage`` is not a ``CPUStorage``, a ``memoryview``
            or ``None``.

    .. seealso::

       :ref:`example-benchmark-wav`
          A benchmark script that compares the performance of ``load_wav`` function with
          :py:func:`load_audio` and ``libsoundfile``.
    """
    mv = memoryview(data)
    array_interface_dict = _libspdl._wav.load_wav(
        mv,
        time_offset_seconds=time_offset_seconds,
        duration_seconds=duration_seconds,
        sample_fmt=sample_fmt,
        storage=_get_memoryview(storage),
    )
    return _WAVArrayInterface(array_interface_dict)


def _get_memoryview(
    storage: "CPUStorage | memoryview | None",
) -> memoryview | None:
    if storage is None or isinstance(storage, memoryview):
        return storage
    return _libspdl._spdl_core._cpu_storage_memoryview(storage)  # type: ignore[attr-defined]


def parse_wav(data: _Buffer) -> "WAVHeader":
    """Parse WAV file header and extract metadata.

    .. versionchanged:: 0.8.0
       The ``data`` argument now accepts mutable ``bytearray`` inputs without
       copying the input buffer.

    .. versionchanged:: 0.10.0
       For ``WAVE_FORMAT_EXTENSIBLE`` (65534) data with a PCM or IEEE float
       sub-format, ``audio_format`` is the code of the sub-format (1 or 3).

    Args:
        data: Binary WAV data as bytes, bytearray, or memoryview

    Returns:
        WAVHeader: Object containing WAV header information.

    Raises:
        ValueError: If the WAV data is invalid or malformed.
    """
    return _libspdl._wav.parse_wav(memoryview(data))
