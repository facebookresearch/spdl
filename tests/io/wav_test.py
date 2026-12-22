# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import ctypes
import io
import math
import struct
import sys
import unittest
import wave

import numpy as np
import spdl.io
from parameterized import parameterized


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_PyBUF_WRITABLE = 0x0001
_PyBUF_FORMAT = 0x0004
_PyBUF_STRIDES = 0x0010 | 0x0008
_PyBUF_C_CONTIGUOUS = 0x0020 | _PyBUF_STRIDES
_PyBUF_F_CONTIGUOUS = 0x0040 | _PyBUF_STRIDES
_PyBUF_ANY_CONTIGUOUS = 0x0080 | _PyBUF_STRIDES


def _export_buffer(obj: object, flags: int) -> None:
    """Export the buffer of ``obj`` with ``flags`` and release it.

    Raises the error of the export, e.g. ``BufferError``.
    """
    pointer = ctypes.POINTER(_PyBuffer)
    get = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, pointer, ctypes.c_int)(
        ("PyObject_GetBuffer", ctypes.pythonapi)
    )
    release = ctypes.PYFUNCTYPE(None, pointer)(("PyBuffer_Release", ctypes.pythonapi))
    view = _PyBuffer()
    get(obj, ctypes.byref(view), flags)
    release(ctypes.byref(view))


def create_wav_data(
    sample_rate: int = 8000,
    num_channels: int = 2,
    bits_per_sample: int = 16,
    num_samples: int = 8000,
) -> "tuple[bytes, np.ndarray]":
    """Create a simple WAV file in memory for testing.

    Returns:
        tuple: (wav_data, reference_waveform)
            - wav_data: Complete WAV file as bytes
            - reference_waveform: numpy array with shape (num_samples, num_channels)
                                  containing the expected audio samples
    """

    integer_dtype_map: dict[int, type[np.uint8] | type[np.int16] | type[np.int32]] = {
        8: np.uint8,
        16: np.int16,
        32: np.int32,
    }
    dtype_map: dict[
        int, type[np.uint8] | type[np.int16] | type[np.int32] | type[np.float64]
    ] = {
        **integer_dtype_map,
        64: np.float64,
    }
    dtype = dtype_map[bits_per_sample]

    reference = np.zeros((num_samples, num_channels), dtype=dtype)
    if bits_per_sample == 64:
        for channel_idx in range(num_channels):
            reference[:, channel_idx] = np.linspace(-1.0, 1.0, num_samples, dtype=dtype)
    else:
        # For integer types, use linspace to cover full dtype range
        dtype_info = np.iinfo(integer_dtype_map[bits_per_sample])
        for channel_idx in range(num_channels):
            reference[:, channel_idx] = np.linspace(
                dtype_info.min, dtype_info.max, num_samples, dtype=dtype
            )

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        wav_file.setnchannels(num_channels)
        wav_file.setsampwidth(bits_per_sample // 8)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(reference.tobytes())

    wav_data = wav_buffer.getvalue()
    return wav_data, reference


class WAVUtilsTest(unittest.TestCase):
    def test_extract_full_waveform(self) -> None:
        wav_data, reference = create_wav_data(num_samples=100)

        wav_array_interface = spdl.io.load_wav(wav_data)
        samples = spdl.io.to_numpy(wav_array_interface)

        # Validate shape and dtype
        self.assertEqual(samples.shape, (100, 2))
        self.assertEqual(samples.dtype, np.int16)

        # Validate against reference waveform
        np.testing.assert_array_equal(samples, reference)

    def test_extract_with_time_offset(self) -> None:
        sample_rate = 8000
        num_channels = 2
        bits_per_sample = 16
        duration_seconds = 2.0
        num_samples = int(sample_rate * duration_seconds)

        wav_data, reference = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=bits_per_sample,
            num_samples=num_samples,
        )

        time_offset = 0.5
        wav_array_interface = spdl.io.load_wav(
            wav_data, time_offset_seconds=time_offset
        )
        samples = spdl.io.to_numpy(wav_array_interface)

        # Calculate expected slice
        start_sample = int(time_offset * sample_rate)
        expected_reference = reference[start_sample:]

        # Validate shape and dtype
        self.assertEqual(samples.shape, expected_reference.shape)
        self.assertEqual(samples.dtype, np.int16)

        # Validate against reference waveform
        np.testing.assert_array_equal(samples, expected_reference)

    def test_rejects_inconsistent_sample_layout(self) -> None:
        """Malformed format metadata cannot describe samples past the buffer."""
        wav_data, _ = create_wav_data(num_samples=100)
        cases = [
            ("unsupported_format", 20, 6, "Unsupported WAV audio format"),
            ("unsupported_pcm_depth", 34, 12, "Unsupported PCM bits"),
            ("invalid_block_align", 32, 1, "Invalid block align"),
        ]

        for name, offset, value, error in cases:
            with self.subTest(name=name):
                malformed = bytearray(wav_data)
                struct.pack_into("<H", malformed, offset, value)
                with self.assertRaisesRegex(ValueError, error):
                    spdl.io.load_wav(bytes(malformed))

    def test_rejects_incompatible_float_depth(self) -> None:
        """IEEE-float metadata is accepted only for supported float widths."""
        wav_data, _ = create_wav_data(num_samples=100)
        malformed = bytearray(wav_data)
        struct.pack_into("<H", malformed, 20, 3)

        with self.assertRaisesRegex(ValueError, "Unsupported IEEE float bits"):
            spdl.io.load_wav(bytes(malformed))

    def test_rejects_inconsistent_byte_rate(self) -> None:
        """The byte rate must agree with sample rate and frame size."""
        wav_data, _ = create_wav_data(num_samples=100)
        malformed = bytearray(wav_data)
        struct.pack_into("<I", malformed, 28, 1)

        with self.assertRaisesRegex(ValueError, "Invalid byte rate"):
            spdl.io.load_wav(bytes(malformed))

    def test_rejects_truncated_or_partial_sample_data(self) -> None:
        """The declared data chunk must contain complete in-bounds frames."""
        wav_data, _ = create_wav_data(num_samples=100)

        with self.subTest(case="truncated"):
            with self.assertRaisesRegex(ValueError, "extends beyond"):
                spdl.io.load_wav(wav_data[:-1])

        with self.subTest(case="partial_frame"):
            malformed = bytearray(wav_data)
            struct.pack_into("<I", malformed, 40, 3)
            with self.assertRaisesRegex(ValueError, "whole number of sample frames"):
                spdl.io.load_wav(bytes(malformed))

    def test_rejects_nonfinite_time_windows(self) -> None:
        """NaN and infinite windows are rejected before integer conversion."""
        wav_data, _ = create_wav_data(num_samples=100)
        cases: list[tuple[str, float | None, float | None]] = [
            ("nan_offset", math.nan, None),
            ("infinite_offset", math.inf, None),
            ("nan_duration", None, math.nan),
            ("infinite_duration", None, math.inf),
        ]
        for name, offset, duration in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "finite"):
                    spdl.io.load_wav(
                        wav_data,
                        time_offset_seconds=offset,
                        duration_seconds=duration,
                    )

    def test_large_finite_duration_is_clamped(self) -> None:
        """A huge finite duration safely selects the remaining complete frames."""
        sample_rate = 8000
        wav_data, reference = create_wav_data(
            sample_rate=sample_rate, num_samples=sample_rate
        )

        result = spdl.io.to_numpy(
            spdl.io.load_wav(
                wav_data,
                time_offset_seconds=0.5,
                duration_seconds=sys.float_info.max,
            )
        )

        np.testing.assert_array_equal(result, reference[sample_rate // 2 :])

    def test_zero_copy_result_inherits_source_writability(self) -> None:
        """A WAV view cannot make an immutable source buffer writable."""
        wav_data, _ = create_wav_data(num_samples=100)

        readonly = spdl.io.to_numpy(spdl.io.load_wav(wav_data))
        writable = spdl.io.to_numpy(spdl.io.load_wav(bytearray(wav_data)))

        # @lint-ignore SPELL NumPy spells its public flag `writable`.
        self.assertFalse(readonly.flags.writeable)
        # @lint-ignore SPELL NumPy spells its public flag `writable`.
        self.assertTrue(writable.flags.writeable)
        with self.assertRaises(ValueError):
            readonly[0, 0] = 0

    def test_releasing_public_owner_does_not_unpin_source(self) -> None:
        """The exposed array-interface metadata is not the sole buffer pin."""
        wav_data, _ = create_wav_data(num_samples=100)
        source = bytearray(wav_data)
        wav = spdl.io.load_wav(source)

        owner = wav.__array_interface__["owner"]
        self.assertIsInstance(owner, memoryview)
        owner.release()
        with self.assertRaises(BufferError):
            source.extend(b"more")

        samples = spdl.io.to_numpy(wav)
        self.assertEqual(samples.shape, (100, 2))

    def test_releasing_input_memoryview(self) -> None:
        """The caller can release a memoryview input while the result is alive."""
        wav_data, reference = create_wav_data(num_samples=100)
        source = bytearray(wav_data)
        view = memoryview(source)
        wav = spdl.io.load_wav(view)

        view.release()

        with self.assertRaises(BufferError):
            source.extend(b"more")
        np.testing.assert_array_equal(spdl.io.to_numpy(wav), reference)

    @parameterized.expand([(None,), ("fltp",)])
    def test_buffer_protocol_matches_array_interface(
        self, sample_fmt: str | None
    ) -> None:
        """The buffer export and the array interface expose the same array."""
        wav_data, _ = create_wav_data(num_samples=100)
        wav = spdl.io.load_wav(wav_data, sample_fmt=sample_fmt)

        view = memoryview(wav)  # type: ignore[arg-type]
        interface = wav.__array_interface__

        self.assertEqual(view.shape, interface["shape"])
        self.assertEqual(np.dtype(view.format), np.dtype(interface["typestr"]))
        self.assertEqual(view.readonly, interface["data"][1])
        np.testing.assert_array_equal(
            np.asarray(view), np.asarray(_ArrayInterfaceOnly(interface))
        )

    @parameterized.expand(
        [
            ("stereo_f_contiguous", 2, _PyBUF_F_CONTIGUOUS, False),
            ("stereo_c_contiguous", 2, _PyBUF_C_CONTIGUOUS, True),
            ("stereo_any_contiguous", 2, _PyBUF_ANY_CONTIGUOUS, True),
            ("mono_f_contiguous", 1, _PyBUF_F_CONTIGUOUS, True),
            ("read_only_source_writable", 2, _PyBUF_WRITABLE, False),
            ("format_without_shape", 2, _PyBUF_FORMAT, False),
        ]
    )
    def test_buffer_request_flags(
        self, name: str, num_channels: int, flags: int, exportable: bool
    ) -> None:
        """The buffer export follows the contiguity and writability requests."""
        wav_data, _ = create_wav_data(num_channels=num_channels, num_samples=100)
        wav = spdl.io.load_wav(wav_data)

        if exportable:
            _export_buffer(wav, flags)
        else:
            with self.assertRaises(BufferError):
                _export_buffer(wav, flags)


class _ArrayInterfaceOnly:
    """Expose only the array interface, so NumPy does not use the buffer."""

    def __init__(self, interface: dict[str, object]) -> None:
        self.__array_interface__ = interface


class ParseWAVTest(unittest.TestCase):
    def test_parse_wav_accepts_bytearray(self) -> None:
        """Verify that parse_wav accepts mutable bytearray input."""
        sample_rate = 8000
        wav_data, _ = create_wav_data(sample_rate=sample_rate)

        header = spdl.io.parse_wav(bytearray(wav_data))

        self.assertEqual(header.sample_rate, sample_rate)

    def test_parse_wav_basic_metadata(self) -> None:
        """Test that parse_wav extracts correct basic metadata from a WAV file."""
        # Setup: Create a simple WAV file with known parameters
        sample_rate = 8000
        num_channels = 2
        bits_per_sample = 16
        num_samples = 1000

        wav_data, _ = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=bits_per_sample,
            num_samples=num_samples,
        )

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify all header fields are correct
        self.assertEqual(header.sample_rate, sample_rate)
        self.assertEqual(header.num_channels, num_channels)
        self.assertEqual(header.bits_per_sample, bits_per_sample)

        # Verify calculated fields
        expected_byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
        expected_block_align = num_channels * (bits_per_sample // 8)
        expected_data_size = num_samples * expected_block_align

        self.assertEqual(header.byte_rate, expected_byte_rate)
        self.assertEqual(header.block_align, expected_block_align)
        self.assertEqual(header.data_size, expected_data_size)

    def test_parse_wav_audio_format_pcm(self) -> None:
        """Test that parse_wav correctly identifies PCM audio format."""
        # Setup: Create a PCM WAV file (16-bit PCM has audio_format=1)
        wav_data, _ = create_wav_data(bits_per_sample=16)

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify audio_format is 1 (PCM)
        self.assertEqual(header.audio_format, 1)

    @parameterized.expand(
        [
            (1,),
            (2,),
            (4,),
            (8,),
        ]
    )
    def test_parse_wav_multi_channel(self, num_channels: int) -> None:
        """Test that parse_wav correctly handles different channel counts."""
        # Setup: Create a WAV file with specific number of channels
        wav_data, _ = create_wav_data(num_channels=num_channels, num_samples=100)

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify num_channels is correct
        self.assertEqual(header.num_channels, num_channels)

    @parameterized.expand(
        [
            (8000,),
            (16000,),
            (22050,),
            (44100,),
            (48000,),
        ]
    )
    def test_parse_wav_sample_rates(self, sample_rate: int) -> None:
        """Test that parse_wav correctly handles different sample rates."""
        # Setup: Create a WAV file with specific sample rate
        wav_data, _ = create_wav_data(sample_rate=sample_rate, num_samples=100)

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify sample_rate is correct
        self.assertEqual(header.sample_rate, sample_rate)

    @parameterized.expand(
        [
            (8,),
            (16,),
            (32,),
        ]
    )
    def test_parse_wav_bit_depths(self, bits_per_sample: int) -> None:
        """Test that parse_wav correctly handles different bit depths."""
        # Setup: Create a WAV file with specific bit depth
        wav_data, _ = create_wav_data(bits_per_sample=bits_per_sample, num_samples=100)

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify bits_per_sample is correct
        self.assertEqual(header.bits_per_sample, bits_per_sample)

    def test_parse_wav_returns_wav_header(self) -> None:
        """Test that parse_wav returns a WAVHeader with all required attributes."""
        # Setup: Create a simple WAV file
        wav_data, _ = create_wav_data(num_samples=100)

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify return type is WAVHeader and contains all expected attributes
        self.assertIsInstance(header, spdl.io.WAVHeader)

        # Verify all expected attributes exist and are accessible
        self.assertTrue(hasattr(header, "audio_format"))
        self.assertTrue(hasattr(header, "num_channels"))
        self.assertTrue(hasattr(header, "sample_rate"))
        self.assertTrue(hasattr(header, "byte_rate"))
        self.assertTrue(hasattr(header, "block_align"))
        self.assertTrue(hasattr(header, "bits_per_sample"))
        self.assertTrue(hasattr(header, "data_size"))

    def test_parse_wav_invalid_data(self) -> None:
        """Test that parse_wav raises ValueError for invalid WAV data."""
        # Setup: Create invalid WAV data (not a real WAV file)
        invalid_data = b"This is not a WAV file"

        # Execute & Assert: Verify that parsing invalid data raises ValueError
        with self.assertRaises(ValueError):
            spdl.io.parse_wav(invalid_data)

    def test_parse_wav_empty_data(self) -> None:
        """Test that parse_wav raises ValueError for empty data."""
        # Setup: Create empty bytes
        empty_data = b""

        # Execute & Assert: Verify that parsing empty data raises ValueError
        with self.assertRaises(ValueError):
            spdl.io.parse_wav(empty_data)

    def test_parse_wav_consistency_with_load_wav(self) -> None:
        """Test that parse_wav metadata matches the actual loaded audio data."""
        # Setup: Create a WAV file with known parameters
        sample_rate = 16000
        num_channels = 2
        bits_per_sample = 16
        num_samples = 500

        wav_data, _ = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=bits_per_sample,
            num_samples=num_samples,
        )

        # Execute: Parse header and load audio data
        header = spdl.io.parse_wav(wav_data)
        wav_array_interface = spdl.io.load_wav(wav_data)
        samples = spdl.io.to_numpy(wav_array_interface)

        # Assert: Verify header metadata matches actual loaded data
        self.assertEqual(header.num_channels, samples.shape[1])
        self.assertEqual(header.sample_rate, sample_rate)

        # Calculate expected samples from header metadata
        expected_num_samples = header.data_size // header.block_align
        self.assertEqual(expected_num_samples, samples.shape[0])

    def test_parse_wav_byte_rate_calculation(self) -> None:
        """Test that parse_wav correctly calculates byte_rate."""
        # Setup: Create a WAV file with specific parameters
        sample_rate = 44100
        num_channels = 2
        bits_per_sample = 16

        wav_data, _ = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=bits_per_sample,
            num_samples=100,
        )

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify byte_rate calculation
        # byte_rate = sample_rate * num_channels * (bits_per_sample / 8)
        expected_byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
        self.assertEqual(header.byte_rate, expected_byte_rate)

    def test_parse_wav_block_align_calculation(self) -> None:
        """Test that parse_wav correctly calculates block_align."""
        # Setup: Create a WAV file with specific parameters
        num_channels = 4
        bits_per_sample = 16

        wav_data, _ = create_wav_data(
            num_channels=num_channels,
            bits_per_sample=bits_per_sample,
            num_samples=100,
        )

        # Execute: Parse the WAV header
        header = spdl.io.parse_wav(wav_data)

        # Assert: Verify block_align calculation
        # block_align = num_channels * (bits_per_sample / 8)
        expected_block_align = num_channels * (bits_per_sample // 8)
        self.assertEqual(header.block_align, expected_block_align)

    def test_extract_with_offset_and_duration(self) -> None:
        sample_rate = 8000
        num_channels = 2
        bits_per_sample = 16
        total_duration = 3.0
        num_samples = int(sample_rate * total_duration)

        wav_data, reference = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=bits_per_sample,
            num_samples=num_samples,
        )

        time_offset = 1.0
        duration = 1.0
        wav_array_interface = spdl.io.load_wav(
            wav_data, time_offset_seconds=time_offset, duration_seconds=duration
        )
        samples = spdl.io.to_numpy(wav_array_interface)

        # Calculate expected slice
        start_sample = int(time_offset * sample_rate)
        end_sample = start_sample + int(duration * sample_rate)
        expected_reference = reference[start_sample:end_sample]

        # Validate shape and dtype
        self.assertEqual(samples.shape, expected_reference.shape)
        self.assertEqual(samples.dtype, np.int16)

        # Validate against reference waveform
        np.testing.assert_array_equal(samples, expected_reference)

    def test_negative_time_offset(self) -> None:
        wav_data, _ = create_wav_data(num_samples=8000)

        with self.assertRaises(ValueError):
            spdl.io.load_wav(wav_data, time_offset_seconds=-1.0)

    def test_negative_duration(self) -> None:
        wav_data, _ = create_wav_data(num_samples=8000)

        with self.assertRaises(ValueError):
            spdl.io.load_wav(wav_data, duration_seconds=-1.0)

    def test_time_offset_exceeds_duration(self) -> None:
        wav_data, _ = create_wav_data(sample_rate=8000, num_samples=8000)

        with self.assertRaises(ValueError):
            spdl.io.load_wav(wav_data, time_offset_seconds=10.0)

    def test_load_wav_returns_numpy_array(self) -> None:
        wav_data, reference = create_wav_data(
            sample_rate=8000, num_channels=2, bits_per_sample=16, num_samples=100
        )

        wav_array_interface = spdl.io.load_wav(wav_data)
        samples = spdl.io.to_numpy(wav_array_interface)

        self.assertEqual(samples.shape, (100, 2))
        self.assertEqual(samples.dtype, np.int16)
        self.assertFalse(samples.flags["OWNDATA"])

        # Validate against reference waveform
        np.testing.assert_array_equal(samples, reference)

    @parameterized.expand(
        [
            (1,),
            (2,),
            (3,),
            (4,),
            (8,),
            (16,),
            (32,),
        ]
    )
    def test_load_wav_multi_channel(self, num_channels: int) -> None:
        sample_rate = 8000
        num_samples = 1000

        wav_data, reference = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=16,
            num_samples=num_samples,
        )

        # Test sample extraction
        wav_array_interface = spdl.io.load_wav(wav_data)
        samples = spdl.io.to_numpy(wav_array_interface)
        self.assertEqual(samples.shape, (num_samples, num_channels))
        self.assertEqual(samples.dtype, np.int16)
        self.assertFalse(samples.flags["OWNDATA"])

        # Validate against reference waveform
        np.testing.assert_array_equal(samples, reference)

    @parameterized.expand(
        [
            (3,),
            (4,),
            (8,),
            (16,),
            (32,),
        ]
    )
    def test_load_wav_multi_channel_with_time_window(self, num_channels: int) -> None:
        sample_rate = 8000
        total_duration = 2.0
        num_samples = int(sample_rate * total_duration)

        wav_data, reference = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=16,
            num_samples=num_samples,
        )

        # Extract 1 second starting at 0.5 seconds
        time_offset = 0.5
        duration = 1.0
        wav_array_interface = spdl.io.load_wav(
            wav_data, time_offset_seconds=time_offset, duration_seconds=duration
        )
        samples = spdl.io.to_numpy(wav_array_interface)

        # Calculate expected slice
        start_sample = int(time_offset * sample_rate)
        end_sample = start_sample + int(duration * sample_rate)
        expected_reference = reference[start_sample:end_sample]

        self.assertEqual(samples.shape, expected_reference.shape)
        self.assertEqual(samples.dtype, np.int16)

        # Validate against reference waveform
        np.testing.assert_array_equal(samples, expected_reference)
