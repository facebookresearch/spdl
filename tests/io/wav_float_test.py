# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the float32 output of ``load_wav`` (``sample_fmt``)."""

import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import spdl.io
from numpy.typing import NDArray
from parameterized import parameterized

from ..fixture import load_ref_audio

SAMPLE_RATE = 8000
# More than one block of the planar conversion, and not a multiple of a
# vector width, so that the loop remainders run too.
NUM_FRAMES = 1537

# (name, WAV format code, bits per sample)
FORMATS: list[tuple[str, int, int]] = [
    ("u8", 1, 8),
    ("s16", 1, 16),
    ("s24", 1, 24),
    ("s32", 1, 32),
    ("f32", 3, 32),
    ("f64", 3, 64),
]

# The values at the limits of each format, put at the start of the samples.
EDGE_VALUES: dict[str, list[float]] = {
    "u8": [0, 1, 127, 128, 129, 254, 255],
    "s16": [-(2**15), -(2**15) + 1, -1, 0, 1, 2**15 - 1],
    "s24": [-(2**23), -(2**23) + 1, -1, 0, 1, 2**23 - 1],
    "s32": [
        -(2**31),
        -(2**31) + 1,
        -1,
        0,
        1,
        2**31 - 65,
        2**31 - 64,
        2**31 - 63,
        2**31 - 1,
    ],
    "f32": [-1.0, -0.0, 0.0, 1.0, 2.5, -3.75, 0.1],
    "f64": [-1.0, -0.0, 0.0, 1.0, 2.5, -3.75, 0.1, 1.0 + 2**-30, 1.0 - 2**-40],
}


def _make_samples(name: str, num_channels: int, seed: int = 0) -> NDArray:
    """Make random samples of shape ``(NUM_FRAMES, num_channels)``.

    Integer samples are stored in int32 (uint8 for ``u8``), float samples in
    their own dtype.
    """
    rng = np.random.default_rng(seed)
    n = NUM_FRAMES * num_channels
    if name == "u8":
        vals = rng.integers(0, 2**8, n).astype(np.uint8)
    elif name == "s16":
        vals = rng.integers(-(2**15), 2**15, n).astype(np.int32)
    elif name == "s24":
        vals = rng.integers(-(2**23), 2**23, n).astype(np.int32)
    elif name == "s32":
        vals = rng.integers(-(2**31), 2**31, n).astype(np.int32)
    elif name == "f32":
        vals = rng.uniform(-2.0, 2.0, n).astype(np.float32)
    else:
        vals = rng.uniform(-2.0, 2.0, n)
    edges = EDGE_VALUES[name]
    vals[: len(edges)] = np.asarray(edges, dtype=vals.dtype)
    return vals.reshape(NUM_FRAMES, num_channels)


def _encode(name: str, samples: NDArray) -> bytes:
    if name == "s16":
        return samples.astype("<i2").tobytes()
    if name == "s24":
        return samples.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    if name == "s32":
        return samples.astype("<i4").tobytes()
    if name == "f32":
        return samples.astype("<f4").tobytes()
    if name == "f64":
        return samples.astype("<f8").tobytes()
    return samples.astype(np.uint8).tobytes()


# The GUID of a sub-format of WAVE_FORMAT_EXTENSIBLE, after its format code.
GUID_SUFFIX = bytes.fromhex("000000001000800000aa00389b71")
CHANNEL_MASKS = {1: 0x4, 2: 0x3, 6: 0x3F}


def make_wav(
    name: str,
    audio_format: int,
    bits: int,
    samples: NDArray,
    *,
    extensible: bool = False,
    valid_bits: int | None = None,
) -> bytes:
    """Make a WAV file.

    The fmt chunk is the plain one (16 bytes), or WAVE_FORMAT_EXTENSIBLE (40
    bytes) with ``audio_format`` as the sub-format.
    """
    num_channels = samples.shape[1]
    data = _encode(name, samples)
    block_align = num_channels * bits // 8
    fmt = struct.pack(
        "<HHIIHH",
        0xFFFE if extensible else audio_format,
        num_channels,
        SAMPLE_RATE,
        SAMPLE_RATE * block_align,
        block_align,
        bits,
    )
    if extensible:
        fmt += struct.pack(
            "<HHI",
            22,
            bits if valid_bits is None else valid_bits,
            CHANNEL_MASKS[num_channels],
        )
        fmt += struct.pack("<H", audio_format) + GUID_SUFFIX
    chunks = (
        b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
        + b"\0" * (len(data) % 2)
    )
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def _ffmpeg_flt(wav: bytes, num_channels: int) -> NDArray:
    """Convert the WAV data to interleaved float32 with the FFmpeg CLI."""
    with TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "input.wav"
        path.write_bytes(wav)
        return load_ref_audio(
            str(path),
            (-1, num_channels),
            filter_desc="aformat=sample_fmts=flt",
            format="f32le",
            dtype=np.float32,
        )


def _load(wav: bytes | memoryview, **kwargs: object) -> NDArray:
    return spdl.io.to_numpy(spdl.io.load_wav(wav, **kwargs))  # type: ignore[arg-type]


def _params() -> list[tuple[str, int, int, int]]:
    return [
        (name, fmt, bits, num_channels)
        for name, fmt, bits in FORMATS
        for num_channels in (1, 2, 6)
    ]


class LoadWAVFloatTest(unittest.TestCase):
    @parameterized.expand(_params())
    def test_bit_exact_with_ffmpeg(
        self, name: str, audio_format: int, bits: int, num_channels: int
    ) -> None:
        """The float32 output is bit-exact with FFmpeg's sample format conversion."""
        wav = make_wav(
            name, audio_format, bits, _make_samples(name, num_channels, seed=bits)
        )
        ref = _ffmpeg_flt(wav, num_channels)
        self.assertEqual(ref.shape, (NUM_FRAMES, num_channels))

        flt = _load(wav, sample_fmt="flt")
        self.assertEqual(flt.dtype, np.float32)
        np.testing.assert_array_equal(flt.view(np.uint32), ref.view(np.uint32))

        fltp = _load(wav, sample_fmt="fltp")
        self.assertEqual(fltp.dtype, np.float32)
        self.assertEqual(fltp.shape, (num_channels, NUM_FRAMES))
        self.assertTrue(fltp.flags.c_contiguous)
        np.testing.assert_array_equal(fltp.view(np.uint32), ref.T.view(np.uint32))

    @parameterized.expand(_params())
    def test_same_as_load_audio(
        self, name: str, audio_format: int, bits: int, num_channels: int
    ) -> None:
        """The output equals ``load_audio`` with the same ``sample_fmt``."""
        wav = make_wav(name, audio_format, bits, _make_samples(name, num_channels))
        for sample_fmt in ("flt", "fltp"):
            filter_desc = spdl.io.get_audio_filter_desc(sample_fmt=sample_fmt)
            ref = spdl.io.to_numpy(spdl.io.load_audio(wav, filter_desc=filter_desc))
            hyp = _load(wav, sample_fmt=sample_fmt)
            np.testing.assert_array_equal(hyp.view(np.uint32), ref.view(np.uint32))

    @parameterized.expand(
        [
            ("u8", np.float32(-1.0), np.float32(127 / 128)),
            ("s16", np.float32(-1.0), np.float32((2**15 - 1) / 2**15)),
            ("s24", np.float32(-1.0), np.float32((2**23 - 1) / 2**23)),
        ]
    )
    def test_integer_range(self, name: str, lo: float, hi: float) -> None:
        """The minimum and the maximum integer samples map to the documented limits."""
        _, fmt, bits = next(f for f in FORMATS if f[0] == name)
        wav = make_wav(name, fmt, bits, _make_samples(name, 1))
        flt = _load(wav, sample_fmt="flt")
        self.assertEqual(flt.min(), lo)
        self.assertEqual(flt.max(), hi)

    def test_s32_rounding_at_the_maximum(self) -> None:
        """A 32-bit sample of 2**31 - 64 or more rounds to 1.0, and a smaller one does not."""
        samples = np.asarray(
            [[2**31 - 1], [2**31 - 63], [2**31 - 64], [2**31 - 65], [-(2**31)]],
            dtype=np.int32,
        )
        wav = make_wav("s32", 1, 32, samples)
        flt = _load(wav, sample_fmt="flt")
        np.testing.assert_array_equal(
            flt[:, 0],
            np.asarray([1.0, 1.0, 1.0, 1.0 - 2**-24, -1.0], dtype=np.float32),
        )

    @parameterized.expand([("flt",), ("fltp",)])
    def test_time_window(self, sample_fmt: str) -> None:
        """A time window converts the same samples as the native view of the window."""
        samples = _make_samples("s16", 2)
        wav = make_wav("s16", 1, 16, samples)
        full = _load(wav, sample_fmt="flt")
        window = {"time_offset_seconds": 0.0125, "duration_seconds": 0.05}
        start, num = int(0.0125 * SAMPLE_RATE), int(0.05 * SAMPLE_RATE)
        self.assertEqual(_load(wav, **window).shape, (num, 2))

        hyp = _load(wav, sample_fmt=sample_fmt, **window)
        ref = full[start : start + num]
        np.testing.assert_array_equal(hyp, ref if sample_fmt == "flt" else ref.T)

    @parameterized.expand([("flt", (0, 2)), ("fltp", (2, 0))])
    def test_empty_window(self, sample_fmt: str, shape: tuple[int, int]) -> None:
        """A window with no samples gives an empty array."""
        wav = make_wav("s16", 1, 16, _make_samples("s16", 2))
        hyp = _load(wav, sample_fmt=sample_fmt, duration_seconds=0.0)
        self.assertEqual(hyp.shape, shape)
        self.assertEqual(hyp.dtype, np.float32)

    @parameterized.expand([("s16",), ("s24",), ("f64",)])
    def test_unaligned_input(self, name: str) -> None:
        """Samples at an odd address give the same output."""
        _, fmt, bits = next(f for f in FORMATS if f[0] == name)
        wav = make_wav(name, fmt, bits, _make_samples(name, 6))
        unaligned = memoryview(b"\0" + wav)[1:]
        for sample_fmt in ("flt", "fltp"):
            np.testing.assert_array_equal(
                _load(unaligned, sample_fmt=sample_fmt),
                _load(wav, sample_fmt=sample_fmt),
            )

    def test_output_is_a_new_writable_buffer(self) -> None:
        """The float32 output is writable and is not in the memory of the input."""
        wav = make_wav("f32", 3, 32, _make_samples("f32", 2))
        flt = _load(wav, sample_fmt="flt")
        self.assertTrue(flt.flags.writeable)
        self.assertFalse(np.shares_memory(flt, np.frombuffer(wav, np.uint8)))

    def test_default_is_a_native_view(self) -> None:
        """``sample_fmt=None`` gives the zero-copy view with the native dtype."""
        samples = _make_samples("s16", 2)
        wav = make_wav("s16", 1, 16, samples)
        for arr in (_load(wav), _load(wav, sample_fmt=None)):
            self.assertEqual(arr.dtype, np.int16)
            np.testing.assert_array_equal(arr, samples)
            self.assertTrue(np.shares_memory(arr, np.frombuffer(wav, np.uint8)))

    def test_s24_needs_sample_fmt(self) -> None:
        """24-bit PCM without ``sample_fmt`` raises ``ValueError``."""
        wav = make_wav("s24", 1, 24, _make_samples("s24", 2))
        with self.assertRaisesRegex(ValueError, "24-bit PCM has no native dtype"):
            spdl.io.load_wav(wav)

    @parameterized.expand([("s16",), ("fltp32",), ("",), ("FLT",)])
    def test_invalid_sample_fmt(self, sample_fmt: str) -> None:
        """A ``sample_fmt`` value other than ``flt`` and ``fltp`` raises ``ValueError``."""
        wav = make_wav("s16", 1, 16, _make_samples("s16", 1))
        with self.assertRaisesRegex(ValueError, "sample_fmt must be None"):
            spdl.io.load_wav(wav, sample_fmt=sample_fmt)


class LoadWAVExtensibleTest(unittest.TestCase):
    @parameterized.expand(
        [
            (name, fmt, bits, num_channels)
            for name, fmt, bits in FORMATS
            for num_channels in (2, 6)
        ]
    )
    def test_bit_exact_with_ffmpeg(
        self, name: str, audio_format: int, bits: int, num_channels: int
    ) -> None:
        """WAVE_FORMAT_EXTENSIBLE data converts bit-exact with FFmpeg."""
        samples = _make_samples(name, num_channels, seed=bits)
        wav = make_wav(name, audio_format, bits, samples, extensible=True)
        ref = _ffmpeg_flt(wav, num_channels)
        np.testing.assert_array_equal(
            _load(wav, sample_fmt="flt").view(np.uint32), ref.view(np.uint32)
        )
        np.testing.assert_array_equal(
            _load(wav, sample_fmt="fltp").view(np.uint32), ref.T.view(np.uint32)
        )

    def test_zero_copy_view(self) -> None:
        """WAVE_FORMAT_EXTENSIBLE data gives the same native view as plain data."""
        samples = _make_samples("s16", 2)
        wav = make_wav("s16", 1, 16, samples, extensible=True)
        hyp = _load(wav)
        self.assertEqual(hyp.dtype, np.int16)
        np.testing.assert_array_equal(hyp, samples)

    @parameterized.expand([("s16", 1, 16), ("s24", 1, 24), ("f32", 3, 32)])
    def test_parse_wav_gives_the_sub_format(
        self, name: str, audio_format: int, bits: int
    ) -> None:
        """``parse_wav`` gives the code of the sub-format."""
        wav = make_wav(
            name, audio_format, bits, _make_samples(name, 2), extensible=True
        )
        header = spdl.io.parse_wav(wav)
        self.assertEqual(header.audio_format, audio_format)
        self.assertEqual(header.bits_per_sample, bits)

    def test_valid_bits_in_a_larger_container(self) -> None:
        """20 valid bits in a 24-bit container convert as 24-bit samples."""
        samples = _make_samples("s24", 2) & ~0xF
        wav = make_wav("s24", 1, 24, samples, extensible=True, valid_bits=20)
        ref = make_wav("s24", 1, 24, samples)
        np.testing.assert_array_equal(
            _load(wav, sample_fmt="flt"), _load(ref, sample_fmt="flt")
        )

    @parameterized.expand(
        [
            ("adpcm_sub_format", 2, 16, None),
            ("valid_bits_smaller_than_the_container", 1, 24, 12),
        ]
    )
    def test_unsupported(
        self, _: str, sub_format: int, bits: int, valid_bits: int | None
    ) -> None:
        """Other sub-formats and valid bits that do not fill the sample raise ``ValueError``."""
        name = "s16" if bits == 16 else "s24"
        wav = make_wav(
            name,
            sub_format,
            bits,
            _make_samples(name, 2),
            extensible=True,
            valid_bits=valid_bits,
        )
        self.assertEqual(spdl.io.parse_wav(wav).audio_format, 0xFFFE)
        with self.assertRaisesRegex(ValueError, "Unsupported WAV audio format: 65534"):
            spdl.io.load_wav(wav, sample_fmt="flt")

    def test_short_extension(self) -> None:
        """A WAVE_FORMAT_EXTENSIBLE fmt chunk without the extension raises ``ValueError``."""
        wav = bytearray(make_wav("s16", 1, 16, _make_samples("s16", 2)))
        struct.pack_into("<H", wav, 20, 0xFFFE)
        with self.assertRaisesRegex(ValueError, "Unsupported WAV audio format: 65534"):
            spdl.io.load_wav(bytes(wav))


class LoadWAVStorageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = _make_samples("s16", 2)
        self.wav = make_wav("s16", 1, 16, self.samples)
        self.size = NUM_FRAMES * 2 * 4

    @parameterized.expand([("flt",), ("fltp",)])
    def test_memoryview_exact_size(self, sample_fmt: str) -> None:
        """The samples are written into a memoryview of the exact size."""
        out = np.empty(self.size // 4, dtype=np.float32)
        hyp = spdl.io.load_wav(self.wav, sample_fmt=sample_fmt, storage=memoryview(out))
        arr = spdl.io.to_numpy(hyp)
        self.assertEqual(
            arr.__array_interface__["data"][0], out.__array_interface__["data"][0]
        )
        self.assertTrue(arr.flags.writeable)
        np.testing.assert_array_equal(arr, _load(self.wav, sample_fmt=sample_fmt))
        np.testing.assert_array_equal(out.reshape(arr.shape), arr)

    def test_larger_memoryview(self) -> None:
        """The samples are written from the first byte, and the other bytes do not change."""
        buf = bytearray(b"\xab" * (self.size + 17))
        arr = _load(self.wav, sample_fmt="fltp", storage=memoryview(buf)[1:])
        np.testing.assert_array_equal(arr, _load(self.wav, sample_fmt="fltp"))
        self.assertEqual(bytes(buf[1 : 1 + self.size]), arr.tobytes())
        self.assertEqual(buf[0], 0xAB)
        self.assertEqual(bytes(buf[1 + self.size :]), b"\xab" * 16)

    def test_time_window(self) -> None:
        """A time window writes only the samples of the window."""
        window = {"time_offset_seconds": 0.0125, "duration_seconds": 0.05}
        ref = _load(self.wav, sample_fmt="flt", **window)
        out = np.zeros(self.size // 4, dtype=np.float32)
        hyp = _load(self.wav, sample_fmt="flt", storage=memoryview(out), **window)
        np.testing.assert_array_equal(hyp, ref)
        np.testing.assert_array_equal(out[ref.size :], 0)

    @parameterized.expand([("flt",), ("fltp",)])
    def test_cpu_storage(self, sample_fmt: str) -> None:
        """The samples are written into a ``CPUStorage``, which the result keeps alive."""
        storage = spdl.io.cpu_storage(self.size, pin_memory=False)
        hyp = spdl.io.load_wav(self.wav, sample_fmt=sample_fmt, storage=storage)
        del storage
        np.testing.assert_array_equal(
            spdl.io.to_numpy(hyp), _load(self.wav, sample_fmt=sample_fmt)
        )

    def test_storage_stays_pinned(self) -> None:
        """The memory of a memoryview storage stays valid while the result uses it."""
        buf = bytearray(self.size)
        mv = memoryview(buf)
        arr = _load(self.wav, sample_fmt="flt", storage=mv)
        mv.release()
        with self.assertRaises(BufferError):
            buf.extend(b"\0")
        np.testing.assert_array_equal(arr, _load(self.wav, sample_fmt="flt"))

    def test_too_small(self) -> None:
        """A storage that is too small raises ``ValueError`` and is not written."""
        msg = (
            f"storage is too small: the output needs {self.size} bytes, "
            f"but storage has {self.size - 1} bytes"
        )
        buf = bytearray(self.size - 1)
        with self.assertRaisesRegex(ValueError, msg):
            spdl.io.load_wav(self.wav, sample_fmt="flt", storage=memoryview(buf))
        self.assertEqual(buf, bytearray(self.size - 1))
        storage = spdl.io.cpu_storage(self.size - 1, pin_memory=False)
        with self.assertRaisesRegex(ValueError, msg):
            spdl.io.load_wav(self.wav, sample_fmt="flt", storage=storage)

    def test_needs_sample_fmt(self) -> None:
        """A storage without ``sample_fmt`` raises ``ValueError``."""
        with self.assertRaisesRegex(ValueError, "storage needs sample_fmt"):
            spdl.io.load_wav(self.wav, storage=memoryview(bytearray(self.size)))

    def test_invalid_memoryview(self) -> None:
        """A read-only, non-contiguous or released memoryview raises ``ValueError``."""
        released = memoryview(bytearray(self.size))
        released.release()
        cases = [
            ("read_only", memoryview(bytes(self.size))),
            ("non_contiguous", memoryview(bytearray(2 * self.size))[::2]),
            ("released", released),
        ]
        for name, mv in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "storage must be a writable"):
                    spdl.io.load_wav(self.wav, sample_fmt="flt", storage=mv)

    def test_overlap_with_input(self) -> None:
        """A storage in the memory of the input raises ``ValueError``."""
        buf = bytearray(self.wav) + bytearray(self.size)
        data = memoryview(buf)[: len(self.wav)]
        storage = memoryview(buf)[len(self.wav) - 8 :]
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            spdl.io.load_wav(data, sample_fmt="flt", storage=storage)

    def test_invalid_type(self) -> None:
        """A storage that is not a ``CPUStorage`` or a ``memoryview`` raises ``TypeError``."""
        for storage in (bytearray(self.size), np.empty(self.size, np.uint8)):
            with self.assertRaises(TypeError):
                spdl.io.load_wav(self.wav, sample_fmt="flt", storage=storage)  # type: ignore[arg-type]
