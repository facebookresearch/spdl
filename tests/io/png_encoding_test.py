# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import io
import os
import pathlib
import struct
import tempfile
import threading
import unittest
import zlib

import numpy as np
import spdl.io


def _frames(n: int, h: int = 37, w: int = 53, channels: int = 3) -> np.ndarray:
    """Images with smooth areas, edges and noise, so that each filter type has
    rows to work on."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:h, 0:w]
    base = (x * 3 + y * 5)[None, :, :, None] + np.arange(channels) * 40
    noise = rng.integers(0, 256, size=(n, h, w, channels))
    mask = rng.random(size=(n, h, w, 1)) < 0.2
    return np.where(mask, noise, base + np.arange(n)[:, None, None, None] * 7).astype(
        np.uint8
    )


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_reference(data: bytes) -> np.ndarray:
    """Decode an 8-bit, non-interlaced PNG file with the standard library: the
    chunks, zlib and the five filters of the PNG specification."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, header = 8, b"", None
    while pos < len(data):
        (size,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + size]
        (crc,) = struct.unpack(">I", data[pos + 8 + size : pos + 12 + size])
        assert zlib.crc32(kind + body) == crc, kind
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + size
    assert header is not None
    width, height, depth, color, _, _, interlace = header
    assert depth == 8 and interlace == 0
    bpp = {0: 1, 4: 2, 2: 3, 6: 4}[color]
    stride = width * bpp
    raw = zlib.decompress(idat)
    assert len(raw) == height * (stride + 1)
    out = bytearray(height * stride)
    prev = bytearray(stride)
    for r in range(height):
        kind = raw[r * (stride + 1)]
        row = bytearray(raw[r * (stride + 1) + 1 : (r + 1) * (stride + 1)])
        for i in range(stride):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            pred = [0, a, b, (a + b) >> 1, _paeth(a, b, c)][kind]
            row[i] = (row[i] + pred) & 0xFF
        out[r * stride : (r + 1) * stride] = row
        prev = row
    return np.frombuffer(bytes(out), np.uint8).reshape(height, width, bpp)


def _decode_spdl(data: bytes) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.load_image(data))


enc = spdl.io.encode_png_image

_FILTERS = ["none", "sub", "up", "average", "paeth", "adaptive"]


class PngEncodeTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        """The output decodes back bit-exact with a reference decoder, for each
        number of channels, filter and some compression levels, and with
        SPDL's decoder for RGB."""
        for channels in (1, 2, 3, 4):
            frame = _frames(1, channels=channels)[0]
            for filt in _FILTERS:
                for level in (0, 3, 12):
                    with self.subTest(channels=channels, filter=filt, level=level):
                        data = enc(frame, compression_level=level, filter=filt)
                        np.testing.assert_array_equal(_decode_reference(data), frame)
                        if channels == 3:
                            np.testing.assert_array_equal(_decode_spdl(data), frame)

    def test_gray_2d(self) -> None:
        """A 2D array is a gray image."""
        frame = _frames(1, channels=1)[0]
        self.assertEqual(
            enc(frame[..., 0]),
            enc(frame),
        )

    def test_odd_sizes_and_views(self) -> None:
        """Images of 1 pixel and odd sizes, and views that are not contiguous,
        decode back bit-exact."""
        cases = [
            _frames(1, h=1, w=1)[0],
            _frames(1, h=1, w=17)[0],
            _frames(1, h=19, w=1)[0],
            _frames(1, h=40, w=60)[0][::2, 1::3],
            _frames(1, channels=4)[0][..., :3],
        ]
        for frame in cases:
            with self.subTest(shape=frame.shape):
                data = enc(frame)
                np.testing.assert_array_equal(_decode_reference(data), frame)
                np.testing.assert_array_equal(_decode_spdl(data), frame)

    def test_compression(self) -> None:
        """Higher levels and the filters make smooth images smaller."""
        frame = np.tile(np.arange(64, dtype=np.uint8), (64, 1))[..., None].repeat(
            3, axis=2
        )

        def size(level: int = 3, filt: str = "none") -> int:
            return len(enc(frame, compression_level=level, filter=filt))

        self.assertLess(size(level=9), size(level=0))
        self.assertLess(size(filt="sub"), size(filt="none"))

    def test_default(self) -> None:
        """The default is level 3 with the filter "none"."""
        frame = _frames(1)[0]
        self.assertEqual(enc(frame), enc(frame, compression_level=3, filter="none"))

    def test_errors(self) -> None:
        frame = _frames(1)[0]
        with self.assertRaisesRegex(ValueError, "compression_level"):
            enc(frame, compression_level=13)
        with self.assertRaisesRegex(ValueError, "filter"):
            enc(frame, filter="best")
        with self.assertRaisesRegex(ValueError, "channels"):
            enc(np.zeros((4, 4, 5), np.uint8))
        with self.assertRaisesRegex(ValueError, "uint8"):
            enc(frame.astype(np.uint16))
        with self.assertRaisesRegex(ValueError, "empty"):
            enc(np.zeros((0, 4, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "batch"):
            enc(frame, num_threads=2)
        with self.assertRaisesRegex(ValueError, "batch"):
            enc(frame, packed=True)
        with self.assertRaisesRegex(ValueError, "num_threads"):
            enc([frame], num_threads=0)


class PngEncodeBatchTest(unittest.TestCase):
    def test_batch(self) -> None:
        """The batch output is the same as one image at a time, for one array
        and for lists of different sizes and channels, with 1 and 4 threads."""
        frames = _frames(9)
        expected = [enc(f) for f in frames]
        mixed = [
            _frames(1, h=10 + i, w=20 - i, channels=1 + i % 4)[0] for i in range(7)
        ]
        for num_threads in (1, 4):
            with self.subTest(num_threads=num_threads):
                self.assertEqual(
                    enc(frames, num_threads=num_threads),
                    expected,
                )
                self.assertEqual(
                    enc(mixed, num_threads=num_threads),
                    [enc(f) for f in mixed],
                )

    def test_packed(self) -> None:
        frames = _frames(5)
        expected = [enc(f) for f in frames]
        data, offsets = enc(frames, packed=True)
        self.assertEqual(offsets.dtype, np.int64)
        self.assertEqual(len(offsets), len(frames) + 1)
        self.assertEqual(
            [data[offsets[i] : offsets[i + 1]] for i in range(len(frames))],
            expected,
        )

    def test_threads(self) -> None:
        """Calls from many threads at the same time give the same bytes."""
        frames = _frames(8)
        expected = [enc(f) for f in frames]
        results: dict[int, list[bytes]] = {}

        def run(t: int) -> None:
            results[t] = [enc(f) for f in frames]

        threads = [threading.Thread(target=run, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for t in range(8):
            self.assertEqual(results[t], expected)

    def test_gil_released(self) -> None:
        """Other Python threads run while a batch encodes."""
        frames = _frames(64, h=256, w=256)
        ticks = 0
        done = threading.Event()

        def count() -> None:
            nonlocal ticks
            while not done.is_set():
                ticks += 1

        t = threading.Thread(target=count)
        t.start()
        try:
            enc(frames, compression_level=9, filter="adaptive", num_threads=1)
        finally:
            done.set()
            t.join()
        self.assertGreater(ticks, 1000)


class PngEncodeOutTest(unittest.TestCase):
    def test_bytesio(self) -> None:
        """With `out`, one image writes the bytes of the default path and
        returns their number; a batch writes the images one after another and
        returns their offsets."""
        frames = _frames(5)
        expected = [enc(f) for f in frames]
        buf = io.BytesIO()
        self.assertEqual(enc(frames[0], out=buf), len(expected[0]))
        self.assertEqual(buf.getvalue(), expected[0])
        for num_threads in (None, 1, 3):
            with self.subTest(num_threads=num_threads):
                buf = io.BytesIO()
                offsets = enc(frames, out=buf, num_threads=num_threads)
                self.assertEqual(
                    np.asarray(offsets).tolist(),
                    [0, *np.cumsum([len(e) for e in expected]).tolist()],
                )
                self.assertEqual(buf.getvalue(), b"".join(expected))

    def test_spdl_writers(self) -> None:
        """`ChainedBuffer` and `FileWriter` get the same bytes."""
        frames = _frames(4)
        expected = b"".join(enc(f) for f in frames)
        buf = spdl.io.ChainedBuffer()
        enc(frames, out=buf, num_threads=2)
        self.assertEqual(buf.getvalue(), expected)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.bin")
            with spdl.io.FileWriter(path) as f:
                enc(frames, out=f)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), expected)

    def test_large_image_in_chunks(self) -> None:
        """A large image is written in pieces of at most 64 KiB, as several
        data chunks, and decodes back bit-exact."""
        rng = np.random.default_rng(2)
        frame = rng.integers(0, 256, (400, 400, 3)).astype(np.uint8)
        pieces: list[bytes] = []

        class Recorder:
            def write(self, data: bytes) -> None:
                pieces.append(data)

        enc(frame, out=Recorder())
        self.assertGreater(len(pieces), 1)
        self.assertLessEqual(max(len(p) for p in pieces), 64 * 1024)
        data = b"".join(pieces)
        self.assertEqual(data, enc(frame))
        self.assertGreater(data.count(b"IDAT"), 1)
        np.testing.assert_array_equal(_decode_reference(data), frame)

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs /dev/full")
    def test_file_writer_error(self) -> None:
        """A `FileWriter` whose write fails raises `OSError`."""
        rng = np.random.default_rng(4)
        # Larger than the buffer of the writer, so the encoder's write fails.
        frame = rng.integers(0, 256, (1024, 1024, 3)).astype(np.uint8)
        with self.assertRaises(OSError):
            with spdl.io.FileWriter("/dev/full") as f:
                enc(frame, out=f)

    def test_encode_inside_write(self) -> None:
        """A `write` that encodes another image on the same thread does not
        change the image that is being written."""
        rng = np.random.default_rng(3)
        frame = rng.integers(0, 256, (300, 300, 3)).astype(np.uint8)
        other = rng.integers(0, 256, (200, 200, 3)).astype(np.uint8)
        pieces: list[bytes] = []

        class Reentrant:
            def write(self, data: bytes) -> None:
                pieces.append(data)
                enc(other)

        enc(frame, out=Reentrant())
        self.assertGreater(len(pieces), 1)
        self.assertEqual(b"".join(pieces), enc(frame))

    def test_write_error(self) -> None:
        class Failing:
            def write(self, data: bytes) -> None:
                raise OSError("disk full")

        with self.assertRaisesRegex(OSError, "disk full"):
            enc(_frames(1)[0], out=Failing())
        with self.assertRaisesRegex(OSError, "disk full"):
            enc(_frames(3), out=Failing())
        with self.assertRaisesRegex(ValueError, "packed"):
            # pyrefly: ignore [no-matching-overload]
            enc(_frames(2), out=io.BytesIO(), packed=True)


class PngSaveTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dir: str = self._dir.name

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _read(self, path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    def test_save_one(self) -> None:
        """One image: the file has the bytes of `encode_png_image`, for each
        number of channels and with the options, and decodes back bit-exact;
        a `PathLike` path works."""
        cases = [
            _frames(1)[0],
            _frames(1, channels=4)[0],
            _frames(1, channels=1)[0][..., 0],
            _frames(1, channels=2)[0],
        ]
        for i, frame in enumerate(cases):
            with self.subTest(shape=frame.shape):
                path = os.path.join(self.dir, f"{i}.png")
                spdl.io.save_png_image(
                    pathlib.Path(path), frame, compression_level=6, filter="paeth"
                )
                data = self._read(path)
                self.assertEqual(data, enc(frame, compression_level=6, filter="paeth"))
                np.testing.assert_array_equal(
                    _decode_reference(data).reshape(frame.shape), frame
                )

    def test_save_batch(self) -> None:
        """The files are the same as `encode_png_image` one image at a time,
        with 1 and 4 threads, for an array and for a list of arrays of
        different sizes and channels."""
        frames = _frames(9)
        expected = [enc(f, filter="up") for f in frames]
        for num_threads in (None, 1, 4):
            with self.subTest(num_threads=num_threads):
                paths = [
                    os.path.join(self.dir, f"t{num_threads}_{i}.png")
                    for i in range(len(frames))
                ]
                spdl.io.save_png_image(
                    paths, frames, filter="up", num_threads=num_threads
                )
                self.assertEqual([self._read(p) for p in paths], expected)
        mixed = [_frames(1, h=10 + i, w=12, channels=1 + i % 4)[0] for i in range(4)]
        paths = [os.path.join(self.dir, f"list_{i}.png") for i in range(4)]
        spdl.io.save_png_image(paths, mixed)
        for p, f in zip(paths, mixed, strict=True):
            np.testing.assert_array_equal(_decode_reference(self._read(p)), f)

    def test_save_errors(self) -> None:
        """Wrong arguments are rejected before any file is written; a file that
        cannot be written raises an error that names its path."""
        frames = _frames(3)
        one = os.path.join(self.dir, "x.png")
        good = [os.path.join(self.dir, f"{i}.png") for i in range(3)]
        with self.assertRaisesRegex(ValueError, "numbers"):
            spdl.io.save_png_image(good[:2], frames)
        with self.assertRaisesRegex(ValueError, "sequence of paths"):
            spdl.io.save_png_image(one, frames)
        with self.assertRaisesRegex(ValueError, "batch"):
            spdl.io.save_png_image(one, frames[0], num_threads=2)
        with self.assertRaisesRegex(ValueError, "compression_level"):
            spdl.io.save_png_image(one, frames[0], compression_level=-1)
        self.assertFalse(any(os.path.exists(p) for p in good + [one]))
        missing = os.path.join(self.dir, "no_such_dir", "1.png")
        with self.assertRaisesRegex(RuntimeError, "no_such_dir"):
            spdl.io.save_png_image([good[0], missing, good[2]], frames, num_threads=1)
        with self.assertRaisesRegex(RuntimeError, "no_such_dir"):
            spdl.io.save_png_image(missing, frames[0])

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs /dev/full")
    def test_save_write_error(self) -> None:
        """A file that fails when it is written raises an error that names its
        path."""
        with self.assertRaisesRegex(RuntimeError, "/dev/full"):
            spdl.io.save_png_image("/dev/full", _frames(1)[0])
        # Only a regular file is removed after a failed save.
        self.assertTrue(os.path.exists("/dev/full"))

    @unittest.skipIf(
        os.name != "posix" or os.geteuid() == 0, "needs a non-root POSIX user"
    )
    def test_save_keeps_file_it_cannot_open(self) -> None:
        """A file that cannot be opened is not removed."""
        path = os.path.join(self.dir, "read_only.png")
        with open(path, "wb") as f:
            f.write(b"data")
        os.chmod(path, 0o400)
        with self.assertRaisesRegex(RuntimeError, "read_only.png"):
            spdl.io.save_png_image(path, _frames(1)[0])
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"data")
