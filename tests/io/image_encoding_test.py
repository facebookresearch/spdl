# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`encode_webp_image` and `save_webp_image` encode WebP images that
`load_image` decodes back: bit-exact for lossless images, also from many
threads."""

import importlib
import io
import os
import pathlib
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import cast
from unittest import mock

import numpy as np
import spdl.io


def _has_webp_encoder() -> bool:
    try:
        importlib.import_module("spdl.io.lib")._import_libspdl_webp()
    except ImportError:
        return False
    return True


def _frames(n: int, height: int = 144, width: int = 320, channels: int = 3):
    """Images with flat areas, edges and noise, like rendered frames."""
    rng = np.random.default_rng(0)
    frames = np.zeros((n, height, width, channels), dtype=np.uint8)
    y, x = np.mgrid[0:height, 0:width]
    for i in range(n):
        frames[i, ..., 0] = (x * 255 // width + i) % 256
        frames[i, ..., 1] = (y * 255 // height) % 256
        frames[i, ..., 2] = ((x // 16 + y // 16 + i) % 2) * 200
        patch = frames[i, height // 7 : height // 2, width // 8 + i : width // 3 + i]
        patch[...] = rng.integers(0, 256, patch.shape).astype(np.uint8)
        if channels == 4:
            frames[i, ..., 3] = 255
    return frames


def _decode(data: bytes) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.load_image(data))


enc = spdl.io.encode_webp_image


def enc1(frame: np.ndarray) -> bytes:
    """Encode one image with the default options."""
    return cast(bytes, enc(frame))


@unittest.skipUnless(_has_webp_encoder(), "SPDL is built without libwebp")
class EncodeWebpTest(unittest.TestCase):
    def test_lossless_round_trip(self) -> None:
        """Every lossless effort level decodes back to the same values."""
        frame = _frames(1)[0]
        for effort in (None, 0, 3, 9):
            with self.subTest(effort=effort):
                data = enc(frame, effort=effort)
                self.assertEqual(data[:4], b"RIFF")
                self.assertEqual(data[8:12], b"WEBP")
                np.testing.assert_array_equal(_decode(data), frame)

    def test_default(self) -> None:
        """The default is lossless encoding with `effort=0`."""
        frame = _frames(1)[0]
        self.assertEqual(enc(frame), enc(frame, lossless=True, effort=0))

    def test_lossless_rgba(self) -> None:
        """An opaque RGBA image decodes back to its RGB values."""
        frame = _frames(1, channels=4)[0]
        np.testing.assert_array_equal(_decode(enc(frame)), frame[..., :3])

    def test_lossy(self) -> None:
        """A lossy image decodes to values close to the input, and a higher
        quality makes a larger output."""
        frame = _frames(1)[0]
        low = enc(frame, lossless=False, quality=30)
        high = enc(frame, lossless=False, quality=95)
        self.assertLess(len(low), len(high))
        decoded = _decode(high).astype(np.int32)
        self.assertEqual(decoded.shape, frame.shape)
        self.assertLess(np.abs(decoded - frame).mean(), 10)

    def test_not_contiguous(self) -> None:
        """A view that is not C-contiguous is encoded as its values."""
        frames = _frames(2)
        view = frames[:, ::2, 1::3]
        np.testing.assert_array_equal(_decode(enc(view[0])), view[0])
        out = cast(list[bytes], enc(view))
        np.testing.assert_array_equal(_decode(out[1]), view[1])

    def test_odd_size(self) -> None:
        frame = _frames(1, height=33, width=17)[0]
        np.testing.assert_array_equal(_decode(enc(frame)), frame)

    def test_batch(self) -> None:
        """The batch output is the same as encoding one image at a time, in
        the order of the input, from an array or from a list of arrays of
        different sizes."""
        frames = _frames(9)
        expected = [enc1(f) for f in frames]
        for num_threads in (None, 1, 4):
            with self.subTest(num_threads=num_threads):
                self.assertEqual(enc(frames, num_threads=num_threads), expected)
        self.assertEqual(enc(list(frames)), expected)
        mixed = [_frames(1, 40, 60)[0], frames[0], _frames(1, 7, 5)[0]]
        for f, data in zip(mixed, enc(mixed), strict=True):
            np.testing.assert_array_equal(_decode(data), f)

    def test_packed(self) -> None:
        """Image `i` of the packed output is `data[offsets[i]:offsets[i+1]]`."""
        frames = _frames(5)
        data, offsets = enc(frames, packed=True)
        self.assertEqual(offsets.dtype, np.int64)
        self.assertEqual(offsets.shape, (6,))
        self.assertEqual(offsets[0], 0)
        self.assertEqual(offsets[-1], len(data))
        for i, f in enumerate(frames):
            np.testing.assert_array_equal(_decode(data[offsets[i] : offsets[i + 1]]), f)

    def test_many_threads(self) -> None:
        """Calls from many threads at the same time give the same output as
        calls from one thread."""
        frames = _frames(32)
        expected = [enc1(f) for f in frames]
        barrier = threading.Barrier(8)

        def run(t: int) -> list[bytes]:
            barrier.wait()
            return [enc(frames[i]) for i in range(t, 32, 8)]

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(run, range(8)))
        for t, out in enumerate(results):
            self.assertEqual(out, expected[t::8])
        with ThreadPoolExecutor(4) as pool:
            batches = list(pool.map(lambda _: enc(frames), range(4)))
        for b in batches:
            self.assertEqual(b, expected)

    def test_errors(self) -> None:
        frame = _frames(1)[0]
        with self.assertRaisesRegex(ValueError, "quality"):
            enc(frame, quality=80)
        with self.assertRaisesRegex(ValueError, "quality"):
            enc(frame, lossless=False, quality=101)
        with self.assertRaisesRegex(ValueError, "effort"):
            enc(frame, effort=10)
        with self.assertRaisesRegex(ValueError, "effort"):
            enc(frame, lossless=False, effort=7)
        with self.assertRaisesRegex(ValueError, "channels"):
            enc(frame[..., :2].copy())
        with self.assertRaisesRegex(ValueError, "uint8"):
            enc(frame.astype(np.float32))
        with self.assertRaisesRegex(ValueError, "shape"):
            enc(frame[..., 0])
        with self.assertRaisesRegex(ValueError, "num_threads"):
            enc([frame], num_threads=0)
        with self.assertRaisesRegex(ValueError, "batch"):
            enc(frame, num_threads=2)
        with self.assertRaisesRegex(ValueError, "batch"):
            enc(frame, packed=True)

    def test_gil_released(self) -> None:
        """Other Python threads run while a batch is encoded."""
        frames = _frames(64)
        ticks = 0
        done = threading.Event()

        def count() -> None:
            nonlocal ticks
            while not done.is_set():
                ticks += 1

        t = threading.Thread(target=count)
        t.start()
        try:
            enc(frames, effort=3, num_threads=1)
        finally:
            done.set()
            t.join()
        self.assertGreater(ticks, 1000)


class _Recorder:
    """A writer that keeps the pieces."""

    def __init__(self) -> None:
        self.pieces: list[bytes] = []

    def write(self, data: bytes) -> int:
        self.pieces.append(data)
        return len(data)


class _Failing:
    def __init__(self, after: int = 0) -> None:
        self.after = after

    def write(self, data: bytes) -> None:
        if self.after == 0:
            raise OSError("disk full")
        self.after -= 1


@unittest.skipUnless(_has_webp_encoder(), "SPDL is built without libwebp")
class EncodeWebpOutTest(unittest.TestCase):
    def test_bytesio(self) -> None:
        """With `out`, one image writes the bytes of the default path and
        returns their number; a batch writes the images one after another and
        returns their offsets."""
        frames = _frames(5)
        expected = [enc1(f) for f in frames]
        buf = io.BytesIO()
        self.assertEqual(enc(frames[0], out=buf), len(expected[0]))
        self.assertEqual(buf.getvalue(), expected[0])
        for num_threads in (None, 1, 3):
            with self.subTest(num_threads=num_threads):
                buf = io.BytesIO()
                buf.write(b"head")
                offsets = enc(frames, out=buf, num_threads=num_threads)
                self.assertEqual(np.asarray(offsets).dtype, np.int64)
                self.assertEqual(
                    np.asarray(offsets).tolist(),
                    [0, *np.cumsum([len(e) for e in expected]).tolist()],
                )
                self.assertEqual(buf.getvalue(), b"head" + b"".join(expected))
        buf = io.BytesIO()
        enc(list(frames), out=buf)
        self.assertEqual(buf.getvalue(), b"".join(expected))

    def test_spdl_writers(self) -> None:
        """`ChainedBuffer` and `FileWriter` get the same bytes, written without
        the GIL."""
        frames = _frames(4)
        expected = [enc1(f) for f in frames]
        buf = spdl.io.ChainedBuffer()
        self.assertEqual(enc(frames[0], out=buf), len(expected[0]))
        offsets = enc(frames, out=buf, num_threads=2)
        self.assertEqual(int(np.asarray(offsets)[-1]), sum(len(e) for e in expected))
        self.assertEqual(buf.getvalue(), expected[0] + b"".join(expected))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.bin")
            with spdl.io.FileWriter(path) as f:
                enc(frames, out=f)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"".join(expected))

    def test_chained_buffer_exported(self) -> None:
        """A `ChainedBuffer` with an exported view raises `BufferError`."""
        buf = spdl.io.ChainedBuffer()
        view = memoryview(buf)
        try:
            with self.assertRaises(BufferError):
                enc(_frames(1)[0], out=buf)
        finally:
            view.release()

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs /dev/full")
    def test_file_writer_error(self) -> None:
        """A `FileWriter` whose write fails raises `OSError`."""
        rng = np.random.default_rng(4)
        # Larger than the buffer of the writer, so the encoder's write fails.
        frame = rng.integers(0, 256, (1024, 1024, 3)).astype(np.uint8)
        with self.assertRaises(OSError):
            with spdl.io.FileWriter("/dev/full") as f:
                enc(frame, out=f)

    def test_file(self) -> None:
        """A file, buffered or not (a raw file can write part of a piece)."""
        frames = _frames(3)
        expected = b"".join(enc1(f) for f in frames)
        with tempfile.TemporaryDirectory() as d:
            for buffering in (-1, 0):
                path = os.path.join(d, f"{buffering}.bin")
                with open(path, "wb", buffering=buffering) as f:
                    enc(frames, out=f)
                with open(path, "rb") as f:
                    self.assertEqual(f.read(), expected)

    def test_pieces(self) -> None:
        """A large image is written in pieces, of at most 64 KiB except a piece
        that libwebp makes larger; together they are the default output."""
        rng = np.random.default_rng(1)
        frame = rng.integers(0, 256, (512, 512, 3)).astype(np.uint8)
        rec = _Recorder()
        size = enc(frame, out=rec)
        self.assertGreater(len(rec.pieces), 1)
        self.assertEqual(b"".join(rec.pieces), enc(frame))
        self.assertEqual(size, sum(len(p) for p in rec.pieces))

    def test_writer_keeps_data(self) -> None:
        """A writer can keep the data it gets, also as a NumPy view."""
        frames = _frames(3)
        kept: list[np.ndarray] = []

        class Keeper:
            def write(self, data: bytes) -> None:
                kept.append(np.frombuffer(data, dtype=np.uint8))

        enc(frames, out=Keeper())
        self.assertEqual(
            b"".join(k.tobytes() for k in kept), b"".join(enc1(f) for f in frames)
        )

    def test_write_return_values(self) -> None:
        """A `write` that returns `None` or `True` has written all the bytes."""
        frames = _frames(2)
        expected = b"".join(enc1(f) for f in frames)

        class Writer:
            def __init__(self, ret: object) -> None:
                self.ret = ret
                self.got: list[bytes] = []

            def write(self, data: bytes) -> object:
                self.got.append(data)
                return self.ret

        for ret in (None, True):
            with self.subTest(ret=ret):
                w = Writer(ret)
                enc(frames, out=w)
                self.assertEqual(b"".join(w.got), expected)

    def test_write_error(self) -> None:
        """An exception of `write` stops the work and is raised."""
        frames = _frames(4)
        with self.assertRaisesRegex(OSError, "disk full"):
            enc(frames[0], out=_Failing())
        with self.assertRaisesRegex(OSError, "disk full"):
            enc(frames, out=_Failing(after=2))

    def test_packed_with_out(self) -> None:
        with self.assertRaisesRegex(ValueError, "packed"):
            # pyrefly: ignore [no-matching-overload]
            enc(_frames(2), out=io.BytesIO(), packed=True)

    def test_many_threads(self) -> None:
        """Threads, each with its own `BytesIO`, get the same bytes."""
        frames = _frames(16)
        expected = b"".join(enc1(f) for f in frames)

        def run(_: int) -> bytes:
            buf = io.BytesIO()
            for f in frames:
                enc(f, out=buf)
            return buf.getvalue()

        with ThreadPoolExecutor(8) as pool:
            for out in pool.map(run, range(8)):
                self.assertEqual(out, expected)

    def test_gil_released(self) -> None:
        """Other Python threads run while a batch is encoded to a Python
        writer."""
        frames = _frames(64)
        ticks = 0
        done = threading.Event()

        def count() -> None:
            nonlocal ticks
            while not done.is_set():
                ticks += 1

        t = threading.Thread(target=count)
        t.start()
        try:
            enc(frames, effort=3, num_threads=1, out=io.BytesIO())
        finally:
            done.set()
            t.join()
        self.assertGreater(ticks, 1000)


@unittest.skipUnless(_has_webp_encoder(), "SPDL is built without libwebp")
class SaveWebpTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dir: str = self._dir.name

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _read(self, path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    def test_save_one(self) -> None:
        """One image: the file has the bytes of `encode_webp_image`, with the
        options and for RGBA, and decodes back bit-exact; a `PathLike` path
        works."""
        frame = _frames(1)[0]
        path = os.path.join(self.dir, "a.webp")
        spdl.io.save_webp_image(path, frame)
        self.assertEqual(self._read(path), enc(frame))
        np.testing.assert_array_equal(spdl.io.to_numpy(spdl.io.load_image(path)), frame)
        path = os.path.join(self.dir, "lossy.webp")
        spdl.io.save_webp_image(
            pathlib.Path(path), frame, lossless=False, quality=50, effort=2
        )
        self.assertEqual(
            self._read(path), enc(frame, lossless=False, quality=50, effort=2)
        )
        rgba = _frames(1, channels=4)[0]
        path = os.path.join(self.dir, "rgba.webp")
        spdl.io.save_webp_image(path, rgba)
        self.assertEqual(self._read(path), enc(rgba))

    def test_save_batch(self) -> None:
        """The files are the same as `encode_webp_image` one image at a time,
        with 1 and 4 threads, for an array and for a list of arrays."""
        frames = _frames(9)
        expected = [enc1(f) for f in frames]
        for num_threads in (None, 1, 4):
            with self.subTest(num_threads=num_threads):
                paths = [
                    os.path.join(self.dir, f"t{num_threads}_{i}.webp")
                    for i in range(len(frames))
                ]
                spdl.io.save_webp_image(paths, frames, num_threads=num_threads)
                self.assertEqual([self._read(p) for p in paths], expected)
        paths = [os.path.join(self.dir, f"list_{i}.webp") for i in range(3)]
        spdl.io.save_webp_image(paths, list(frames[:3]))
        for p, f in zip(paths, frames[:3], strict=True):
            np.testing.assert_array_equal(spdl.io.to_numpy(spdl.io.load_image(p)), f)

    def test_save_errors(self) -> None:
        """Wrong arguments are rejected before any file is written; a file that
        cannot be written raises an error that names its path."""
        frames = _frames(3)
        one = os.path.join(self.dir, "x.webp")
        good = [os.path.join(self.dir, f"{i}.webp") for i in range(3)]
        with self.assertRaisesRegex(ValueError, "numbers"):
            spdl.io.save_webp_image(good[:2], frames)
        with self.assertRaisesRegex(ValueError, "sequence of paths"):
            spdl.io.save_webp_image(one, frames)
        with self.assertRaisesRegex(ValueError, "sequence of paths"):
            spdl.io.save_webp_image(good[:1], frames[0])
        with self.assertRaisesRegex(ValueError, "batch"):
            spdl.io.save_webp_image(one, frames[0], num_threads=2)
        with self.assertRaisesRegex(ValueError, "quality"):
            spdl.io.save_webp_image(one, frames[0], quality=50)
        self.assertFalse(any(os.path.exists(p) for p in good + [one]))
        missing = os.path.join(self.dir, "no_such_dir", "1.webp")
        with self.assertRaisesRegex(RuntimeError, "no_such_dir"):
            spdl.io.save_webp_image([good[0], missing, good[2]], frames, num_threads=1)
        with self.assertRaisesRegex(RuntimeError, "no_such_dir"):
            spdl.io.save_webp_image(missing, frames[0])

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs /dev/full")
    def test_save_write_error(self) -> None:
        """A file that fails when it is written raises an error that names its
        path."""
        with self.assertRaisesRegex(RuntimeError, "/dev/full"):
            spdl.io.save_webp_image("/dev/full", _frames(1)[0])
        # Only a regular file is removed after a failed save.
        self.assertTrue(os.path.exists("/dev/full"))

    @unittest.skipIf(
        os.name != "posix" or os.geteuid() == 0, "needs a non-root POSIX user"
    )
    def test_save_keeps_file_it_cannot_open(self) -> None:
        """A file that cannot be opened is not removed."""
        path = os.path.join(self.dir, "read_only.webp")
        with open(path, "wb") as f:
            f.write(b"data")
        os.chmod(path, 0o400)
        with self.assertRaisesRegex(RuntimeError, "read_only.webp"):
            spdl.io.save_webp_image(path, _frames(1)[0])
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"data")

    def test_save_releases_gil(self) -> None:
        """Other Python threads run while a batch is encoded and written."""
        frames = _frames(64)
        paths = [os.path.join(self.dir, f"{i}.webp") for i in range(len(frames))]
        ticks = 0
        done = threading.Event()

        def count() -> None:
            nonlocal ticks
            while not done.is_set():
                ticks += 1

        t = threading.Thread(target=count)
        t.start()
        try:
            spdl.io.save_webp_image(paths, frames, effort=3, num_threads=1)
        finally:
            done.set()
            t.join()
        self.assertGreater(ticks, 1000)


class EncodeWithoutLibwebpTest(unittest.TestCase):
    def test_error_without_extension(self) -> None:
        """Without the extension, the error tells that SPDL is built without
        libwebp."""

        def fail() -> object:
            raise ImportError("not built")

        with tempfile.TemporaryDirectory() as d:
            with mock.patch("spdl.io.lib._import_libspdl_webp", fail):
                with self.assertRaisesRegex(RuntimeError, "libwebp"):
                    spdl.io.encode_webp_image(_frames(1)[0])
                with self.assertRaisesRegex(RuntimeError, "libwebp"):
                    spdl.io.save_webp_image(os.path.join(d, "a.webp"), _frames(1)[0])
