# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`encode_image` and `encode_images` encode WebP images that `load_image`
decodes back: bit-exact for lossless images, also from many threads."""

import importlib
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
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


@unittest.skipUnless(_has_webp_encoder(), "SPDL is built without libwebp")
class EncodeWebpTest(unittest.TestCase):
    def test_lossless_round_trip(self) -> None:
        """Every lossless effort level decodes back to the same values."""
        frame = _frames(1)[0]
        for effort in (None, 0, 3, 9):
            with self.subTest(effort=effort):
                config = spdl.io.webp_encode_config(effort=effort)
                data = spdl.io.encode_image(frame, "webp", encode_config=config)
                self.assertEqual(data[:4], b"RIFF")
                self.assertEqual(data[8:12], b"WEBP")
                np.testing.assert_array_equal(_decode(data), frame)

    def test_lossless_rgba(self) -> None:
        """An opaque RGBA image decodes back to its RGB values."""
        frame = _frames(1, channels=4)[0]
        data = spdl.io.encode_image(frame, "webp")
        np.testing.assert_array_equal(_decode(data), frame[..., :3])

    def test_lossy(self) -> None:
        """A lossy image decodes to values close to the input, and a higher
        quality makes a larger output."""
        frame = _frames(1)[0]
        low = spdl.io.encode_image(
            frame,
            "webp",
            encode_config=spdl.io.webp_encode_config(lossless=False, quality=30),
        )
        high = spdl.io.encode_image(
            frame,
            encode_config=spdl.io.webp_encode_config(lossless=False, quality=95),
        )
        self.assertLess(len(low), len(high))
        decoded = _decode(high).astype(np.int32)
        self.assertEqual(decoded.shape, frame.shape)
        self.assertLess(np.abs(decoded - frame).mean(), 10)

    def test_not_contiguous(self) -> None:
        """A view that is not C-contiguous is encoded as its values."""
        frames = _frames(2)
        view = frames[:, ::2, 1::3]
        data = spdl.io.encode_image(view[0], "webp")
        np.testing.assert_array_equal(_decode(data), view[0])
        out = spdl.io.encode_images(view, "webp")
        np.testing.assert_array_equal(_decode(out[1]), view[1])

    def test_odd_size(self) -> None:
        frame = _frames(1, height=33, width=17)[0]
        data = spdl.io.encode_image(frame, "webp")
        np.testing.assert_array_equal(_decode(data), frame)

    def test_batch(self) -> None:
        """The batch output is the same as encoding one image at a time, in
        the order of the input, from an array or from a list of arrays of
        different sizes."""
        frames = _frames(9)
        expected = [spdl.io.encode_image(f, "webp") for f in frames]
        for num_threads in (None, 1, 4):
            with self.subTest(num_threads=num_threads):
                self.assertEqual(
                    spdl.io.encode_images(frames, "webp", num_threads=num_threads),
                    expected,
                )
        mixed = [_frames(1, 40, 60)[0], frames[0], _frames(1, 7, 5)[0]]
        out = spdl.io.encode_images(mixed, "webp")
        for f, data in zip(mixed, out, strict=True):
            np.testing.assert_array_equal(_decode(data), f)

    def test_packed(self) -> None:
        """Image `i` of the packed output is `data[offsets[i]:offsets[i+1]]`."""
        frames = _frames(5)
        data, offsets = spdl.io.encode_images(frames, "webp", packed=True)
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
        expected = [spdl.io.encode_image(f, "webp") for f in frames]
        barrier = threading.Barrier(8)

        def run(t: int) -> list[bytes]:
            barrier.wait()
            return [spdl.io.encode_image(frames[i], "webp") for i in range(t, 32, 8)]

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(run, range(8)))
        for t, out in enumerate(results):
            self.assertEqual(out, expected[t::8])
        with ThreadPoolExecutor(4) as pool:
            batches = list(
                pool.map(lambda _: spdl.io.encode_images(frames, "webp"), range(4))
            )
        for b in batches:
            self.assertEqual(b, expected)

    def test_config(self) -> None:
        """The configuration keeps its values, cannot be changed, and shows
        them; the default encodes as `effort=0` without loss."""
        config = spdl.io.webp_encode_config(lossless=False, quality=75.0, effort=2)
        self.assertIsInstance(config, spdl.io.WebPEncodeConfig)
        self.assertEqual(
            (config.lossless, config.quality, config.effort), (False, 75.0, 2)
        )
        self.assertEqual(
            repr(config), "WebPEncodeConfig(lossless=False, quality=75.0, effort=2)"
        )
        with self.assertRaises(AttributeError):
            config.effort = 3  # pyrefly: ignore [read-only]
        default = spdl.io.webp_encode_config()
        self.assertEqual(
            repr(default), "WebPEncodeConfig(lossless=True, quality=None, effort=None)"
        )
        frame = _frames(1)[0]
        self.assertEqual(
            spdl.io.encode_image(frame),
            spdl.io.encode_image(
                frame, encode_config=spdl.io.webp_encode_config(effort=0)
            ),
        )

    def test_errors(self) -> None:
        frame = _frames(1)[0]
        with self.assertRaisesRegex(ValueError, "format"):
            spdl.io.encode_image(frame, "gif")
        with self.assertRaisesRegex(ValueError, "quality"):
            spdl.io.webp_encode_config(quality=80)
        with self.assertRaisesRegex(ValueError, "quality"):
            spdl.io.webp_encode_config(lossless=False, quality=101)
        with self.assertRaisesRegex(ValueError, "effort"):
            spdl.io.webp_encode_config(effort=10)
        with self.assertRaisesRegex(ValueError, "effort"):
            spdl.io.webp_encode_config(lossless=False, effort=7)
        with self.assertRaisesRegex(TypeError, "WebPEncodeConfig"):
            bad_config: object = object()
            # pyrefly: ignore [bad-argument-type]
            spdl.io.encode_image(frame, encode_config=bad_config)
        with self.assertRaisesRegex(ValueError, "channels"):
            spdl.io.encode_image(frame[..., :2].copy(), "webp")
        with self.assertRaisesRegex(ValueError, "uint8"):
            spdl.io.encode_image(frame.astype(np.float32), "webp")
        with self.assertRaisesRegex(ValueError, "num_threads"):
            spdl.io.encode_images([frame], "webp", num_threads=0)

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
            spdl.io.encode_images(
                frames,
                encode_config=spdl.io.webp_encode_config(effort=3),
                num_threads=1,
            )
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

    def test_save_image(self) -> None:
        """`save_image` writes the bytes of `encode_image`, for each case of
        the extension, and they decode back bit-exact."""
        frame = _frames(1)[0]
        for name in ("a.webp", "b.WEBP"):
            path = os.path.join(self.dir, name)
            spdl.io.save_image(path, frame)
            data = self._read(path)
            self.assertEqual(data, spdl.io.encode_image(frame, "webp"))
            np.testing.assert_array_equal(
                spdl.io.to_numpy(spdl.io.load_image(path)), frame
            )

    def test_save_image_options(self) -> None:
        """The WebP options and RGBA data are passed to the encoder."""
        frame = _frames(1)[0]
        path = os.path.join(self.dir, "lossy.webp")
        config = spdl.io.webp_encode_config(lossless=False, quality=50, effort=2)
        spdl.io.save_image(path, frame, encode_config=config)
        self.assertEqual(
            self._read(path), spdl.io.encode_image(frame, encode_config=config)
        )
        rgba = _frames(1, channels=4)[0]
        path = os.path.join(self.dir, "rgba.webp")
        spdl.io.save_image(path, rgba, pix_fmt="rgba")
        self.assertEqual(self._read(path), spdl.io.encode_image(rgba, "webp"))

    def test_save_image_errors(self) -> None:
        frame = _frames(1)[0]
        path = os.path.join(self.dir, "x.webp")
        with self.assertRaisesRegex(ValueError, "qscale"):
            spdl.io.save_image(path, frame, qscale=3)
        with self.assertRaisesRegex(ValueError, "colorspace"):
            spdl.io.save_image(path, frame, colorspace="bt709")
        with self.assertRaisesRegex(ValueError, "pix_fmt"):
            spdl.io.save_image(path, frame, pix_fmt="bgr24")
        with self.assertRaisesRegex(ValueError, "shape"):
            spdl.io.save_image(path, frame, pix_fmt="rgba")
        with self.assertRaisesRegex(ValueError, "WebP only"):
            spdl.io.save_image(
                os.path.join(self.dir, "x.png"),
                frame,
                encode_config=spdl.io.webp_encode_config(effort=1),
            )
        self.assertFalse(os.path.exists(path))

    def test_save_images(self) -> None:
        """The files are the same as `encode_image` one image at a time, with
        1 and 4 threads, for an array and for a list of arrays."""
        frames = _frames(9)
        expected = [spdl.io.encode_image(f, "webp") for f in frames]
        for num_threads in (1, 4):
            with self.subTest(num_threads=num_threads):
                paths = [
                    os.path.join(self.dir, f"t{num_threads}_{i}.webp")
                    for i in range(len(frames))
                ]
                spdl.io.save_images(paths, frames, num_threads=num_threads)
                self.assertEqual([self._read(p) for p in paths], expected)
        paths = [os.path.join(self.dir, f"list_{i}.webp") for i in range(3)]
        spdl.io.save_images(paths, list(frames[:3]))
        for p, f in zip(paths, frames[:3], strict=True):
            np.testing.assert_array_equal(spdl.io.to_numpy(spdl.io.load_image(p)), f)

    def test_save_images_errors(self) -> None:
        """A path that is not WebP and a wrong number of paths are rejected
        before any file is written; a file that cannot be written raises an
        error that names its path."""
        frames = _frames(3)
        good = [os.path.join(self.dir, f"{i}.webp") for i in range(3)]
        bad = os.path.join(self.dir, "1.png")
        with self.assertRaisesRegex(ValueError, "1.png"):
            spdl.io.save_images([good[0], bad, good[2]], frames)
        with self.assertRaisesRegex(ValueError, "numbers"):
            spdl.io.save_images(good[:2], frames)
        self.assertFalse(any(os.path.exists(p) for p in good))
        missing = os.path.join(self.dir, "no_such_dir", "1.webp")
        with self.assertRaisesRegex(RuntimeError, "no_such_dir"):
            spdl.io.save_images([good[0], missing, good[2]], frames, num_threads=1)

    def test_save_images_releases_gil(self) -> None:
        """Other Python threads run while `save_images` encodes and writes."""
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
            spdl.io.save_images(
                paths,
                frames,
                encode_config=spdl.io.webp_encode_config(effort=3),
                num_threads=1,
            )
        finally:
            done.set()
            t.join()
        self.assertGreater(ticks, 1000)


class EncodeWithoutLibwebpTest(unittest.TestCase):
    def test_error_without_extension(self) -> None:
        """Without the extension, the error tells that SPDL is built without
        libwebp."""
        from spdl.io import _image_encoding

        def fail() -> object:
            raise ImportError("not built")

        with mock.patch("spdl.io.lib._import_libspdl_webp", fail):
            with self.assertRaisesRegex(RuntimeError, "libwebp"):
                _image_encoding.encode_image(_frames(1)[0], "webp")

    def test_save_image_error_without_extension(self) -> None:
        def fail() -> object:
            raise ImportError("not built")

        with tempfile.TemporaryDirectory() as d:
            with mock.patch("spdl.io.lib._import_libspdl_webp", fail):
                with self.assertRaisesRegex(RuntimeError, "libwebp"):
                    spdl.io.save_image(os.path.join(d, "a.webp"), _frames(1)[0])
