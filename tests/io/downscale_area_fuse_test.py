# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`downscale_area` in fused functions gives the same values as without fusion,
in the same native call as the decoding."""

import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import spdl.io
from spdl.io import _fuse

from ..fixture import FFMPEG_CLI, get_samples

_EXECUTE = _fuse._LazyGraph._execute


def _images(n: int = 4) -> list[bytes]:
    cmd = (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48 "
        f"-frames:v {n} sample_%03d.png"
    )
    samples = sorted(get_samples(cmd), key=lambda s: s.path)
    return [Path(s.path).read_bytes() for s in samples]


def _filter(pix_fmt: str) -> str | None:
    return spdl.io.get_video_filter_desc(pix_fmt=pix_fmt)


def _load_and_downscale(src: bytes, pix_fmt: str = "rgb24") -> np.ndarray:
    buffer = spdl.io.load_image(src, filter_desc=_filter(pix_fmt))
    return spdl.io.downscale_area(buffer, 2)


class DownscaleAreaFuseTest(unittest.TestCase):
    def assert_native_calls(self, fn, args, expected, cache=False) -> None:
        """The fused function gives the values of the function without fusion,
        with the expected number of native calls for each call."""
        with _fuse._suspend():
            ref = fn(*args)
        fused = spdl.io.fuse(fn, cache=cache)
        counts = []
        for _ in expected:
            with mock.patch.object(
                _fuse._LazyGraph, "_execute", autospec=True, side_effect=_EXECUTE
            ) as execute:
                out = fused(*args)
            counts.append(execute.call_count)
            self.assertIsInstance(out, np.ndarray)
            np.testing.assert_array_equal(out, ref)
        # Without the GIL, fused functions run eagerly, with no native program.
        if _fuse._gil_enabled():
            self.assertEqual(counts, expected)

    def test_matches_separate_calls(self) -> None:
        """Gray, RGB and RGBA images, in one native call with the decoding."""
        src = _images(1)[0]
        for pix_fmt in ("gray", "rgb24", "rgba"):
            self.assert_native_calls(_load_and_downscale, (src, pix_fmt), [1, 1])

    def test_matches_load_then_downscale(self) -> None:
        """The values are those of the decoded image downscaled after."""
        src = _images(1)[0]
        image = spdl.io.to_numpy(spdl.io.load_image(src, filter_desc=_filter("rgb24")))

        out = spdl.io.fuse(_load_and_downscale)(src)

        np.testing.assert_array_equal(out, spdl.io.downscale_area(image, 2))
        self.assertEqual(out.shape, (24, 32, 3))

    def test_cache(self) -> None:
        """With `cache=True`, the traced program is used without the function."""
        src = _images(1)[0]
        self.assert_native_calls(_load_and_downscale, (src,), [1, 0, 0], cache=True)

    def test_factors_and_to_numpy(self) -> None:
        """Other factors, and `to_numpy` of the output in the fused function."""
        src = _images(1)[0]

        def run(src: bytes) -> np.ndarray:
            buffer = spdl.io.load_image(src, filter_desc=_filter("rgb24"))
            return spdl.io.to_numpy(spdl.io.downscale_area(buffer, (4, 8)))

        self.assert_native_calls(run, (src,), [1, 0], cache=True)

    def test_batch_and_list(self) -> None:
        """A batch buffer, and a list of buffers."""
        srcs = _images(3)

        def batch(srcs: list[bytes]) -> np.ndarray:
            buffer = spdl.io.load_image_batch(
                srcs, width=None, height=None, pix_fmt="rgb24"
            )
            return spdl.io.downscale_area(buffer, 2)

        def as_list(srcs: list[bytes]) -> list[np.ndarray]:
            buffers = [
                spdl.io.load_image(s, filter_desc=_filter("rgb24")) for s in srcs
            ]
            return spdl.io.downscale_area(buffers, 2)

        out = spdl.io.fuse(batch)(srcs)
        self.assertEqual(out.shape, (3, 24, 32, 3))
        outputs = spdl.io.fuse(as_list)(srcs)
        self.assertEqual(len(outputs), 3)
        for image, o in zip(out, outputs, strict=True):
            np.testing.assert_array_equal(image, o)
        with _fuse._suspend():
            np.testing.assert_array_equal(out, batch(srcs))

    def test_batch_with_threads(self) -> None:
        """`num_threads` is used in a fused function too, and checked."""
        srcs = _images(8)

        def batch(srcs: list[bytes], num_threads: int) -> np.ndarray:
            buffer = spdl.io.load_image_batch(
                srcs, width=None, height=None, pix_fmt="rgb24"
            )
            return spdl.io.downscale_area(buffer, 2, num_threads=num_threads)

        with _fuse._suspend():
            expected = batch(srcs, 1)
        np.testing.assert_array_equal(spdl.io.fuse(batch)(srcs, 4), expected)
        with self.assertRaisesRegex(ValueError, "threads"):
            spdl.io.fuse(batch)(srcs, 0)

    def test_list_of_materialized_buffers(self) -> None:
        """A list of buffers that Python already used gives their values."""
        srcs = _images(3)

        def as_list(srcs: list[bytes]) -> list[np.ndarray]:
            buffers = [
                spdl.io.load_image(s, filter_desc=_filter("rgb24")) for s in srcs
            ]
            for b in buffers:
                # Python needs the values, so the buffers are materialized.
                b.__array_interface__  # noqa: B018
            return spdl.io.downscale_area(buffers, 2)

        outputs = spdl.io.fuse(as_list)(srcs)
        with _fuse._suspend():
            expected = as_list(srcs)
        self.assertEqual(len(outputs), 3)
        for o, e in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(o, e)

    def test_threads(self) -> None:
        """One fused function called from many threads."""
        srcs = _images(4)
        expected = [_load_and_downscale(s) for s in srcs]
        fused = spdl.io.fuse(_load_and_downscale, cache=True)
        errors: list[BaseException] = []
        outputs: dict[int, np.ndarray] = {}

        def run(i: int) -> None:
            try:
                for _ in range(10):
                    outputs[i] = fused(srcs[i % len(srcs)])
            except BaseException as e:  # noqa: B036
                errors.append(e)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        for i, out in outputs.items():
            np.testing.assert_array_equal(out, expected[i % len(srcs)])

    def test_errors(self) -> None:
        """A size that is not a multiple fails when the program runs; other
        inputs fail when the call is recorded."""
        src = _images(1)[0]

        def not_multiple(src: bytes) -> np.ndarray:
            return spdl.io.downscale_area(spdl.io.load_image(src), 5)

        with self.assertRaisesRegex(ValueError, "multiple"):
            spdl.io.fuse(not_multiple)(src)

        def frames(src: bytes) -> np.ndarray:
            packets = spdl.io.demux_image(src)
            frames = spdl.io.decode_packets(packets)
            return spdl.io.downscale_area(frames, 2)  # type: ignore[call-overload]

        with self.assertRaises((TypeError, ValueError)):
            spdl.io.fuse(frames)(src)

        image = np.zeros((48, 64, 3), dtype=np.uint8)

        def mixed(src: bytes) -> list[np.ndarray]:
            return spdl.io.downscale_area([spdl.io.load_image(src), image], 2)

        if _fuse._gil_enabled():  # Without the GIL, nothing is recorded.
            with self.assertRaisesRegex(TypeError, "mixed"):
                spdl.io.fuse(mixed)(src)

        def bad_factor(src: bytes) -> np.ndarray:
            return spdl.io.downscale_area(spdl.io.load_image(src), 0)

        with self.assertRaisesRegex(ValueError, "from 1 to 255"):
            spdl.io.fuse(bad_factor)(src)
