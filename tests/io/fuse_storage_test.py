# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`storage=` in fused functions: with `cache=True`, a `memoryview` or a
`CPUStorage` argument is a destination input of the cached program."""

import contextlib
import gc
import inspect
import unittest
from collections.abc import Iterator
from typing import Any
from unittest import mock

import numpy as np
import spdl.io
from spdl.io import _fuse
from spdl.io._composite import streaming_load_video

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_VIDEO = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=25 "
    "-frames:v 20 -g 8 -c:v libx264 -pix_fmt yuv420p sample.mp4"
)

_AUDIO = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=sample_rate=16000 -t 1 "
    "-ac 2 sample.wav"
)
_IMAGE = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=40x30 "
    "-frames:v 1 sample.png"
)

_SAMPLES: dict[str, SrcInfo] = {}


def _get(cmd: str) -> str:
    if cmd not in _SAMPLES:
        _SAMPLES[cmd] = get_sample(cmd)
    return _SAMPLES[cmd].path


def _path() -> str:
    return _get(_VIDEO)


def _array(buffer: Any) -> np.ndarray:
    return spdl.io.to_numpy(buffer)


def _address(buffer: Any) -> int:
    return _array(buffer).__array_interface__["data"][0]


def _too_small(needed: int, available: int) -> str:
    return (
        f"storage is too small: the output needs {needed} bytes, "
        f"but storage has {available} bytes"
    )


def _assert_too_small(test: unittest.TestCase, fn: Any, needed: int) -> None:
    """``fn`` raises ``ValueError`` (exactly) for a storage one byte smaller
    than the ``needed`` bytes of the output."""
    with test.assertRaises(ValueError) as cm:
        fn()
    test.assertIs(type(cm.exception), ValueError)
    test.assertEqual(str(cm.exception), _too_small(needed, needed - 1))


@contextlib.contextmanager
def _program_errors() -> Iterator[list[Exception]]:
    """The errors that cached programs raise in the block."""
    errors: list[Exception] = []
    original = _fuse._Program.run

    def run(program: Any, srcs: list[Any]) -> Any:
        try:
            return original(program, srcs)
        except Exception as e:
            errors.append(e)
            raise

    with mock.patch.object(_fuse._Program, "run", autospec=True, side_effect=run):
        yield errors


def _decode(src: Any, storage: Any) -> Any:
    frames = spdl.io.decode_packets(spdl.io.demux_video(src))
    return spdl.io.convert_frames(frames, storage=storage)


def _sample(src: Any, storage: Any) -> Any:
    frames = spdl.io.sample_decode_video(
        spdl.io.demux_video(src), sampling_config=[0, 3, 3, 9]
    )
    return spdl.io.convert_frames(frames, storage=storage)


_FUNCTIONS: dict[str, Any] = {"decode": _decode, "sample": _sample}


class CachedStorageTest(unittest.TestCase):
    def test_regions(self) -> None:
        """One cached program writes into the region of each call: each call
        writes only its own region, with the result without fusion. The
        decoding and the conversion stay merged."""
        path = _path()
        for name, fn in _FUNCTIONS.items():
            ref = _array(spdl.io.fuse(fn)(path, None))
            regions = np.zeros((4, ref.nbytes), dtype=np.uint8)
            fused = spdl.io.fuse(fn, cache=True)
            ops: list[str] = []
            original = _fuse._decode_to_buffer

            def merge(
                *args: Any, original: Any = original, ops: list[str] = ops
            ) -> Any:
                ret = original(*args)
                ops.extend(op for op, *_ in ret)
                return ret

            with (
                self.subTest(name=name),
                mock.patch.object(_fuse, "_trace", wraps=_fuse._trace) as trace,
                mock.patch.object(_fuse, "_decode_to_buffer", merge),
            ):
                for i in range(4):
                    buffer = fused(path, memoryview(regions[i]))
                    self.assertEqual(
                        _address(buffer), regions[i].__array_interface__["data"][0]
                    )
                    np.testing.assert_array_equal(_array(buffer), ref, strict=True)
                    self.assertTrue(np.all(regions[i + 1 :] == 0))
                if (
                    _fuse._gil_enabled()
                ):  # Without the GIL, fused functions run eagerly.
                    self.assertEqual(trace.call_count, 1)
                self.assertNotIn("convert", ops)

    def test_cpu_storage(self) -> None:
        """A `CPUStorage` argument is a destination input too: a new storage
        object reuses the program."""
        path = _path()
        ref = _array(spdl.io.fuse(_decode)(path, None))
        fused = spdl.io.fuse(_decode, cache=True)
        with mock.patch.object(_fuse, "_trace", wraps=_fuse._trace) as trace:
            for _ in range(4):
                storage = spdl.io.cpu_storage(ref.nbytes, pin_memory=False)
                np.testing.assert_array_equal(
                    _array(fused(path, storage)), ref, strict=True
                )
            if _fuse._gil_enabled():  # Without the GIL, fused functions run eagerly.
                self.assertEqual(trace.call_count, 1)

    def test_too_small(self) -> None:
        """A too small region on a later call raises the size error."""
        path = _path()
        nbytes = _array(_decode(path, None)).nbytes
        fused = spdl.io.fuse(_decode, cache=True)
        for _ in range(3):
            fused(path, memoryview(bytearray(nbytes)))
        _assert_too_small(
            self, lambda: fused(path, memoryview(bytearray(nbytes - 1))), nbytes
        )

    def test_invalid(self) -> None:
        """An invalid region on a later call raises at entry."""
        path = _path()
        nbytes = _array(_decode(path, None)).nbytes
        fused = spdl.io.fuse(_decode, cache=True)
        for _ in range(3):
            fused(path, memoryview(bytearray(nbytes)))
        with self.assertRaisesRegex(ValueError, "read-only"):
            fused(path, memoryview(bytes(nbytes)))

    def test_source_and_storage(self) -> None:
        """One argument as the source and the storage, or a storage that overlaps
        a source, raises `ValueError`."""
        if not _fuse._gil_enabled():
            # The function runs eagerly, and `convert_frames` does not know the
            # source, so nothing checks the overlap; the first case then writes
            # the frames over the shared source, and the later cases fail.
            self.skipTest("Without the GIL, fused functions run eagerly.")
        with open(_path(), "rb") as f:
            data = bytearray(f.read())
        nbytes = _array(_decode(_path(), None)).nbytes
        data.extend(bytes(nbytes))
        view = memoryview(data)

        def same(src: Any) -> Any:
            return _decode(src, src)

        for cache in (False, True):
            for _ in range(3):
                with (
                    self.subTest(cache=cache, case="same"),
                    self.assertRaises(ValueError),
                ):
                    spdl.io.fuse(same, cache=cache)(view)
                with (
                    self.subTest(cache=cache, case="overlap"),
                    self.assertRaisesRegex(ValueError, "overlaps"),
                ):
                    spdl.io.fuse(_decode, cache=cache)(view, view[100 : 100 + nbytes])

        # A cached program: an overlapping region on a later call.
        fused = spdl.io.fuse(_decode, cache=True)
        for _ in range(3):
            fused(view, memoryview(bytearray(nbytes)))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            fused(view, view[100 : 100 + nbytes])

    def test_storage_in_function(self) -> None:
        """A storage made in the function is a different object on each call, so
        the function is not cached, and each call writes into its own
        region."""
        path = _path()
        ref = _array(spdl.io.fuse(_decode)(path, None))
        regions = np.zeros((3, ref.nbytes), dtype=np.uint8)

        def fn(src: str, i: int) -> Any:
            return _decode(src, memoryview(regions[i]))

        fused = spdl.io.fuse(fn, cache=True)
        for i in range(3):
            buffer = fused(path, i)
            self.assertEqual(
                _address(buffer), regions[i].__array_interface__["data"][0]
            )
            np.testing.assert_array_equal(
                regions[i].reshape(ref.shape), ref, strict=True
            )

    def test_lifetime(self) -> None:
        """The cached program does not keep the region: after the buffer is
        deleted, the memory can be resized."""
        path = _path()
        nbytes = _array(_decode(path, None)).nbytes
        fused = spdl.io.fuse(_decode, cache=True)
        for _ in range(3):
            data = bytearray(nbytes)
            buffer = fused(path, memoryview(data))
            with self.assertRaises(BufferError):
                data.extend(b"0")
            del buffer
            gc.collect()
            data.extend(b"0")


def _loader_cases() -> dict[str, tuple[Any, Any, dict[str, Any]]]:
    """The loading functions of `spdl.io`, with a source and other arguments."""
    return {
        "load_video": (spdl.io.load_video, _get(_VIDEO), {}),
        "load_audio": (spdl.io.load_audio, _get(_AUDIO), {}),
        "load_image": (spdl.io.load_image, _get(_IMAGE), {}),
        "load_image_batch": (
            spdl.io.load_image_batch,
            [_get(_IMAGE)] * 3,
            {"width": 32, "height": 24},
        ),
    }


class CachedLoaderStorageTest(unittest.TestCase):
    """The loading functions of `spdl.io` are fused and cached themselves:
    with `storage=`, they reuse the cached program with any region."""

    def setUp(self) -> None:
        _fuse._clear_caches()
        self.addCleanup(_fuse._clear_caches)

    def test_regions(self) -> None:
        """Four calls with four regions: one trace, the cached program for the
        later calls, and each call writes only its own region, with the result
        without fusion. The video decoding writes straight into the region."""
        for name, (loader, src, kwargs) in _loader_cases().items():
            with self.subTest(loader=name):
                _fuse._clear_caches()
                ref = _array(inspect.unwrap(loader)(src, **kwargs))
                regions = np.zeros((4, ref.nbytes), dtype=np.uint8)
                ops: list[str] = []
                original = _fuse._decode_to_buffer

                def merge(
                    *args: Any, original: Any = original, ops: list[str] = ops
                ) -> Any:
                    ret = original(*args)
                    ops.extend(op for op, *_ in ret)
                    return ret

                with (
                    mock.patch.object(_fuse, "_trace", wraps=_fuse._trace) as trace,
                    mock.patch.object(
                        _fuse._Program,
                        "run",
                        autospec=True,
                        side_effect=_fuse._Program.run,
                    ) as run,
                    mock.patch.object(_fuse, "_decode_to_buffer", merge),
                ):
                    for i in range(4):
                        buffer = loader(src, storage=memoryview(regions[i]), **kwargs)
                        self.assertEqual(
                            _address(buffer), regions[i].__array_interface__["data"][0]
                        )
                        np.testing.assert_array_equal(_array(buffer), ref, strict=True)
                        self.assertTrue(np.all(regions[i + 1 :] == 0))
                # Recorded, traced, then cached.
                if (
                    _fuse._gil_enabled()
                ):  # Without the GIL, fused functions run eagerly.
                    self.assertEqual(trace.call_count, 1)
                    self.assertEqual(run.call_count, 3)
                if name == "load_video":
                    self.assertNotIn("convert", ops)

    def test_cpu_storage_and_none(self) -> None:
        """A new `CPUStorage` on each call reuses the program, and a call
        without a storage uses its own program."""
        loader, src, kwargs = _loader_cases()["load_image"]
        ref = _array(inspect.unwrap(loader)(src, **kwargs))
        with mock.patch.object(_fuse, "_trace", wraps=_fuse._trace) as trace:
            for _ in range(4):
                storage = spdl.io.cpu_storage(ref.nbytes, pin_memory=False)
                np.testing.assert_array_equal(
                    _array(loader(src, storage=storage, **kwargs)), ref, strict=True
                )
            for _ in range(3):
                np.testing.assert_array_equal(
                    _array(loader(src, **kwargs)), ref, strict=True
                )
        if _fuse._gil_enabled():  # Without the GIL, fused functions run eagerly.
            self.assertEqual(trace.call_count, 2)

    def test_too_small_on_a_later_call(self) -> None:
        """A too small region on a later call raises the size error."""
        for name, (loader, src, kwargs) in _loader_cases().items():
            with self.subTest(loader=name):
                _fuse._clear_caches()
                nbytes = _array(inspect.unwrap(loader)(src, **kwargs)).nbytes
                for _ in range(3):
                    loader(src, storage=memoryview(bytearray(nbytes)), **kwargs)
                with _program_errors() as errors:
                    _assert_too_small(
                        self,
                        lambda loader=loader, src=src, kwargs=kwargs, n=nbytes: (
                            loader(src, storage=memoryview(bytearray(n - 1)), **kwargs)
                        ),
                        nbytes,
                    )
                # The cached program raised the same error, unless the size is
                # checked before decoding (`load_image_batch`).
                self.assertLessEqual(len(errors), 1)
                for e in errors:
                    self.assertIs(type(e), ValueError)
                    self.assertEqual(str(e), _too_small(nbytes, nbytes - 1))


class TooSmallStorageTest(unittest.TestCase):
    """A too small storage raises the same `ValueError` on every path."""

    def setUp(self) -> None:
        _fuse._clear_caches()
        self.addCleanup(_fuse._clear_caches)

    def test_paths(self) -> None:
        """Eager, fused, cached-fused (where the cached program raises it, and
        the function runs again without fusion and raises it again) and
        streaming."""
        path = _path()
        nbytes = _array(_decode(path, None)).nbytes

        def small() -> memoryview:
            return memoryview(bytearray(nbytes - 1))

        _assert_too_small(self, lambda: _decode(path, small()), nbytes)
        _assert_too_small(self, lambda: spdl.io.fuse(_decode)(path, small()), nbytes)

        cached = spdl.io.fuse(_decode, cache=True)
        for _ in range(3):
            cached(path, memoryview(bytearray(nbytes)))
        with _program_errors() as errors:
            _assert_too_small(self, lambda: cached(path, small()), nbytes)
        if _fuse._gil_enabled():  # Without the GIL, fused functions run eagerly.
            self.assertEqual(len(errors), 1)
            self.assertIs(type(errors[0]), ValueError)
            self.assertEqual(str(errors[0]), _too_small(nbytes, nbytes - 1))

        chunk = 7 * nbytes // 20
        ite = streaming_load_video(path, 7, storage=memoryview(bytearray(chunk - 1)))
        _assert_too_small(self, lambda: next(ite), chunk)
