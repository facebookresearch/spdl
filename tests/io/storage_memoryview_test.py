# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`storage=` takes a writable `memoryview`: SPDL writes the buffer into the
memory of the caller, from its first byte, and does not write past the
buffer."""

import gc
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from typing import Any
from unittest import mock

import numpy as np
import spdl.io
from spdl.io import _core, _fuse
from spdl.io._composite import streaming_load_video
from spdl.io.lib import _libspdl

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_VIDEO = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=25 "
    "-frames:v 30 -g 12 -c:v libx264 -pix_fmt yuv420p sample.mp4"
)
_AUDIO = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=sample_rate=16000 -t 1 "
    "-c:a pcm_s16le sample.wav"
)
_IMAGE = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=33x17 "
    "-frames:v 1 sample.png"
)

# The bytes before and after the region, which must not change.
_GUARD = 256
_GUARD_VALUE = 0xA5

_SAMPLES: dict[str, SrcInfo] = {}


def _sample(cmd: str) -> str:
    if cmd not in _SAMPLES:
        _SAMPLES[cmd] = get_sample(cmd)
    return _SAMPLES[cmd].path


def _address(buffer: Any) -> int:
    return spdl.io.to_numpy(buffer).__array_interface__["data"][0]


def _array(buffer: Any) -> np.ndarray:
    return spdl.io.to_numpy(buffer)


class _Region:
    """A region of ``size`` bytes in the middle of a larger array, with guard
    bytes around it."""

    def __init__(self, size: int, value: int = 0) -> None:
        self.base = np.full(size + 2 * _GUARD, _GUARD_VALUE, dtype=np.uint8)
        self.base[_GUARD : _GUARD + size] = value
        self.size = size

    def view(self) -> memoryview:
        return memoryview(self.base[_GUARD : _GUARD + self.size])

    @property
    def address(self) -> int:
        return self.base.__array_interface__["data"][0] + _GUARD

    def assert_guards(self, test: unittest.TestCase, used: int | None = None) -> None:
        """The guard bytes, and the bytes of the region after ``used``, did
        not change."""
        before = self.base[:_GUARD]
        after = self.base[_GUARD + self.size :]
        test.assertTrue(np.all(before == _GUARD_VALUE))
        test.assertTrue(np.all(after == _GUARD_VALUE))
        if used is not None:
            test.assertTrue(np.all(self.base[_GUARD + used : _GUARD + self.size] == 0))


def _assert_too_small(
    test: unittest.TestCase, fn: Any, needed: int, available: int
) -> None:
    """``fn`` raises ``ValueError`` (exactly) with the bytes of the output and
    of the storage."""
    with test.assertRaises(ValueError) as cm:
        fn()
    test.assertIs(type(cm.exception), ValueError)
    test.assertEqual(
        str(cm.exception),
        f"storage is too small: the output needs {needed} bytes, "
        f"but storage has {available} bytes",
    )


def _decode_video(path: str, filter_desc: str | None = "default") -> Any:
    kwargs: dict[str, Any] = (
        {} if filter_desc == "default" else {"filter_desc": filter_desc}
    )
    return spdl.io.decode_packets(spdl.io.demux_video(path), **kwargs)


class ConvertFramesMemoryviewTest(unittest.TestCase):
    def assert_written(self, buffer: Any, ref: Any, region: _Region) -> None:
        """The buffer is at the start of the region, is the same as ``ref``, and
        nothing else changed."""
        self.assertEqual(_address(buffer), region.address)
        np.testing.assert_array_equal(_array(buffer), _array(ref), strict=True)
        region.assert_guards(self, _array(ref).nbytes)

    def test_media(self) -> None:
        """Video, image, a batch of images and audio, into a region of the exact
        size and a larger one."""
        video = _sample(_VIDEO)
        image = _sample(_IMAGE)
        audio = _sample(_AUDIO)
        cases: dict[str, Any] = {
            "video": lambda: _decode_video(video),
            "video_yuv": lambda: _decode_video(video, "format=pix_fmts=yuv420p"),
            "image": lambda: spdl.io.decode_packets(spdl.io.demux_image(image)),
            "image_batch": lambda: [
                spdl.io.decode_packets(spdl.io.demux_image(image)) for _ in range(3)
            ],
            "audio": lambda: spdl.io.decode_packets(spdl.io.demux_audio(audio)),
            "audio_s16": lambda: spdl.io.decode_packets(
                spdl.io.demux_audio(audio), filter_desc=None
            ),
        }
        for name, decode in cases.items():
            ref = spdl.io.convert_frames(decode())
            for extra in (0, 1000):
                with self.subTest(name=name, extra=extra):
                    region = _Region(_array(ref).nbytes + extra)
                    buffer = spdl.io.convert_frames(decode(), storage=region.view())
                    self.assert_written(buffer, ref, region)

    def test_region_kinds(self) -> None:
        """A NumPy slot, a `bytearray` and shared memory."""
        path = _sample(_VIDEO)
        ref = _array(spdl.io.convert_frames(_decode_video(path)))
        # A slot of a batch of the SPDL layout.
        batch = np.zeros((3, *ref.shape), dtype=np.uint8)
        buffer = spdl.io.convert_frames(
            _decode_video(path), storage=memoryview(batch[1])
        )
        np.testing.assert_array_equal(batch[1], ref, strict=True)
        self.assertEqual(_address(buffer), batch[1].__array_interface__["data"][0])
        self.assertTrue(np.all(batch[0] == 0) and np.all(batch[2] == 0))

        data = bytearray(ref.nbytes)
        buffer = spdl.io.convert_frames(_decode_video(path), storage=memoryview(data))
        np.testing.assert_array_equal(
            np.frombuffer(data, dtype=np.uint8).reshape(ref.shape), ref, strict=True
        )

        # The size of a shared memory can be rounded up (Windows rounds it up
        # to the page size), so use only the requested bytes.
        shm = shared_memory.SharedMemory(create=True, size=ref.nbytes)
        try:
            assert shm.buf is not None
            region = shm.buf[: ref.nbytes]
            buffer = spdl.io.convert_frames(_decode_video(path), storage=region)
            np.testing.assert_array_equal(
                np.frombuffer(bytes(region), dtype=np.uint8).reshape(ref.shape),
                ref,
                strict=True,
            )
            # The buffer keeps the shared memory mapped.
            with self.assertRaises(BufferError):
                shm.close()
            np.testing.assert_array_equal(_array(buffer), ref, strict=True)
            # Release every view before closing.
            del buffer
            gc.collect()
            region.release()
        finally:
            shm.close()
            shm.unlink()

    def test_convert_array(self) -> None:
        vals = np.arange(10, dtype=np.int64)
        region = _Region(vals.nbytes + 8)
        buffer = spdl.io.convert_array(vals, storage=region.view())
        self.assertEqual(_address(buffer), region.address)
        np.testing.assert_array_equal(_array(buffer), vals, strict=True)
        region.assert_guards(self, vals.nbytes)

    def test_errors(self) -> None:
        """Each invalid storage raises at entry, and the region does not
        change."""
        path = _sample(_VIDEO)
        nbytes = _array(spdl.io.convert_frames(_decode_video(path))).nbytes
        frames = _decode_video(path)
        array = np.zeros(2 * nbytes, dtype=np.uint8)
        released = memoryview(bytearray(nbytes))
        released.release()
        cases: list[tuple[Any, type[Exception], str]] = [
            (array, TypeError, "memoryview\\(array\\)"),
            (bytearray(nbytes), TypeError, "Found: bytearray"),
            (memoryview(bytes(nbytes)), ValueError, "read-only"),
            (memoryview(array[::2]), ValueError, "C-contiguous.*strides=\\(2,\\)"),
            (released, ValueError, "released"),
        ]
        for storage, error, message in cases:
            with self.subTest(storage=storage), self.assertRaisesRegex(error, message):
                spdl.io.convert_frames(frames, storage=storage)
        self.assertTrue(np.all(array == 0))

    def test_too_small(self) -> None:
        """A region that is too small raises `ValueError` with the bytes of the
        output and of the region, and does not change."""
        path = _sample(_VIDEO)
        nbytes = _array(spdl.io.convert_frames(_decode_video(path))).nbytes
        frames = _decode_video(path)
        region = _Region(nbytes - 1)
        _assert_too_small(
            self,
            lambda: spdl.io.convert_frames(frames, storage=region.view()),
            nbytes,
            nbytes - 1,
        )
        region.assert_guards(self, 0)

    def test_lifetime(self) -> None:
        """The buffer keeps the memory of the caller valid after the caller
        drops its objects. While the buffer exists, the memory cannot be
        resized or released; after it, it can."""
        path = _sample(_VIDEO)
        ref = _array(spdl.io.convert_frames(_decode_video(path)))
        buffer = spdl.io.convert_frames(
            _decode_video(path), storage=memoryview(bytearray(ref.nbytes))
        )
        gc.collect()
        np.testing.assert_array_equal(_array(buffer), ref, strict=True)

        data = bytearray(ref.nbytes)
        view = memoryview(data)
        buffer = spdl.io.convert_frames(_decode_video(path), storage=view)
        with self.assertRaises(BufferError):
            data.extend(b"0")
        with self.assertRaises(BufferError):
            view.release()
        del buffer
        gc.collect()
        view.release()
        data.extend(b"0")


class MemoryviewSourceTest(unittest.TestCase):
    def test_load(self) -> None:
        """The loading functions take a `memoryview` source (as typed), with the
        same result as `bytes`."""
        sources = {
            name: _sample(cmd)
            for name, cmd in (("video", _VIDEO), ("audio", _AUDIO), ("image", _IMAGE))
        }
        data = {}
        for name, path in sources.items():
            with open(path, "rb") as f:
                data[name] = f.read()
        cases = [
            (
                spdl.io.load_video(data["video"]),
                spdl.io.load_video(memoryview(data["video"])),
            ),
            (
                spdl.io.load_audio(data["audio"]),
                spdl.io.load_audio(memoryview(data["audio"])),
            ),
            (
                spdl.io.load_image(data["image"]),
                spdl.io.load_image(memoryview(data["image"])),
            ),
            (
                spdl.io.load_image_batch([data["image"]] * 2, width=16, height=12),
                spdl.io.load_image_batch(
                    [memoryview(data["image"])] * 2, width=16, height=12
                ),
            ),
        ]
        for ref, hyp in cases:
            np.testing.assert_array_equal(_array(hyp), _array(ref), strict=True)


class DecodeToMemoryviewTest(unittest.TestCase):
    def test_direct(self) -> None:
        """The direct write of fused decoding, the private decoding functions
        and streaming write into the region, with the same result as without a
        storage."""
        path = _sample(_VIDEO)

        def run(src: str, storage: Any = None) -> Any:
            return spdl.io.convert_frames(_decode_video(src), storage=storage)

        ref = _array(spdl.io.fuse(run)(path))
        ops: list[str] = []
        original = _fuse._decode_to_buffer

        def merge(*args: Any) -> Any:
            ret = original(*args)
            ops.extend(op for op, *_ in ret)
            return ret

        region = _Region(ref.nbytes)
        with mock.patch.object(_fuse, "_decode_to_buffer", merge):
            buffer = spdl.io.fuse(lambda src: run(src, region.view()))(path)
        self.assertNotIn("convert", ops)
        self.assertEqual(_address(buffer), region.address)
        np.testing.assert_array_equal(_array(buffer), ref, strict=True)
        region.assert_guards(self)

        packets = spdl.io.demux_video(path)
        assert packets.codec is not None
        desc = _core._resolve_filter_graph("format=pix_fmts=rgb24", packets.codec)
        region = _Region(ref.nbytes)
        buffer = _libspdl._decode_packets_to_buffer(
            packets.clone(),
            filter_desc=desc,
            storage=_core._resolve_storage(region.view()),
        )
        self.assertEqual(_address(buffer), region.address)
        np.testing.assert_array_equal(_array(buffer), ref, strict=True)
        region.assert_guards(self)

        frame_bytes = ref.nbytes // len(ref)
        region = _Region(7 * frame_bytes)
        chunks = []
        for chunk in streaming_load_video(path, 7, storage=region.view()):
            self.assertEqual(_address(chunk), region.address)
            chunks.append(_array(chunk).copy())
        np.testing.assert_array_equal(np.concatenate(chunks), ref, strict=True)
        region.assert_guards(self)

    def test_frame_past_the_region(self) -> None:
        """When the number of frames is known only from the decoding, the frames
        that do not fit are not written: the decoding raises `ValueError` with
        the bytes of the whole output, and no byte after the region changes."""
        path = _sample(_VIDEO)
        packets = spdl.io.demux_video(path)
        assert packets.codec is not None
        desc = _core._resolve_filter_graph("format=pix_fmts=rgb24", packets.codec)
        frame_bytes = 64 * 48 * 3
        region = _Region(10 * frame_bytes + 5)
        _assert_too_small(
            self,
            lambda: _libspdl._decode_packets_to_buffer(
                packets, filter_desc=desc, storage=_core._resolve_storage(region.view())
            ),
            30 * frame_bytes,
            10 * frame_bytes + 5,
        )
        region.assert_guards(self)


# The widths of the guard-byte test: all up to 33, and around the vector widths.
_WIDTHS: list[int] = [*range(1, 34), 47, 48, 63, 64, 65, 96, 127, 128, 225]


def _guard_samples() -> dict[int, SrcInfo]:
    """One clip of 3 frames per width: 4:2:0 for even widths, 4:4:4 for odd
    widths (which 4:2:0 H.264 does not take). One command per clip, so that
    the shell does not need a command separator (Windows)."""
    return {
        w: get_sample(
            f"{FFMPEG_CLI} -hide_banner -loglevel error -y -f lavfi "
            f"-i testsrc2=size=256x20:rate=25 -vf scale={w}:10 -frames:v 3 "
            f"-c:v libx264 -pix_fmt {'yuv420p' if w % 2 == 0 else 'yuv444p'} "
            "sample.mp4"
        )
        for w in _WIDTHS
    }


class GuardBytesTest(unittest.TestCase):
    def test_no_write_past_the_region(self) -> None:
        """For every width, the conversion of the frames and the direct write
        into a region of the exact size do not change the bytes around it."""
        samples = _guard_samples()
        self.assertEqual(sorted(samples), _WIDTHS)
        for width, sample in samples.items():
            packets = spdl.io.demux_video(sample.path)
            assert packets.codec is not None
            desc = _core._resolve_filter_graph("format=pix_fmts=rgb24", packets.codec)
            writers: dict[str, Any] = {
                "convert_frames": lambda storage, path=sample.path: (
                    spdl.io.convert_frames(_decode_video(path), storage=storage)
                ),
                "direct": lambda storage, p=packets, d=desc: (
                    _libspdl._decode_packets_to_buffer(
                        p.clone(),
                        filter_desc=d,
                        storage=_core._resolve_storage(storage),
                    )
                ),
            }
            for name, write in writers.items():
                with self.subTest(width=width, path=name):
                    ref = _array(write(None))
                    region = _Region(ref.nbytes)
                    buffer = write(region.view())
                    self.assertEqual(_address(buffer), region.address)
                    np.testing.assert_array_equal(_array(buffer), ref, strict=True)
                    region.assert_guards(self)


def _fused_decode(src: str, storage: Any, threads: int = 1) -> Any:
    cfg = spdl.io.decode_config(decoder_options={"threads": str(threads)})
    frames = spdl.io.decode_packets(spdl.io.demux_video(src), decode_config=cfg)
    return spdl.io.convert_frames(frames, storage=storage)


class ConcurrencyTest(unittest.TestCase):
    def test_conversion_threads(self) -> None:
        """With 16 decoder threads (the conversions run on threads of their
        own), every frame written into the region is correct, 100 times."""
        path = _sample(_VIDEO)
        fused = spdl.io.fuse(_fused_decode)
        ref = _array(fused(path, None, 1))
        for _ in range(100):
            region = _Region(ref.nbytes)
            buffer = fused(path, region.view(), 16)
            np.testing.assert_array_equal(_array(buffer), ref, strict=True)
            region.assert_guards(self)

    def test_slots_of_one_batch(self) -> None:
        """16 Python threads write the slots of one NumPy batch at the same time:
        every slot equals the result without a storage."""
        path = _sample(_VIDEO)
        fused = spdl.io.fuse(_fused_decode)
        ref = _array(fused(path, None))
        batch = np.zeros((64, *ref.shape), dtype=np.uint8)

        def load(i: int) -> None:
            fused(path, memoryview(batch[i]))

        with ThreadPoolExecutor(16) as executor:
            list(executor.map(load, range(len(batch))))
        for i in range(len(batch)):
            np.testing.assert_array_equal(batch[i], ref, strict=True)

    def test_background_decoder_frees(self) -> None:
        """The region holds the same content whether the decoders are freed in
        the background or not."""
        path = _sample(_VIDEO)
        code = (
            "import sys, numpy as np, spdl.io;"
            "f = spdl.io.decode_packets(spdl.io.demux_video(sys.argv[1]));"
            "n = spdl.io.to_numpy(spdl.io.convert_frames(f)).nbytes;"
            "r = bytearray(n);"
            "g = spdl.io.fuse(lambda s, m: spdl.io.convert_frames("
            "spdl.io.decode_packets(spdl.io.demux_video(s)), storage=m));"
            "g(sys.argv[1], memoryview(r));"
            "sys.stdout.buffer.write(bytes(r))"
        )
        outputs = []
        for value in ("1", "0"):
            env = {
                **os.environ,
                "SPDL_FREE_DECODERS_IN_BACKGROUND": value,
                "PYTHONPATH": os.pathsep.join(sys.path),
            }
            result = subprocess.run(
                [sys.executable, "-c", code, path],
                env=env,
                check=True,
                capture_output=True,
            )
            outputs.append(result.stdout)
        self.assertGreater(len(outputs[0]), 0)
        self.assertEqual(outputs[0], outputs[1])
