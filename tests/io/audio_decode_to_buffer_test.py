# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoding audio straight into a buffer gives the same buffer as decoding
the frames and converting them."""

import unittest
from typing import Any
from unittest import mock

import numpy as np
import spdl.io
from parameterized import parameterized
from spdl.io import _core, _fuse
from spdl.io._fuse import fuse
from spdl.io.lib import _libspdl

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_SINE = "-f lavfi -i sine=frequency=300:sample_rate=44100:duration=3"

# name -> encoding command
_CLIPS: dict[str, str] = {
    "aac_stereo": f"{_SINE} -ac 2 -c:a aac sample.m4a",
    "vorbis_stereo": f"{_SINE} -ac 2 -c:a vorbis -strict -2 sample.ogg",
    "flac_mono": f"{_SINE} -ac 1 sample.flac",
    "pcm_5.1": f"{_SINE} -af aformat=channel_layouts=5.1 -c:a pcm_s16le sample.wav",
    "mp3_stereo": f"{_SINE} -ac 2 sample.mp3",
}

_FILTERS: dict[str, str | None] = {
    "fltp": spdl.io.get_audio_filter_desc(sample_fmt="fltp"),
    "flt": spdl.io.get_audio_filter_desc(sample_fmt="flt"),
    "s16": spdl.io.get_audio_filter_desc(sample_fmt="s16"),
    "s16p": spdl.io.get_audio_filter_desc(sample_fmt="s16p"),
    "u8": spdl.io.get_audio_filter_desc(sample_fmt="u8"),
    "dblp": spdl.io.get_audio_filter_desc(sample_fmt="dblp"),
    "native": None,
    # Fewer samples than the packets: the buffer shrinks.
    "resample_8k": spdl.io.get_audio_filter_desc(sample_rate=8000),
    # More samples than the packets: the buffer grows.
    "resample_96k": spdl.io.get_audio_filter_desc(sample_rate=96000),
    "pad": spdl.io.get_audio_filter_desc(num_frames=44100 * 5),
    "mono": spdl.io.get_audio_filter_desc(num_channels=1),
}

# The samples, kept alive (their files are removed with them).
_SAMPLES: dict[str, SrcInfo] = {}


def _sample(name: str) -> str:
    if name not in _SAMPLES:
        _SAMPLES[name] = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_CLIPS[name]}")
    return _SAMPLES[name].path


def _reference(
    path: str, filter_desc: str | None, timestamp: tuple[float, float] | None = None
) -> Any:
    frames = spdl.io.decode_packets(
        spdl.io.demux_audio(path, timestamp=timestamp), filter_desc=filter_desc
    )
    return spdl.io.convert_frames(frames)


class TestAudioDecodeToBuffer(unittest.TestCase):
    def assert_same(self, buffer: Any, ref: Any) -> None:
        hyp, expected = spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref)
        self.assertEqual(hyp.dtype, expected.dtype)
        np.testing.assert_array_equal(hyp, expected, strict=True)
        self.assertEqual(buffer.metadata.pts, ref.metadata.pts)
        self.assertEqual(buffer.metadata.time_base, ref.metadata.time_base)
        self.assertEqual(buffer.metadata.tags, ref.metadata.tags)

    @parameterized.expand([(c, f) for c in _CLIPS for f in _FILTERS])
    def test_same_as_convert_frames(self, clip: str, filter_name: str) -> None:
        """The buffer and its timestamps equal converting the decoded frames,
        for planar and interleaved sample formats, with resampling, padding
        and channel conversion."""
        path = _sample(clip)
        filter_desc = _FILTERS[filter_name]
        buffer = _core._decode_packets_to_buffer(
            spdl.io.demux_audio(path), None, filter_desc
        )
        self.assert_same(buffer, _reference(path, filter_desc))

    @parameterized.expand([(c,) for c in _CLIPS])
    def test_window(self, clip: str) -> None:
        """A time window trims the samples the same way."""
        path = _sample(clip)
        for ts in [(0.0, 1.0), (0.37, 1.91), (2.5, 10.0)]:
            with self.subTest(timestamp=ts):
                filter_desc = spdl.io.get_audio_filter_desc(timestamp=ts)
                buffer = spdl.io.load_audio(path, timestamp=ts, filter_desc=filter_desc)
                self.assert_same(buffer, _reference(path, filter_desc, ts))

    def test_num_frames(self) -> None:
        """`num_frames` limits the frames the same way."""
        path = _sample("aac_stereo")
        packets = spdl.io.demux_audio(path)
        filter_desc = spdl.io.get_audio_filter_desc(sample_fmt="fltp")
        assert filter_desc is not None and packets.codec is not None
        frames = spdl.io.decode_packets(
            packets.clone(), filter_desc=filter_desc, num_frames=7
        )
        buffer = _libspdl._decode_packets_to_buffer(
            packets,
            filter_desc=_core._resolve_filter_graph(filter_desc, packets.codec),
            num_frames=7,
        )
        self.assert_same(buffer, spdl.io.convert_frames(frames))

    def test_load_audio(self) -> None:
        """`load_audio` decodes into the buffer, with the same result."""
        path = _sample("aac_stereo")
        filter_desc = spdl.io.get_audio_filter_desc()
        self.assert_same(spdl.io.load_audio(path), _reference(path, filter_desc))
        with open(path, "rb") as f:
            data = f.read()
        self.assert_same(spdl.io.load_audio(data), _reference(path, filter_desc))

    def test_no_frame(self) -> None:
        """A filter that outputs no sample raises the same error."""
        path = _sample("aac_stereo")
        filter_desc = "atrim=start=100"
        with self.assertRaisesRegex(RuntimeError, "No frame to convert to buffer"):
            _reference(path, filter_desc)
        with self.assertRaisesRegex(RuntimeError, "No frame to convert to buffer"):
            _core._decode_packets_to_buffer(
                spdl.io.demux_audio(path), None, filter_desc
            )

    def test_fused(self) -> None:
        """A fused function merges the decoding and the conversion of audio
        into one operation that decodes into the buffer, with the same
        result."""
        path = _sample("vorbis_stereo")
        with open(path, "rb") as f:
            data = f.read()
        filter_desc = spdl.io.get_audio_filter_desc(timestamp=(0.5, 2.0))

        def run(src: bytes) -> object:
            packets = spdl.io.demux_audio(src, timestamp=(0.5, 2.0))
            frames = spdl.io.decode_packets(packets, filter_desc=filter_desc)
            return spdl.io.convert_frames(frames)

        merged: list[Any] = []
        original = _fuse._decode_to_buffer

        def merge(*args: Any) -> Any:
            ret = original(*args)
            merged.extend(ret)
            return ret

        with mock.patch.object(_fuse, "_decode_to_buffer", side_effect=merge):
            buffer = fuse(run)(data)
        if _fuse._gil_enabled():  # Without the GIL, fused functions run eagerly.
            ops = [(op, kwargs) for op, kwargs, _, _ in merged]
            self.assertEqual([op for op, _ in ops], ["open", "demux", "decode"])
            self.assertTrue(ops[-1][1]["to_buffer"])
        self.assert_same(buffer, _reference(path, filter_desc, (0.5, 2.0)))


class TestAudioDecodeToStorage(unittest.TestCase):
    """With a storage, the decoded samples are copied into the storage, packed,
    with the same result as without a storage."""

    def _decode(self, path: str, filter_desc: str | None, storage: Any) -> Any:
        packets = spdl.io.demux_audio(path)
        assert packets.codec is not None
        if filter_desc is not None:
            filter_desc = _core._resolve_filter_graph(filter_desc, packets.codec)
        return _libspdl._decode_packets_to_buffer(
            packets, filter_desc=filter_desc, storage=storage
        )

    @parameterized.expand([(f,) for f in ("fltp", "s16", "resample_96k", "mono")])
    def test_eager(self, filter_name: str) -> None:
        """Planar and interleaved samples, and filters that change the number of
        samples, into a storage of the exact size and a larger one."""
        path = _sample("aac_stereo")
        desc = _FILTERS[filter_name]
        ref = self._decode(path, desc, None)
        nbytes = spdl.io.to_numpy(ref).nbytes
        for extra in (0, 1000):
            with self.subTest(extra=extra):
                storage = spdl.io.cpu_storage(nbytes + extra, pin_memory=False)
                address = spdl.io.to_numpy(
                    spdl.io.convert_array(np.zeros(1, np.int64), storage=storage)
                ).__array_interface__["data"][0]
                buffer = self._decode(path, desc, storage)
                self.assertEqual(
                    spdl.io.to_numpy(buffer).__array_interface__["data"][0], address
                )
                np.testing.assert_array_equal(
                    spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
                )
                self.assertEqual(buffer.metadata.pts, ref.metadata.pts)

    def test_fused(self) -> None:
        """A fused audio decoding and conversion with a storage decodes into the
        buffer (no conversion operation), in the storage."""
        path = _sample("flac_mono")

        def run(src: str, storage: Any) -> Any:
            frames = spdl.io.decode_packets(spdl.io.demux_audio(src))
            return spdl.io.convert_frames(frames, storage=storage)

        ref = run(path, None)
        storage = spdl.io.cpu_storage(spdl.io.to_numpy(ref).nbytes, pin_memory=False)
        ops: list[str] = []
        original = _fuse._decode_to_buffer

        def merge(*args: Any) -> Any:
            ret = original(*args)
            ops.extend(op for op, *_ in ret)
            return ret

        with mock.patch.object(_fuse, "_decode_to_buffer", merge):
            buffer = fuse(run)(path, storage)
        self.assertNotIn("convert", ops)
        np.testing.assert_array_equal(
            spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
        )

    def test_too_small(self) -> None:
        """A too small storage raises `ValueError` with the bytes of the output
        and of the storage."""
        path = _sample("aac_stereo")
        nbytes = spdl.io.to_numpy(self._decode(path, _FILTERS["fltp"], None)).nbytes
        storage = spdl.io.cpu_storage(nbytes - 1, pin_memory=False)
        with self.assertRaises(ValueError) as cm:
            self._decode(path, _FILTERS["fltp"], storage)
        self.assertIs(type(cm.exception), ValueError)
        self.assertEqual(
            str(cm.exception),
            f"storage is too small: the output needs {nbytes} bytes, "
            f"but storage has {nbytes - 1} bytes",
        )
