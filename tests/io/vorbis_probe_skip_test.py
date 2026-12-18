# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Skipping the stream-info probe for Ogg Vorbis does not change the output.

The library reads ``SPDL_SKIP_VORBIS_PROBE`` once per process, so the
reference run with the probe (``SPDL_SKIP_VORBIS_PROBE=0``) is in a
subprocess.
"""

import multiprocessing
import os
import subprocess
import unittest
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_SKIP_VORBIS_PROBE"
# The Ogg demuxer knows the start time of streams of this length, which the
# probe skip needs.
_SINE = "-f lavfi -i sine=frequency=300:sample_rate=44100:duration=10"


def _props(codec: object) -> dict[str, str]:
    ret = {}
    for name in dir(codec):
        if not name.startswith("_") and not callable(value := getattr(codec, name)):
            ret[name] = repr(value)
    return ret


def _to_numpy(frames: spdl.io.AudioFrames) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _decode_src(src: str | bytes) -> dict[str, Any]:
    packets = spdl.io.demux_audio(src)
    window = spdl.io.demux_audio(src, timestamp=(0.5, 2.0))
    native: Any = spdl.io.convert_frames(
        spdl.io.decode_packets(packets.clone(), filter_desc=None)
    )
    window_native: Any = spdl.io.convert_frames(
        spdl.io.decode_packets(window.clone(), filter_desc=None)
    )
    ret: dict[str, Any] = {
        "codec": _props(packets.codec),
        "num_packets": len(packets),
        "pts": native.metadata.pts,
        "time_base": native.metadata.time_base,
        "window_codec": _props(window.codec),
        "window_num_packets": len(window),
        "window_pts": window_native.metadata.pts,
        "native": spdl.io.to_numpy(native),
        "fltp": spdl.io.to_numpy(spdl.io.load_audio(src)),
        "window": spdl.io.to_numpy(
            spdl.io.load_audio(
                src,
                timestamp=(0.5, 2.0),
                filter_desc=spdl.io.get_audio_filter_desc(
                    sample_fmt="s16", timestamp=(0.5, 2.0)
                ),
            )
        ),
    }
    with spdl.io.Demuxer(src) as demuxer:
        ret["has_audio"] = demuxer.has_audio()
        ret["audio_codec"] = _props(demuxer.audio_codec)
        index = demuxer.audio_stream_index
        decoder = spdl.io.Decoder(demuxer.audio_codec, filter_desc=None)
        chunks = []
        for packets in demuxer.streaming_demux([index], duration=1):
            audio = packets[index]
            assert isinstance(audio, spdl.io.AudioPackets)
            for frames in decoder.streaming_decode_packets(audio):
                chunks.append(_to_numpy(frames))
        for frames in decoder.flush():
            chunks.append(_to_numpy(frames))
        ret["streaming"] = np.concatenate([c.ravel() for c in chunks])
    return ret


def _decode(path: str) -> dict[str, Any]:
    with open(path, "rb") as f:
        data = f.read()
    return {"path": _decode_src(path), "bytes": _decode_src(data)}


def _decode_with_probe(
    path: str, queue: "multiprocessing.Queue[dict[str, Any]]"
) -> None:
    os.environ[_ENV] = "0"
    queue.put(_decode(path))


def _has_encoder(name: str) -> bool:
    out = subprocess.run(
        [FFMPEG_CLI, "-hide_banner", "-encoders"], capture_output=True, text=True
    ).stdout
    return f" {name} " in out


class VorbisProbeSkipTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("stereo", f"{_SINE} -ac 2 -c:a vorbis -strict -2 sample.ogg", None),
            ("mono", f"{_SINE} -ac 1 -c:a libvorbis sample.ogg", "libvorbis"),
            (
                "5.1",
                f"{_SINE} -af aformat=channel_layouts=5.1 -c:a libvorbis sample.ogg",
                "libvorbis",
            ),
            (
                "7.1",
                f"{_SINE} -af aformat=channel_layouts=7.1 -c:a libvorbis sample.ogg",
                "libvorbis",
            ),
            # The probe runs for these.
            ("flac_in_ogg", f"{_SINE} -ac 2 -c:a flac sample.ogg", None),
            ("vorbis_in_mkv", f"{_SINE} -ac 2 -c:a vorbis -strict -2 sample.mka", None),
        ]
    )
    def test_same_output(self, _: str, args: str, encoder: str | None) -> None:
        """Codec properties, timestamps and samples are the same as with the
        probe, from a path and from bytes."""
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
        if encoder and not _has_encoder(encoder):
            self.skipTest(f"{encoder} is not available.")
        sample = get_sample(f"{FFMPEG_CLI} -hide_banner -y {args}")

        ctx = multiprocessing.get_context("spawn")
        queue: multiprocessing.Queue[dict[str, Any]] = ctx.Queue()
        proc = ctx.Process(target=_decode_with_probe, args=(sample.path, queue))
        proc.start()
        ref = queue.get(timeout=60)
        proc.join(timeout=60)
        hyp = _decode(sample.path)

        self.assertEqual(proc.exitcode, 0)
        for src in ("path", "bytes"):
            for key, value in ref[src].items():
                with self.subTest(src=src, key=key):
                    if isinstance(value, np.ndarray):
                        np.testing.assert_array_equal(hyp[src][key], value, strict=True)
                    else:
                        self.assertEqual(hyp[src][key], value)
