# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Demuxing FLAC data in memory as one packet does not change the output.

The reference decodes the same data in a subprocess with
``SPDL_FLAC_SINGLE_PACKET=0``, which uses FFmpeg's FLAC parser. The library
reads the variable once per process.
"""

import multiprocessing
import os
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import spdl.io

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_FLAC_SINGLE_PACKET"

# (input options, output options)
_CASES = {
    "stereo_s16": (
        "-f lavfi -i sine=frequency=440:duration=3 -ac 2",
        "-sample_fmt s16",
    ),
    "mono_s32": (
        "-f lavfi -i sine=frequency=1000:duration=2:sample_rate=48000",
        "-sample_fmt s32",
    ),
    "short": ("-f lavfi -i sine=duration=0.01", ""),
    "small_blocks": ("-f lavfi -i sine=duration=1 -ac 2", "-frame_size 512"),
}


def _encode(name: str) -> bytes:
    inputs, outputs = _CASES[name]
    cmd = f"{FFMPEG_CLI} -hide_banner -y {inputs} -c:a flac {outputs} sample.flac"
    sample = get_sample(cmd)
    return Path(sample.path).read_bytes()


def _unknown_duration(data: bytes) -> bytes:
    """Set the total samples of STREAMINFO to 0 (unknown)."""
    b = bytearray(data)
    # "fLaC", the block header (4 bytes), then STREAMINFO: the total samples
    # are the low 36 bits of bytes 13 to 17 of the block.
    b[8 + 13] &= 0xF0
    b[8 + 14 : 8 + 18] = b"\x00\x00\x00\x00"
    return bytes(b)


def _decode(data: bytes) -> dict[str, Any]:
    fltp = spdl.io.get_audio_filter_desc(sample_fmt="fltp")

    def frames() -> object:
        f = spdl.io.decode_packets(spdl.io.demux_audio(data), filter_desc=None)
        info = (f.num_frames, f.sample_rate, f.num_channels, f.sample_fmt)
        return info, spdl.io.to_numpy(spdl.io.convert_frames(f)).copy()

    outputs = {
        "fltp": lambda: spdl.io.to_numpy(
            spdl.io.load_audio(data, filter_desc=fltp)
        ).copy(),
        "native": lambda: spdl.io.to_numpy(
            spdl.io.load_audio(data, filter_desc=None)
        ).copy(),
        "frames": frames,
        "window": lambda: spdl.io.to_numpy(
            spdl.io.load_audio(data, timestamp=(0.0, 0.005), filter_desc=None)
        ).copy(),
    }
    ret: dict[str, Any] = {}
    for key, fn in outputs.items():
        try:
            ret[key] = fn()
        except Exception as e:
            ret[key] = f"{type(e).__name__}: {e}"
    return ret


def _decode_all(images: list[bytes]) -> list[dict[str, Any]]:
    return [_decode(d) for d in images]


def _turn_off() -> None:
    os.environ[_ENV] = "0"


def _decode_all_reference(data: list[bytes]) -> list[dict[str, Any]]:
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(1, initializer=_turn_off) as pool:
        return pool.apply(_decode_all, (data,))


class FlacSinglePacketTest(unittest.TestCase):
    def test_same_output(self) -> None:
        """FLAC data decodes as with FFmpeg's FLAC parser."""
        names = list(_CASES)
        data = [_encode(n) for n in names]
        names.append("unknown_duration")
        data.append(_unknown_duration(data[0]))
        refs = _decode_all_reference(data)
        hyps = _decode_all(data)
        for name, ref, hyp in zip(names, refs, hyps):
            for key in ref:
                with self.subTest(case=name, output=key):
                    if isinstance(ref[key], np.ndarray):
                        np.testing.assert_array_equal(hyp[key], ref[key])
                    elif isinstance(ref[key], tuple):
                        self.assertEqual(hyp[key][0], ref[key][0])
                        np.testing.assert_array_equal(hyp[key][1], ref[key][1])
                    else:
                        self.assertEqual(hyp[key], ref[key])
