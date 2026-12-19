# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Skipping the stream-info probe for PNG images does not change the output.

The library reads ``SPDL_SKIP_PNG_PROBE`` once per process, so the reference
run with the probe (``SPDL_SKIP_PNG_PROBE=0``) is in a subprocess.
"""

import multiprocessing
import os
import unittest
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_SKIP_PNG_PROBE"
_SRC = "-f lavfi -i testsrc2=size=96x64 -frames:v 1"


def _props(codec: object) -> dict[str, str]:
    ret = {}
    for name in dir(codec):
        if not name.startswith("_") and not callable(value := getattr(codec, name)):
            ret[name] = repr(value)
    return ret


def _to_numpy(frames: spdl.io.ImageFrames) -> np.ndarray | str:
    try:
        return spdl.io.to_numpy(spdl.io.convert_frames(frames))
    except RuntimeError as e:
        # `convert_frames` does not support some pixel formats (e.g. pal8).
        return str(e)


def _decode_src(src: str | bytes) -> dict[str, Any]:
    packets = spdl.io.demux_image(src)
    frames = spdl.io.decode_packets(packets.clone(), filter_desc=None)
    rgb24 = spdl.io.get_video_filter_desc(pix_fmt="rgb24")
    return {
        "codec": _props(packets.codec),
        "pts": frames.metadata.pts,
        "time_base": frames.metadata.time_base,
        "native": _to_numpy(frames),
        "rgb": spdl.io.to_numpy(spdl.io.load_image(src, filter_desc=rgb24)),
    }


def _decode(path: str) -> dict[str, Any]:
    with open(path, "rb") as f:
        data = f.read()
    return {"path": _decode_src(path), "bytes": _decode_src(data)}


def _decode_with_probe(
    path: str, queue: "multiprocessing.Queue[dict[str, Any]]"
) -> None:
    os.environ[_ENV] = "0"
    queue.put(_decode(path))


class PngProbeSkipTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("rgb24", f"{_SRC} -pix_fmt rgb24 sample.png"),
            ("rgba", f"{_SRC} -pix_fmt rgba sample.png"),
            ("gray", f"{_SRC} -pix_fmt gray sample.png"),
            ("ya8", f"{_SRC} -pix_fmt ya8 sample.png"),
            ("rgb48be", f"{_SRC} -pix_fmt rgb48be sample.png"),
            ("gray16be", f"{_SRC} -pix_fmt gray16be sample.png"),
            ("odd_size", "-f lavfi -i testsrc2=size=97x63 -frames:v 1 sample.png"),
            ("sar", f"{_SRC} -vf setsar=4/3 sample.png"),
            ("dpi", f"{_SRC} -dpi 300 sample.png"),
            ("mixed_prediction", f"{_SRC} -pred mixed sample.png"),
            # The probe runs for these.
            ("gamma", f"{_SRC} -color_trc gamma22 sample.png"),
            (
                "srgb",
                f"{_SRC} -color_primaries bt709 -color_trc iec61966-2-1 sample.png",
            ),
            ("palette", f"{_SRC} -pix_fmt pal8 sample.png"),
            ("monob", f"{_SRC} -pix_fmt monob sample.png"),
        ]
    )
    def test_same_output(self, _: str, args: str) -> None:
        """Codec properties, timestamps and frames are the same as with the
        probe, from a path and from bytes."""
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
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
