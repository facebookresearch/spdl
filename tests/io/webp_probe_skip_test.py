# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Skipping the stream-info probe for WebP images does not change the output.

The library reads ``SPDL_SKIP_WEBP_PROBE`` once per process, so the reference
run with the probe (``SPDL_SKIP_WEBP_PROBE=0``) is in a subprocess.
"""

import multiprocessing
import os
import subprocess
import unittest
from collections.abc import Callable
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_SKIP_WEBP_PROBE"
_SRC = "-f lavfi -i testsrc2=size=96x64 -frames:v 1"
_ALPHA = "-vf format=rgba,colorchannelmixer=aa=0.5"


def _has_encoder(name: str) -> bool:
    out = subprocess.run(
        [FFMPEG_CLI, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return any(line.split()[1:2] == [name] for line in out.splitlines())


def _props(codec: object) -> dict[str, str]:
    ret = {}
    for name in dir(codec):
        if not name.startswith("_") and not callable(value := getattr(codec, name)):
            ret[name] = repr(value)
    return ret


def _attempt(fn: Callable[[], object]) -> object:
    """The result of ``fn``, or the type of the error that it raised.

    FFmpeg decodes no frame of an animated WebP image, so the conversion
    fails, with and without the probe."""
    try:
        return fn()
    except (IndexError, RuntimeError, ValueError) as e:
        return type(e).__name__


def _decode_src(src: str | bytes) -> dict[str, Any]:
    packets = spdl.io.demux_image(src)
    frames = spdl.io.decode_packets(packets.clone(), filter_desc=None)
    return {
        "codec": _props(packets.codec),
        "frames": repr(frames),
        "native": _attempt(lambda: spdl.io.to_numpy(spdl.io.convert_frames(frames))),
        "rgb": _attempt(lambda: spdl.io.to_numpy(spdl.io.load_image(src))),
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


class WebpProbeSkipTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("lossless", f"{_SRC} -c:v libwebp -lossless 1 sample.webp"),
            ("lossy", f"{_SRC} -c:v libwebp -quality 90 sample.webp"),
            (
                "lossless_alpha",
                f"{_SRC} {_ALPHA} -c:v libwebp -lossless 1 sample.webp",
            ),
            ("lossy_alpha", f"{_SRC} {_ALPHA} -c:v libwebp -quality 90 sample.webp"),
            (
                "odd_size",
                "-f lavfi -i testsrc2=size=97x63 -frames:v 1 -c:v libwebp sample.webp",
            ),
            # The probe runs for this.
            (
                "animated",
                "-f lavfi -i testsrc2=size=96x64 -frames:v 3 -c:v libwebp_anim "
                "-loop 0 sample.webp",
            ),
        ]
    )
    def test_same_output(self, _: str, args: str) -> None:
        """Codec properties, timestamps and frames are the same as with the
        probe, from a path and from bytes."""
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
        encoder = args.split("-c:v ")[1].split()[0]
        if not _has_encoder(encoder):
            self.skipTest(f"FFmpeg has no {encoder} encoder.")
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
            self.assertEqual(hyp[src].keys(), ref[src].keys())
            for key, value in ref[src].items():
                with self.subTest(src=src, key=key):
                    if isinstance(value, np.ndarray):
                        np.testing.assert_array_equal(hyp[src][key], value, strict=True)
                    else:
                        self.assertEqual(hyp[src][key], value)
