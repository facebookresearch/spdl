# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opening one PNG image without the format probe does not change the output.

The library reads ``SPDL_SKIP_PNG_FORMAT_PROBE`` once per process, so the
reference run with the format probe (``SPDL_SKIP_PNG_FORMAT_PROBE=0``) is in a
subprocess.
"""

import multiprocessing
import os
import shutil
import tempfile
import unittest
from typing import Any

import numpy as np
import spdl.io

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_SKIP_PNG_FORMAT_PROBE"
_SRC = "-f lavfi -i testsrc2=size=96x64"


def _props(codec: object) -> dict[str, str]:
    ret = {}
    for name in dir(codec):
        if not name.startswith("_") and not callable(value := getattr(codec, name)):
            ret[name] = repr(value)
    return ret


def _decode_src(src: str | bytes) -> dict[str, Any]:
    try:
        packets = spdl.io.demux_image(src)
        frames = spdl.io.decode_packets(packets.clone(), filter_desc=None)
        rgb24 = spdl.io.get_video_filter_desc(pix_fmt="rgb24")
        return {
            "codec": _props(packets.codec),
            "pts": frames.metadata.pts,
            "time_base": frames.metadata.time_base,
            "rgb": spdl.io.to_numpy(spdl.io.load_image(src, filter_desc=rgb24)),
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _decode(srcs: dict[str, str]) -> dict[str, Any]:
    ret = {}
    for name, path in srcs.items():
        with open(path, "rb") as f:
            data = f.read()
        ret[name] = {"path": _decode_src(path), "bytes": _decode_src(data)}
    return ret


def _decode_with_probe(
    srcs: dict[str, str], queue: "multiprocessing.Queue[dict[str, Any]]"
) -> None:
    os.environ[_ENV] = "0"
    queue.put(_decode(srcs))


class PngFormatProbeSkipTest(unittest.TestCase):
    def test_same_output(self) -> None:
        """Codec properties, timestamps, frames and errors are the same as
        with the format probe, for one PNG image (from a path with a `.png`
        or `.PNG` extension and from bytes), an animated PNG, two images
        back to back, an image with trailing data, a JPEG image named
        `.png` and a PNG image named `.jpg`."""
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
        png = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_SRC} -frames:v 1 a.png")
        apng = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y {_SRC} -frames:v 3 -f apng a.apng"
        )
        jpeg = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_SRC} -frames:v 1 a.jpg")
        with tempfile.TemporaryDirectory() as tmp:
            with open(png.path, "rb") as f:
                data = f.read()
            srcs = {"png": png.path}
            for name, content in [
                ("upper.PNG", data),
                ("two.png", data + data),
                ("trailing.png", data + b"\0" * 16),
            ]:
                path = os.path.join(tmp, name)
                with open(path, "wb") as f:
                    f.write(content)
                srcs[name] = path
            for name, src in [
                ("animated.png", apng.path),
                ("jpeg.png", jpeg.path),
                ("png.jpg", png.path),
            ]:
                path = os.path.join(tmp, name)
                shutil.copyfile(src, path)
                srcs[name] = path

            ctx = multiprocessing.get_context("spawn")
            queue: multiprocessing.Queue[dict[str, Any]] = ctx.Queue()
            proc = ctx.Process(target=_decode_with_probe, args=(srcs, queue))
            proc.start()
            ref = queue.get(timeout=60)
            proc.join(timeout=60)
            hyp = _decode(srcs)

        self.assertEqual(proc.exitcode, 0)
        self.assertEqual(hyp.keys(), ref.keys())
        for name in ref:
            for src in ("path", "bytes"):
                for key, value in ref[name][src].items():
                    with self.subTest(name=name, src=src, key=key):
                        if isinstance(value, np.ndarray):
                            np.testing.assert_array_equal(
                                hyp[name][src][key], value, strict=True
                            )
                        else:
                            self.assertEqual(hyp[name][src][key], value)
