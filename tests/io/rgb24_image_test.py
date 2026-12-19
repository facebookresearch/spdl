# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""An RGB24 image converted to RGB24 does not go through the filter graph,
and the output does not change.

The reference adds a `null` filter, so that the filter graph is used.
"""

import unittest
from pathlib import Path
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample

_SRC = "-f lavfi -i testsrc2=size={size} -frames:v 1"
_RGB24 = spdl.io.get_video_filter_desc(pix_fmt="rgb24")
_REFERENCE = "format=pix_fmts=rgb24,null"


def _decode(src: str | bytes, filter_desc: str | None) -> dict[str, Any]:
    packets = spdl.io.demux_image(src)
    frames = spdl.io.decode_packets(packets, filter_desc=filter_desc)
    buffer = spdl.io.load_image(src, filter_desc=filter_desc)
    return {
        "pix_fmt": frames.pix_fmt,
        "width": frames.width,
        "height": frames.height,
        "pts": list(frames.metadata.pts),
        "time_base": frames.metadata.time_base,
        "frames": spdl.io.to_numpy(spdl.io.convert_frames(frames)),
        "buffer": spdl.io.to_numpy(buffer),
        "buffer_pts": list(buffer.metadata.pts),  # type: ignore[union-attr]
    }


class Rgb24ImageTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("rgb24", "96x64", "-pix_fmt rgb24", "png"),
            ("odd_size", "97x65", "-pix_fmt rgb24", "png"),
            ("sar", "96x64", "-vf setsar=4/3 -pix_fmt rgb24", "png"),
            # Other formats take the filter graph, as before.
            ("rgba", "96x64", "-pix_fmt rgba", "png"),
            ("gray", "96x64", "-pix_fmt gray", "png"),
            ("rgb48", "96x64", "-pix_fmt rgb48be", "png"),
            ("bmp", "96x64", "-pix_fmt bgr24", "bmp"),
        ]
    )
    def test_same_output(self, _: str, size: str, args: str, ext: str) -> None:
        """Frames, buffers and timestamps (from a path and from bytes) are the
        same as through the filter graph."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y {_SRC.format(size=size)} {args} sample.{ext}"
        )
        for src in (sample.path, Path(sample.path).read_bytes()):
            ref = _decode(src, _REFERENCE)
            hyp = _decode(src, _RGB24)
            for key, value in ref.items():
                with self.subTest(src=type(src).__name__, key=key):
                    if key in ("frames", "buffer"):
                        np.testing.assert_array_equal(hyp[key], value, strict=True)
                    else:
                        self.assertEqual(hyp[key], value)
