# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The PNG formats that are converted to RGB24 without the filter graph give
the same output as the filter graph.

The reference adds a `null` filter, so that the filter graph is used.
"""

import importlib
import io
import unittest
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample

_RGB24 = spdl.io.get_video_filter_desc(pix_fmt="rgb24")
_REFERENCE = "format=pix_fmts=rgb24,null"
_SIZES = [(1, 1), (3, 3), (499, 375)]


def _import_pil_image() -> Any:
    """Import `PIL.Image`. Skip the test if Pillow is not installed, because
    Pillow is an optional test dependency."""
    try:
        return importlib.import_module("PIL.Image")
    except ImportError:
        raise unittest.SkipTest("Pillow is not installed.") from None


def _encode_png(mode: str, width: int, height: int) -> bytes:
    """Encode random pixels as PNG. `mode` is PIL's mode, and `P_tRNS` is a
    palette with transparency."""
    pil_image = _import_pil_image()
    rng = np.random.default_rng(width * height)
    kwargs = {}
    match mode:
        case "RGBA" | "LA":
            shape = (height, width, len(mode))
            img = pil_image.fromarray(rng.integers(0, 256, shape).astype(np.uint8))
        case "I;16":
            shape = (height, width)
            img = pil_image.fromarray(rng.integers(0, 65536, shape).astype(np.uint16))
        case "L" | "P" | "P_tRNS":
            shape = (height, width)
            img = pil_image.fromarray(rng.integers(0, 256, shape).astype(np.uint8))
            if mode != "L":
                # The pixels become palette indices.
                img.putpalette(rng.integers(0, 256, 768).astype(np.uint8).tolist())
            if mode == "P_tRNS":
                kwargs["transparency"] = bytes(range(256))
        case _:
            raise ValueError(mode)
    if img.mode != mode.removesuffix("_tRNS"):
        raise AssertionError(f"Unexpected mode: {img.mode}")
    buf = io.BytesIO()
    img.save(buf, format="PNG", **kwargs)
    return buf.getvalue()


def _decode(src: bytes, filter_desc: str | None) -> dict[str, Any]:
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


class PngRgb24Test(unittest.TestCase):
    def _assert_same_as_filter_graph(self, src: bytes, decoded_pix_fmt: str) -> None:
        frames = spdl.io.decode_packets(spdl.io.demux_image(src), filter_desc=None)
        self.assertEqual(frames.pix_fmt, decoded_pix_fmt)
        ref = _decode(src, _REFERENCE)
        hyp = _decode(src, _RGB24)
        for key, value in ref.items():
            with self.subTest(key=key):
                if key in ("frames", "buffer"):
                    np.testing.assert_array_equal(hyp[key], value, strict=True)
                else:
                    self.assertEqual(hyp[key], value)

    @parameterized.expand(
        [
            (f"{mode}_{w}x{h}", mode, w, h, pix_fmt)
            for mode, pix_fmt in [
                ("RGBA", "rgba"),
                ("P", "pal8"),
                ("P_tRNS", "pal8"),
                ("L", "gray"),
                ("LA", "ya8"),
                ("I;16", "gray16be"),
            ]
            for w, h in _SIZES
        ]
    )
    def test_same_output(
        self, _: str, mode: str, width: int, height: int, pix_fmt: str
    ) -> None:
        """Frames, buffers and timestamps are the same as through the filter
        graph: the alpha (of the pixels and of the palette) is dropped, and
        gray is replicated."""
        self._assert_same_as_filter_graph(_encode_png(mode, width, height), pix_fmt)

    @parameterized.expand(
        [
            ("rgba", "rgba"),
            ("pal8", "pal8"),
            ("gray", "gray"),
            ("ya8", "ya8"),
            ("gray16be", "gray16be"),
            # Not converted directly (the filter graph dithers it).
            ("rgb48be", "rgb48be"),
        ]
    )
    def test_interlaced(self, pix_fmt: str, decoded_pix_fmt: str) -> None:
        """Interlaced (Adam7) PNGs give the same output as through the filter
        graph."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=499x375 "
            f"-frames:v 1 -flags +ildct -pix_fmt {pix_fmt} sample.png"
        )
        with open(sample.path, "rb") as f:
            src = f.read()
        # The interlace method of the IHDR chunk.
        self.assertEqual(src[28], 1)
        self._assert_same_as_filter_graph(src, decoded_pix_fmt)
