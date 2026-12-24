# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoding PNG images to RGB24 without FFmpeg's PNG decoder does not change
the output.

The reference decodes the same images in a subprocess with
``SPDL_NATIVE_PNG=0``, which uses FFmpeg's decoder. The library reads the
variable once per process.
"""

import multiprocessing
import os
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import spdl.io

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_NATIVE_PNG"

# (pixel format of the image, prediction method of the encoder, size)
_CASES = (
    [
        (pix_fmt, pred, "67x45")
        for pix_fmt in ["rgb24", "rgba", "gray", "ya8", "pal8"]
        for pred in ["none", "sub", "up", "avg", "paeth", "mixed"]
    ]
    + [
        (pix_fmt, "mixed", size)
        for pix_fmt in ["rgb24", "rgba"]
        for size in ["456x256", "33x9", "1x3", "5x1", "2x2"]
    ]
    + [
        ("rgb48be", "paeth", "67x45"),
        ("gray16be", "mixed", "67x45"),
        ("monob", "none", "67x45"),
    ]
)


def _encode(pix_fmt: str, pred: str, size: str) -> bytes:
    # fmt: off
    cmd = f"""
    {FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48 \
        -vf scale={size.replace("x", ":")} -frames:v 1 -pix_fmt {pix_fmt} \
        -pred {pred} -update 1 sample.png
    """
    # fmt: on
    sample = get_sample(cmd)
    return Path(sample.path).read_bytes()


def _decode(data: bytes) -> dict[str, Any]:
    try:
        buf = spdl.io.load_image(data)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {"rgb": spdl.io.to_numpy(buf).copy(), "metadata": repr(buf.metadata)}


def _decode_all(images: list[bytes]) -> list[dict[str, Any]]:
    return [_decode(d) for d in images]


def _turn_off() -> None:
    os.environ[_ENV] = "0"


def _decode_all_with_ffmpeg(images: list[bytes]) -> list[dict[str, Any]]:
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(1, initializer=_turn_off) as pool:
        return pool.apply(_decode_all, (images,))


class NativePngTest(unittest.TestCase):
    def test_same_output(self) -> None:
        """Images of each color type and filter decode as with FFmpeg."""
        images = [_encode(*c) for c in _CASES]
        # A text chunk, a truncated image and a broken image data, which go to
        # FFmpeg's decoder.
        text = (
            images[0][:33]
            + b"\x00\x00\x00\x04tEXtab\x00c\x00\x00\x00\x00"
            + images[0][33:]
        )
        broken = bytearray(images[0])
        broken[60:64] = b"\xff\xff\xff\xff"
        extra = [text, images[1][: len(images[1]) // 2], bytes(broken)]
        refs = _decode_all_with_ffmpeg(images + extra)
        hyps = _decode_all(images + extra)
        for case, ref, hyp in zip(_CASES + ["text", "truncated", "broken"], refs, hyps):
            with self.subTest(case=case):
                self.assertEqual(ref.keys(), hyp.keys())
                if "error" in ref:
                    continue
                np.testing.assert_array_equal(hyp["rgb"], ref["rgb"])
                self.assertEqual(hyp["metadata"], ref["metadata"])
