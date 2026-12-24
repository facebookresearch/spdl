# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A thread reuses its MJPEG decoder, and the output does not change.

The reference decodes each image in a new thread, which has no decoder to
reuse. The images use the standard Huffman tables, their own (optimal)
tables, or no tables (the decoder then uses the standard tables). A decoder
that has other tables than the standard ones must not decode an image that
does not define these tables again. An image with a "CS=ITU601" comment
(limited range) leaves the range in the decoder, so the decoder is not kept
after it.
"""

import itertools
import threading
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import spdl.io
from numpy.typing import NDArray

from ..fixture import FFMPEG_CLI, get_sample

T = TypeVar("T")

_DHT = 0xC4
_SOS = 0xDA


def _encode(size: str, pix_fmt: str, huffman: str, extra: str = "") -> bytes:
    # fmt: off
    cmd = f"""
    {FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size={size} \
        -frames:v 1 -pix_fmt {pix_fmt} -c:v mjpeg -huffman {huffman} {extra} \
        sample.jpg
    """
    # fmt: on
    sample = get_sample(cmd)
    return Path(sample.path).read_bytes()


def _strip_huffman_tables(data: bytes) -> bytes:
    """Remove the DHT segments before the first scan."""
    out, pos = bytearray(data[:2]), 2
    while data[pos + 1] != _SOS:
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if data[pos + 1] != _DHT:
            out += data[pos : pos + 2 + length]
        pos += 2 + length
    out += data[pos:]
    return bytes(out)


def _load_image(data: bytes) -> NDArray[np.uint8]:
    return spdl.io.to_numpy(spdl.io.load_image(data))


def _decode_packets(data: bytes) -> NDArray[np.uint8]:
    frames = spdl.io.decode_packets(spdl.io.demux_image(data), filter_desc=None)
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _in_new_thread(fn: Callable[[], T]) -> T:
    ret: list[T] = []
    t = threading.Thread(target=lambda: ret.append(fn()))
    t.start()
    t.join()
    return ret[0]


class MjpegDecoderReuseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        standard = _encode("32x32", "yuvj444p", "default")
        cls.images = {
            "optimal_420": _encode("64x48", "yuvj420p", "optimal"),
            "standard_444": standard,
            "no_tables": _strip_huffman_tables(standard),
            "optimal_gray": _encode("48x64", "gray", "optimal"),
            "standard_420": _encode("16x16", "yuvj420p", "default"),
            "itu601_420": _encode("32x16", "yuv420p", "default", "-strict -1"),
        }

    def _check(self, decode: Callable[[bytes], NDArray[np.uint8]]) -> None:
        refs = {
            name: _in_new_thread(lambda data=data: decode(data))
            for name, data in self.images.items()
        }

        def run() -> list[tuple[tuple[str, ...], str]]:
            mismatches: list[tuple[tuple[str, ...], str]] = []
            for order in itertools.permutations(self.images, 3):
                for name in order:
                    if not np.array_equal(decode(self.images[name]), refs[name]):
                        mismatches.append((order, name))
            return mismatches

        self.assertEqual(_in_new_thread(run), [])
        # Without tables, the decoder uses the standard tables.
        np.testing.assert_array_equal(refs["no_tables"], refs["standard_444"])

    def test_load_image(self) -> None:
        """`load_image` gives the same output as a new decoder."""
        self._check(_load_image)

    def test_decode_packets(self) -> None:
        """`decode_packets` gives the same output as a new decoder."""
        self._check(_decode_packets)
