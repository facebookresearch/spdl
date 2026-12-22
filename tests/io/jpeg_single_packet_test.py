# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reading bytes of one JPEG image as one packet does not change the output.

For bytes of one complete JPEG image, the reference opens the same bytes
with ``format="jpeg_pipe"``, which keeps the parser of the JPEG image
demuxer, as before. Other bytes open with the format probe, as before, and
the demuxer that the probe chooses depends on the FFmpeg version. For them,
the reference opens the same bytes in a subprocess with
``SPDL_SKIP_JPEG_FORMAT_PROBE=0``, which turns off reading as one packet.
The library reads the variable once per process.
"""

import importlib
import io
import multiprocessing
import os
import struct
import unittest
from collections.abc import Callable
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

_REF_FORMAT = "jpeg_pipe"
_ENV = "SPDL_SKIP_JPEG_FORMAT_PROBE"


def _import_pil_image() -> Any:
    """Import `PIL.Image`. Skip the test if Pillow is not installed, because
    Pillow is an optional test dependency."""
    try:
        return importlib.import_module("PIL.Image")
    except ImportError:
        raise unittest.SkipTest("Pillow is not installed.") from None


def _error(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"


def _props(codec: object) -> dict[str, str]:
    ret = {}
    for name in dir(codec):
        if name.startswith("_"):
            continue
        try:
            value = getattr(codec, name)
        except Exception as e:
            ret[name] = _error(e)
            continue
        if not callable(value):
            ret[name] = repr(value)
    return ret


def _decode(src: bytes | memoryview, format: str | None = None) -> dict[str, Any]:
    dmx_cfg = spdl.io.demux_config(format=format) if format else None
    ret: dict[str, Any] = {}
    try:
        packets = spdl.io.demux_image(src, demux_config=dmx_cfg, name="img")
    except Exception as e:
        return {"error": _error(e)}
    ret["codec"] = _props(packets.codec)
    try:
        frames = spdl.io.decode_packets(packets.clone(), filter_desc=None)
        ret["pts"] = frames.metadata.pts
        ret["time_base"] = frames.metadata.time_base
        ret["native"] = spdl.io.to_numpy(spdl.io.convert_frames(frames))
    except Exception as e:
        ret["native"] = _error(e)
    rgb24 = spdl.io.get_video_filter_desc(pix_fmt="rgb24")
    try:
        ret["rgb"] = spdl.io.to_numpy(
            spdl.io.load_image(src, demux_config=dmx_cfg, filter_desc=rgb24, name="img")
        )
    except Exception as e:
        ret["rgb"] = _error(e)
    return ret


def _pil_jpeg(mode: str = "RGB", size: tuple[int, int] = (64, 48), **kw: Any) -> bytes:
    xs, ys = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    channels = 4 if mode == "CMYK" else 3
    arr = np.stack(
        [(xs * 7 + ys * 3 + 40 * c) % 256 for c in range(channels)], axis=-1
    ).astype(np.uint8)
    img = _import_pil_image().fromarray(arr, "CMYK" if mode == "CMYK" else "RGB")
    if mode == "L":
        img = img.convert("L")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90, **kw)
    return buf.getvalue()


def _segment(marker: int, payload: bytes) -> bytes:
    return struct.pack(">BBH", 0xFF, marker, len(payload) + 2) + payload


def _ycck(cmyk: bytes) -> bytes:
    """Mark the Adobe segment of a CMYK image as YCCK (transform 2)."""
    i = cmyk.index(b"Adobe")
    data = bytearray(cmyk)
    data[i + 11] = 2
    return bytes(data)


def _jpeg_440(width: int, height: int) -> bytes:
    """A flat baseline image with 4:4:0 chroma (luma sampling 1x2).

    Each Huffman table has one code of length 1: DC difference 0 and the end
    of block. So every block is 2 zero bits, and every MCU (2 luma blocks
    and 2 chroma blocks) is one zero byte.
    """
    sof = struct.pack(">BHHB", 8, height, width, 3) + bytes(
        [1, 0x12, 0, 2, 0x11, 0, 3, 0x11, 0]
    )
    one_code = bytes([1] + [0] * 15) + b"\x00"
    sos = bytes([3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0])
    mcus = -(-width // 8) * -(-height // 16)
    return (
        b"\xff\xd8"
        + _segment(0xDB, b"\x00" + bytes([1] * 64))
        + _segment(0xC0, sof)
        + _segment(0xC4, b"\x00" + one_code)
        + _segment(0xC4, b"\x10" + one_code)
        + _segment(0xDA, sos)
        + b"\x00" * mcus
        + b"\xff\xd9"
    )


def _corrupt(data: bytes) -> bytes:
    """Overwrite entropy-coded data in the middle with bytes other than 0xFF."""
    ret = bytearray(data)
    start = data.index(b"\xff\xda") + 64
    ret[start : start + 32] = bytes(range(32))
    return bytes(ret)


def _exif() -> bytes:
    exif = _import_pil_image().Exif()
    exif[0x010F] = "maker"
    return exif.tobytes()


def _baseline() -> bytes:
    return _pil_jpeg()


def _get_cases() -> dict[str, Callable[[], bytes]]:
    return {
        "baseline_420": _baseline,
        "baseline_422": lambda: _pil_jpeg(subsampling="4:2:2"),
        "baseline_444": lambda: _pil_jpeg(subsampling="4:4:4"),
        "baseline_440": lambda: _jpeg_440(24, 40),
        "odd_440": lambda: _jpeg_440(15, 17),
        "progressive": lambda: _pil_jpeg(progressive=True),
        "progressive_odd": lambda: _pil_jpeg(size=(37, 23), progressive=True),
        "exif": lambda: _pil_jpeg(exif=_exif()),
        "icc": lambda: _pil_jpeg(icc_profile=b"\x00" * 128),
        "comment": lambda: _pil_jpeg(comment=b"a comment"),
        "app_markers": lambda: _pil_jpeg(exif=_exif(), comment=b"c", dpi=(72, 96)),
        "gray": lambda: _pil_jpeg("L"),
        "gray_odd": lambda: _pil_jpeg("L", size=(13, 7)),
        "cmyk": lambda: _pil_jpeg("CMYK"),
        "ycck": lambda: _ycck(_pil_jpeg("CMYK")),
        "restart_blocks": lambda: _pil_jpeg(restart_marker_blocks=1),
        "restart_rows": lambda: _pil_jpeg(restart_marker_rows=1, progressive=True),
        "odd_1x1": lambda: _pil_jpeg(size=(1, 1)),
        "odd_499x375": lambda: _pil_jpeg(size=(499, 375)),
        "odd_444": lambda: _pil_jpeg(size=(17, 9), subsampling="4:4:4"),
        "truncated": lambda: _baseline()[: len(_baseline()) // 2],
        "truncated_header": lambda: _baseline()[:100],
        "corrupt": lambda: _corrupt(_baseline()),
        "bad_sof": lambda: _baseline().replace(
            b"\xff\xc0\x00\x11\x08", b"\xff\xc0\x00\x11\x09"
        ),
        "two_images": lambda: _baseline() * 2,
    }


# Bytes of one complete JPEG image.
_SINGLE_CASES = [
    "baseline_420",
    "baseline_422",
    "baseline_444",
    "baseline_440",
    "odd_440",
    "progressive",
    "progressive_odd",
    "exif",
    "icc",
    "comment",
    "app_markers",
    "gray",
    "gray_odd",
    "cmyk",
    "ycck",
    "restart_blocks",
    "restart_rows",
    "odd_1x1",
    "odd_499x375",
    "odd_444",
    "corrupt",
    "bad_sof",
]

# Other bytes, which open with the format probe.
_OTHER_CASES = [
    "truncated",
    "truncated_header",
    "two_images",
]


def _decode_without_one_packet(
    cases: list[str], queue: "multiprocessing.Queue[dict[str, Any]]"
) -> None:
    os.environ[_ENV] = "0"
    queue.put({case: _decode(_get_cases()[case]()) for case in cases})


def _assert_same(test: unittest.TestCase, data: bytes, ref: dict[str, Any]) -> None:
    for src in (data, memoryview(data)):
        hyp = _decode(src)
        test.assertEqual(hyp.keys(), ref.keys())
        for key, value in ref.items():
            with test.subTest(src=type(src).__name__, key=key):
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(hyp[key], value, strict=True)
                else:
                    test.assertEqual(hyp[key], value)


class JpegSinglePacketTest(unittest.TestCase):
    _other_refs: dict[str, dict[str, Any]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        _import_pil_image()
        ctx = multiprocessing.get_context("spawn")
        queue: multiprocessing.Queue[dict[str, Any]] = ctx.Queue()
        proc = ctx.Process(
            target=_decode_without_one_packet, args=(_OTHER_CASES, queue)
        )
        proc.start()
        cls._other_refs = queue.get(timeout=120)
        proc.join(timeout=60)

    @parameterized.expand(_SINGLE_CASES)
    def test_same_output(self, case: str) -> None:
        """Codec properties, timestamps, frames and errors are the same as
        with the parser."""
        data = _get_cases()[case]()
        _assert_same(self, data, _decode(data, _REF_FORMAT))

    @parameterized.expand(_OTHER_CASES)
    def test_same_output_other_bytes(self, case: str) -> None:
        """For bytes that are not one complete JPEG image, codec properties,
        timestamps, frames and errors are the same as without reading as one
        packet."""
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
        data = _get_cases()[case]()
        _assert_same(self, data, self._other_refs[case])
