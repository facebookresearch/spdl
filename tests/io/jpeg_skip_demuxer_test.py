# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Demuxing a single JPEG image in memory without libavformat does not change
the packets, the codec, the frames or the errors.

The reference runs in a subprocess with ``SPDL_SKIP_JPEG_DEMUXER=0``, which
opens the image with libavformat. The library reads the variable once per
process.
"""

import multiprocessing
import os
import unittest
from typing import Any

import spdl.io

from .jpeg_single_packet_test import (
    _assert_same,
    _decode,
    _error,
    _get_cases,
    _import_pil_image,
    _OTHER_CASES,
    _SINGLE_CASES,
)

_ENV = "SPDL_SKIP_JPEG_DEMUXER"


def _demuxer_calls(src: bytes) -> dict[str, Any]:
    """Other uses of a demuxer of the image: a second demux, and a query
    before the demux."""
    ret: dict[str, Any] = {}
    try:
        demuxer = spdl.io.Demuxer(src)
        ret["first"] = repr(demuxer.demux_image())
        try:
            ret["second"] = repr(demuxer.demux_image())
        except Exception as e:
            ret["second"] = _error(e)
    except Exception as e:
        ret["first"] = _error(e)
    try:
        demuxer = spdl.io.Demuxer(src)
        ret["has_audio"] = demuxer.has_audio()
        ret["after_query"] = repr(demuxer.demux_image())
    except Exception as e:
        ret["after_query"] = _error(e)
    return ret


def _strip_address(value: Any) -> Any:
    # The default name holds the address of the data, which differs between
    # processes.
    if isinstance(value, dict):
        return {k: _strip_address(v) for k, v in value.items()}
    if isinstance(value, str) and "<Bytes: 0x" in value:
        start = value.index("<Bytes: 0x")
        return value[:start] + "<Bytes>" + value[value.index(">", start) + 1 :]
    return value


def _run(cases: list[str]) -> dict[str, Any]:
    data = _get_cases()
    return {
        case: {
            "decode": _decode(data[case]()),
            "calls": _strip_address(_demuxer_calls(data[case]())),
        }
        for case in cases
    }


def _turn_off() -> None:
    os.environ[_ENV] = "0"


class SkipJpegDemuxerTest(unittest.TestCase):
    def test_same_output(self) -> None:
        """Single images, and other bytes, demux and decode as with
        libavformat."""
        _import_pil_image()
        cases = _SINGLE_CASES + _OTHER_CASES
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(1, initializer=_turn_off) as pool:
            refs = pool.apply(_run, (cases,))
        data = _get_cases()
        for case in cases:
            with self.subTest(case=case):
                _assert_same(self, data[case](), refs[case]["decode"])
                self.assertEqual(
                    _strip_address(_demuxer_calls(data[case]())),
                    refs[case]["calls"],
                )
