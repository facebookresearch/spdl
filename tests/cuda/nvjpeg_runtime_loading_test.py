# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import multiprocessing
import os
import tempfile
import unittest
from collections.abc import Callable
from typing import TypeVar

import spdl.io
import spdl.io.utils

from ..fixture import FFMPEG_CLI, get_sample

if not spdl.io.utils.built_with_nvjpeg():
    raise unittest.SkipTest("SPDL is not compiled with NVJPEG support")

DEFAULT_CUDA = 0

T = TypeVar("T")


def _missing_library_path(name: str) -> str:
    return os.path.join(tempfile.gettempdir(), "spdl_missing_library", name)


def _decode_without_nvjpeg(path: str) -> tuple[bool, str | None]:
    """Hide nvJPEG, use CUDA without nvJPEG, then decode with nvJPEG.

    Return whether the CUDA transfer worked, and the error of the nvJPEG call.
    """
    os.environ["SPDL_NVJPEG_PATH"] = _missing_library_path("libnvjpeg.so")
    device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
    frames = spdl.io.decode_packets(spdl.io.demux_image(path))
    buffer = spdl.io.transfer_buffer(
        spdl.io.convert_frames(frames), device_config=device_config
    )
    transferred = spdl.io.to_torch(buffer).device.type == "cuda"
    try:
        spdl.io.decode_image_nvjpeg(path, device_config=device_config)
    except RuntimeError as e:
        return transferred, str(e)
    return transferred, None


def _decode_without_npp(path: str) -> tuple[list[int], str | None]:
    """Hide NPP, decode without and with resizing.

    Return the shape of the decoded image, and the error of the resize call.
    """
    os.environ["SPDL_NPP_PATH"] = _missing_library_path("libnppig.so")
    device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
    buffer = spdl.io.decode_image_nvjpeg(path, device_config=device_config)
    shape = list(spdl.io.to_torch(buffer).shape)
    try:
        spdl.io.decode_image_nvjpeg(
            path, device_config=device_config, scale_width=64, scale_height=48
        )
    except RuntimeError as e:
        return shape, str(e)
    return shape, None


def _run_in_new_process(fn: Callable[[str], T], path: str) -> T:
    # A new process, so that the libraries are not loaded yet.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(fn, (path,))


class NvjpegRuntimeLoadingTest(unittest.TestCase):
    def setUp(self) -> None:
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=320x240 "
            "-frames:v 1 sample.jpg"
        )
        self.sample = get_sample(cmd)

    def test_missing_nvjpeg_fails_only_nvjpeg_calls(self) -> None:
        """Without nvJPEG, CUDA works, and nvJPEG calls tell how to get it."""
        transferred, error = _run_in_new_process(
            _decode_without_nvjpeg, self.sample.path
        )

        self.assertTrue(transferred)
        if error is None:
            self.skipTest("nvJPEG is linked at build time.")
        self.assertIn("nvJPEG", error)
        self.assertIn("SPDL_NVJPEG_PATH", error)

    def test_missing_npp_fails_only_resize(self) -> None:
        """Without NPP, decoding works, and resizing tells how to get NPP."""
        shape, error = _run_in_new_process(_decode_without_npp, self.sample.path)

        self.assertEqual(shape, [3, 240, 320])
        if error is None:
            self.skipTest("NPP is linked at build time.")
        self.assertIn("NPP", error)
        self.assertIn("SPDL_NPP_PATH", error)
