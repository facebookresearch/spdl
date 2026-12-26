# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import multiprocessing
import os
import unittest

import spdl.io
import spdl.io.utils
import torch

from ..fixture import FFMPEG_CLI, get_sample

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

_ENV = "SPDL_NVDEC_HIGH_PRIORITY_STREAM"


def _decode_in_process(path: str, env: str | None) -> list[str]:
    """Decode the clip to each pixel format, and return the SHA-256 of each."""
    if env is not None:
        os.environ[_ENV] = env
    cfg = spdl.io.cuda_config(device_index=0)
    digests = []
    with spdl.io.cuda_video_decoders(cfg) as decoders:
        for pix_fmt in ("nv12", "rgb"):
            packets = spdl.io.demux_video(path, bsf="h264_mp4toannexb")
            buffer = decoders.decode(
                packets, pix_fmt=pix_fmt, crop_left=8, scale_width=160, scale_height=120
            )
            output = spdl.io.to_torch(buffer)
            torch.cuda.synchronize()
            digests.append(hashlib.sha256(output.cpu().numpy().tobytes()).hexdigest())
    return digests


def _run(path: str, env: str | None) -> list[str]:
    # A new process, because the variable is read once for each process.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(_decode_in_process, (path, env))


class NvdecPriorityStreamTest(unittest.TestCase):
    def test_switch_keeps_the_output(self) -> None:
        """With the default priority, the decoded frames are the same."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=320x240,format=yuv420p "
            "-c:v libx264 -t 1 sample.mp4"
        )

        default = _run(sample.path, None)
        switched = _run(sample.path, "0")

        self.assertEqual(default, switched)
