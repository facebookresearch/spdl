# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest

import numpy as np
import spdl.io
import torch
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample


class TestPinMemory(unittest.TestCase):
    @parameterized.expand(
        [
            (True,),
            (False,),
        ]
    )
    def test_pin_memory_smoke_test(self, pin_memory: bool) -> None:
        """can obtain pinned memory storage"""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,"
            "format=yuv422p -frames:v 1 sample.jpeg"
        )
        sample = get_sample(cmd)

        packets = spdl.io.demux_image(sample.path)
        frames = spdl.io.decode_packets(packets)

        size = frames.width * frames.height * 3
        storage = spdl.io.cpu_storage(size, pin_memory=pin_memory)

        buffer = spdl.io.convert_frames(frames, storage=storage)
        stream = torch.cuda.Stream(device=0)
        cuda_config = spdl.io.cuda_config(device_index=0, stream=stream.cuda_stream)
        cuda_buffer = spdl.io.transfer_buffer(buffer, device_config=cuda_config)
        tensor = spdl.io.to_torch(cuda_buffer)

        print(tensor.device)

    def test_pin_memory_small(self) -> None:
        """convert_frames fails if the size of memory region is too small"""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,"
            "format=yuv422p -frames:v 1 sample.jpeg"
        )
        sample = get_sample(cmd)

        packets = spdl.io.demux_image(sample.path)
        frames = spdl.io.decode_packets(packets.clone())
        storage = spdl.io.cpu_storage(1, pin_memory=False)
        # The conversion consumes the frames, so convert a second decoding.
        ref = spdl.io.convert_frames(spdl.io.decode_packets(packets.clone()))
        needed = spdl.io.to_numpy(ref).nbytes

        with self.assertRaisesRegex(
            ValueError,
            f"^storage is too small: the output needs {needed} bytes, "
            "but storage has 1 bytes$",
        ):
            spdl.io.convert_frames(frames, storage=storage)

    @parameterized.expand(
        [
            (True,),
            (False,),
        ]
    )
    def test_pin_memory_invalid_size(self, pin_memory: bool) -> None:
        """convert_frames fails if size is invalid."""
        with self.assertRaises(RuntimeError):
            spdl.io.cpu_storage(0, pin_memory=pin_memory)

        with self.assertRaises(TypeError):
            spdl.io.cpu_storage(-1, pin_memory=pin_memory)

    def test_pin_memory_convert_array(self) -> None:
        """convert_array can handle pinned memory."""
        vals = np.arange(0, 10, dtype=np.int64)
        storage = spdl.io.cpu_storage(vals.nbytes, pin_memory=True)
        buffer = spdl.io.convert_array(vals, storage=storage)
        cuda_buffer = spdl.io.transfer_buffer(
            buffer,
            device_config=spdl.io.cuda_config(device_index=0),
        )
        tensor = spdl.io.to_torch(cuda_buffer)

        self.assertEqual(tensor.shape, (10,))
        self.assertEqual(tensor.dtype, torch.int64)
        self.assertEqual(tensor.device, torch.device("cuda:0"))
        np.testing.assert_array_equal(tensor.cpu().numpy(), vals, strict=True)

    def test_pin_memory_convert_array_invalid_size(self) -> None:
        """convert_array fails if storage is small."""
        vals = np.arange(0, 10, dtype=np.int64)
        storage = spdl.io.cpu_storage(vals.nbytes // 2, pin_memory=True)
        with self.assertRaisesRegex(
            ValueError,
            "^storage is too small: the output needs 80 bytes, "
            "but storage has 40 bytes$",
        ):
            spdl.io.convert_array(vals, storage=storage)
