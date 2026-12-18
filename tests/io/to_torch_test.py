# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`to_torch` converts CPU buffers to tensors without copying."""

import gc
import unittest

import numpy as np
import spdl.io
import torch
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample


class ToTorchTest(unittest.TestCase):
    def _check(self, buffer: spdl.io.CPUBuffer) -> None:
        ref = np.array(buffer, copy=True)
        tensor = spdl.io.to_torch(buffer)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.device, torch.device("cpu"))
        self.assertFalse(tensor.requires_grad)
        self.assertEqual(tensor.data_ptr(), buffer.__array_interface__["data"][0])
        np.testing.assert_array_equal(tensor.numpy(), ref, strict=True)
        # The tensor keeps the memory of the buffer.
        del buffer
        gc.collect()
        np.testing.assert_array_equal(tensor.numpy(), ref, strict=True)

    def test_image(self) -> None:
        """An RGB image becomes a uint8 tensor of shape (H, W, 3)."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48 "
            "-frames:v 1 sample.png"
        )
        self._check(spdl.io.load_image(sample.path))

    @parameterized.expand([("fltp",), ("s16",), ("u8p",), ("dbl",)])
    def test_audio(self, sample_fmt: str) -> None:
        """Audio becomes a tensor of the sample format, planar or interleaved."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=duration=1 "
            "-ac 2 -c:a pcm_s16le sample.wav"
        )
        self._check(
            spdl.io.load_audio(
                sample.path,
                filter_desc=spdl.io.get_audio_filter_desc(sample_fmt=sample_fmt),
            )
        )

    @parameterized.expand([("int32",), ("uint16",), ("float16",), ("bool",)])
    def test_array_interface(self, dtype: str) -> None:
        """Any object with `__array_interface__` is converted without a copy."""
        arr = np.arange(12).astype(dtype).reshape(3, 4)

        class Wrapper:
            __array_interface__ = arr.__array_interface__

        tensor = spdl.io.to_torch(Wrapper())
        self.assertEqual(tensor.data_ptr(), arr.ctypes.data)
        np.testing.assert_array_equal(tensor.numpy(), arr, strict=True)

    def test_zero_size(self) -> None:
        """A zero-size array becomes a zero-size tensor of the same shape."""
        arr = np.zeros((0, 3), dtype=np.uint8)

        class Wrapper:
            __array_interface__ = arr.__array_interface__

        tensor = spdl.io.to_torch(Wrapper())
        self.assertEqual(tuple(tensor.shape), (0, 3))
        self.assertEqual(tensor.dtype, torch.uint8)
