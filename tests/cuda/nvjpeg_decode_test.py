# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import io
import unittest
from random import randbytes
from typing import Any

import numpy as np
import spdl.io
import spdl.io.utils
import torch

from ..fixture import FFMPEG_CLI, get_sample, get_samples

DEFAULT_CUDA = 0


if not spdl.io.utils.built_with_nvjpeg():
    raise unittest.SkipTest("SPDL is not compiled with NVJPEG support")


def _import_pil_image() -> Any:
    """Import `PIL.Image`. Skip the test if Pillow is not installed, because
    Pillow is an optional test dependency."""
    try:
        return importlib.import_module("PIL.Image")
    except ImportError:
        raise unittest.SkipTest("Pillow is not installed.") from None


def _encode_progressive_jpeg(array: np.ndarray) -> bytes:
    """Encode the image as a progressive JPEG."""
    pil_image = _import_pil_image()
    buffer = io.BytesIO()
    pil_image.fromarray(array).save(buffer, format="JPEG", progressive=True)
    return buffer.getvalue()


class TestNvjpegDecode(unittest.TestCase):
    def test_decode_memoryview(self) -> None:
        """A memoryview is decoded as one image rather than a batch of integers."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.jpg"
        sample = get_sample(cmd)

        with open(sample.path, "rb") as file:
            data = memoryview(file.read())

        buffer = spdl.io.decode_image_nvjpeg(
            data,
            device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
        )
        tensor = spdl.io.to_torch(buffer)

        self.assertEqual(tensor.shape, torch.Size([3, 240, 320]))

    def test_rejects_unsupported_memoryview_layouts(self) -> None:
        """The CUDA extension validates the layout of borrowed byte buffers."""
        views = {
            "positive_stride": memoryview(bytearray(8))[::2],
            "negative_stride": memoryview(bytearray(8))[::-1],
            "multidimensional": memoryview(bytearray(8)).cast("B", (2, 4)),
            "multi_byte": memoryview(bytearray(8)).cast("H"),
        }

        for layout, data in views.items():
            with self.subTest(layout=layout):
                with self.assertRaisesRegex(
                    ValueError, "one-dimensional, C-contiguous byte buffer"
                ):
                    spdl.io.decode_image_nvjpeg(
                        data,
                        device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
                    )

    def test_decode_pix_fmt(self) -> None:
        """"""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.jpg"
        sample = get_sample(cmd)

        def _test(data, pix_fmt):
            buffer = spdl.io.decode_image_nvjpeg(
                data,
                device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
                pix_fmt=pix_fmt,
            )
            tensor = spdl.io.to_torch(buffer)
            self.assertEqual(tensor.dtype, torch.uint8)
            self.assertEqual(tensor.shape, torch.Size([3, 240, 320]))
            self.assertEqual(tensor.device, torch.device("cuda", DEFAULT_CUDA))
            self.assertFalse(torch.equal(tensor[0], tensor[1]))
            self.assertFalse(torch.equal(tensor[1], tensor[2]))
            self.assertFalse(torch.equal(tensor[2], tensor[0]))
            return tensor

        rgb_tensor = _test(sample.path, "rgb")
        bgr_tensor = _test(sample.path, "bgr")

        torch.testing.assert_close(rgb_tensor[0], bgr_tensor[2])
        torch.testing.assert_close(rgb_tensor[1], bgr_tensor[1])
        torch.testing.assert_close(rgb_tensor[2], bgr_tensor[0])

    def test_decode_rubbish(self) -> None:
        """When decoding fails, it should raise an error instead of segfault then,
        subsequent valid decodings should succeed"""

        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample_%10d.jpg"
        srcs = get_samples(cmd)

        for _ in range(10):
            rubbish = randbytes(2096)
            with self.assertRaises(RuntimeError):
                spdl.io.decode_image_nvjpeg(
                    rubbish,
                    device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
                )

        for src in srcs:
            buffer = spdl.io.decode_image_nvjpeg(
                src.path,
                device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            )

            tensor = spdl.io.to_torch(buffer)
            self.assertEqual(tensor.dtype, torch.uint8)
            self.assertEqual(tensor.shape, torch.Size([3, 240, 320]))
            self.assertEqual(tensor.device, torch.device("cuda", DEFAULT_CUDA))
            self.assertFalse(torch.equal(tensor[0], tensor[1]))
            self.assertFalse(torch.equal(tensor[1], tensor[2]))
            self.assertFalse(torch.equal(tensor[2], tensor[0]))

    def test_decode_resize(self) -> None:
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.jpg"
        sample = get_sample(cmd)

        buffer = spdl.io.decode_image_nvjpeg(
            sample.path,
            device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            scale_width=160,
            scale_height=120,
        )
        tensor = spdl.io.to_torch(buffer)
        self.assertEqual(tensor.dtype, torch.uint8)
        self.assertEqual(tensor.shape, torch.Size([3, 120, 160]))
        self.assertEqual(tensor.device, torch.device("cuda", DEFAULT_CUDA))
        self.assertFalse(torch.equal(tensor[0], tensor[1]))
        self.assertFalse(torch.equal(tensor[1], tensor[2]))
        self.assertFalse(torch.equal(tensor[2], tensor[0]))

    def test_async_resize_retains_decode_intermediate(self) -> None:
        """An asynchronous resize keeps its decoded source alive until completion."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.jpg"
        sample = get_sample(cmd)
        with open(sample.path, "rb") as file:
            data = memoryview(file.read())

        buffer = spdl.io._core._libspdl_cuda.decode_image_nvjpeg(
            data,
            device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            scale_width=160,
            scale_height=120,
            sync=False,
        )
        tensor = spdl.io.to_torch(buffer)
        torch.cuda.synchronize(DEFAULT_CUDA)

        self.assertEqual(tensor.shape, torch.Size([3, 120, 160]))
        self.assertFalse(torch.equal(tensor[0], tensor[1]))

    def test_async_batch_resize_retains_decode_intermediates(self) -> None:
        """An asynchronous batch keeps every decoded source until completion."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 2 sample_%d.jpg"
        samples = get_samples(cmd)
        data = []
        for sample in samples:
            with open(sample.path, "rb") as file:
                data.append(memoryview(file.read()))

        buffer = spdl.io._core._libspdl_cuda.decode_image_nvjpeg(
            data,
            device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            scale_width=160,
            scale_height=120,
            sync=False,
        )
        tensor = spdl.io.to_torch(buffer)
        torch.cuda.synchronize(DEFAULT_CUDA)

        self.assertEqual(tensor.shape, torch.Size([2, 3, 120, 160]))
        self.assertFalse(torch.equal(tensor[0], tensor[1]))

    def test_rejects_partially_specified_resize_dimensions(self) -> None:
        """Resize dimensions must be provided together when either is set."""
        sources: dict[str, bytes | list[bytes]] = {
            "single": b"invalid JPEG data",
            "batch": [b"invalid JPEG data"],
        }
        dimensions = {
            "width_only": (160, -1),
            "height_only": (-1, 120),
        }

        for source_type, source in sources.items():
            for dimension_type, (scale_width, scale_height) in dimensions.items():
                with self.subTest(
                    source_type=source_type,
                    dimension_type=dimension_type,
                ):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "`scale_width` and `scale_height` must both be positive",
                    ):
                        spdl.io.decode_image_nvjpeg(
                            source,
                            device_config=spdl.io.cuda_config(
                                device_index=DEFAULT_CUDA
                            ),
                            scale_width=scale_width,
                            scale_height=scale_height,
                        )

    def test_batch_requires_explicit_resize_dimensions(self) -> None:
        """Batch decoding rejects its unsupported no-resize configuration."""
        with self.assertRaisesRegex(
            RuntimeError,
            "Both `scale_width` and `scale_height` must be specified",
        ):
            spdl.io.decode_image_nvjpeg(
                [b"invalid JPEG data"],
                device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            )

    def test_batch_is_correct_when_stream_is_busy(self) -> None:
        """When the stream has pending work, `nvjpegDecode` returns before the
        image is decoded. The batch must still give the same images as
        single-image decoding."""
        data = [
            _encode_progressive_jpeg(
                np.random.default_rng(seed)
                .integers(0, 256, (150, 200, 3))
                .astype(np.uint8)
            )
            for seed in range(8)
        ]
        reference = torch.stack(
            [
                spdl.io.to_torch(
                    spdl.io.decode_image_nvjpeg(
                        d,
                        device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
                        scale_width=100,
                        scale_height=75,
                    )
                )
                for d in data
            ]
        )
        stream = torch.cuda.Stream(device=DEFAULT_CUDA)
        device_config = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA, stream=stream.cuda_stream
        )

        for _ in range(5):
            with torch.cuda.stream(stream):
                # Keep the stream busy, so that the decoding work waits.
                torch.cuda._sleep(20_000_000)
            batch = spdl.io.decode_image_nvjpeg(
                data,
                device_config=device_config,
                scale_width=100,
                scale_height=75,
            )
            torch.testing.assert_close(spdl.io.to_torch(batch), reference)
