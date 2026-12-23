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
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, get_samples

DEFAULT_CUDA = 0


if not spdl.io.utils.built_with_nvjpeg():
    raise unittest.SkipTest("SPDL is not compiled with NVJPEG support")

# The batched decoder and the single-image decoder can use different
# implementations (the hardware decoder, or GPU-assisted Huffman decoding), so
# the pixel values can differ by a small amount.
MAX_ABS_DIFF = 8
MEAN_ABS_DIFF = 0.5

# The GPU resize (area interpolation to downscale, linear interpolation to
# upscale) and the CPU resize (bicubic) use different filters.
# On these images, the difference is at most 15, and 1.5 on average (A100).
RESIZE_MAX_ABS_DIFF = 32
RESIZE_MEAN_ABS_DIFF = 2.5


def _import_pil_image() -> Any:
    """Import `PIL.Image`. Skip the test if Pillow is not installed, because
    Pillow is an optional test dependency."""
    try:
        return importlib.import_module("PIL.Image")
    except ImportError:
        raise unittest.SkipTest("Pillow is not installed.") from None


def _encode_jpeg(
    width: int,
    height: int,
    *,
    seed: int = 0,
    grayscale: bool = False,
    subsampling: int = 2,
    progressive: bool = False,
) -> bytes:
    """Encode a gradient image with noise. `subsampling` is PIL's value:
    0 for 4:4:4, 1 for 4:2:2 and 2 for 4:2:0."""
    pil_image = _import_pil_image()
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    gradient = np.stack(
        [x * 255 // width, y * 255 // height, (x + y) * 127 // (width + height)],
        axis=-1,
    )
    noise = rng.integers(0, 40, (height, width, 3))
    image = pil_image.fromarray((gradient + noise).clip(0, 255).astype(np.uint8))
    options: dict[str, object] = {"quality": 90, "progressive": progressive}
    if grayscale:
        image = image.convert("L")
    else:
        options["subsampling"] = subsampling
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", **options)
    return buffer.getvalue()


def _encode_progressive_jpeg(array: np.ndarray) -> bytes:
    """Encode the image as a progressive JPEG."""
    pil_image = _import_pil_image()
    buffer = io.BytesIO()
    pil_image.fromarray(array).save(buffer, format="JPEG", progressive=True)
    return buffer.getvalue()


def _mixed_images() -> list[bytes]:
    """Images with different sizes, subsampling and encoding."""
    return [
        _encode_jpeg(320, 240, seed=0),
        _encode_jpeg(250, 190, seed=1, subsampling=0),
        _encode_jpeg(201, 151, seed=2, subsampling=1),
        _encode_jpeg(160, 120, seed=3, grayscale=True),
        _encode_jpeg(300, 200, seed=4, progressive=True),
    ]


def _decode_batch(
    data: list[bytes],
    *,
    scale_width: int = -1,
    scale_height: int = -1,
    pix_fmt: str = "rgb",
    backend: str | None = None,
) -> torch.Tensor:
    buffer = spdl.io.lib._libspdl_nvjpeg.decode_image_nvjpeg(
        [memoryview(d) for d in data],
        device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
        scale_width=scale_width,
        scale_height=scale_height,
        pix_fmt=pix_fmt,
        backend=backend,
    )
    return spdl.io.to_torch(buffer)


def _decode_each(
    data: list[bytes],
    *,
    scale_width: int = -1,
    scale_height: int = -1,
    pix_fmt: str = "rgb",
) -> torch.Tensor:
    return torch.stack(
        [
            spdl.io.to_torch(
                spdl.io.decode_image_nvjpeg(
                    d,
                    device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
                    scale_width=scale_width,
                    scale_height=scale_height,
                    pix_fmt=pix_fmt,
                )
            )
            for d in data
        ]
    )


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

    @parameterized.expand(
        [
            ("downscale", (456, 256), (224, 224)),
            ("downscale_large", (1280, 720), (224, 224)),
            ("upscale", (224, 224), (456, 456)),
        ]
    )
    def test_resize_matches_cpu(
        self, _: str, src_size: tuple[int, int], dst_size: tuple[int, int]
    ) -> None:
        """The resized images are close to the ones of the CPU resize."""
        data = _encode_jpeg(*src_size)
        width, height = dst_size
        filter_desc = spdl.io.get_video_filter_desc(
            scale_width=width, scale_height=height, scale_mode=None, pix_fmt="rgb24"
        )
        cpu = spdl.io.to_numpy(spdl.io.load_image(data, filter_desc=filter_desc))
        expected = torch.from_numpy(cpu).int()

        planar = _decode_each([data], scale_width=width, scale_height=height)
        interleaved = _decode_batch(
            [data, data], scale_width=width, scale_height=height, pix_fmt="rgb24"
        )

        for output in [planar[0].permute(1, 2, 0), interleaved[1]]:
            diff = (output.cpu().int() - expected).abs()
            self.assertLessEqual(diff.max().item(), RESIZE_MAX_ABS_DIFF)
            self.assertLessEqual(diff.float().mean().item(), RESIZE_MEAN_ABS_DIFF)

    def test_async_resize_retains_decode_intermediate(self) -> None:
        """An asynchronous resize keeps its decoded source alive until completion."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.jpg"
        sample = get_sample(cmd)
        with open(sample.path, "rb") as file:
            data = memoryview(file.read())

        buffer = spdl.io._core._libspdl_nvjpeg.decode_image_nvjpeg(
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

        buffer = spdl.io._core._libspdl_nvjpeg.decode_image_nvjpeg(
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

    def assert_close_to_single_image_decoding(
        self, batch: torch.Tensor, reference: torch.Tensor
    ) -> None:
        self.assertEqual(batch.shape, reference.shape)
        self.assertEqual(batch.dtype, torch.uint8)
        diff = (batch.int() - reference.int()).abs().float()
        self.assertLessEqual(diff.max().item(), MAX_ABS_DIFF)
        self.assertLessEqual(diff.mean().item(), MEAN_ABS_DIFF)

    @parameterized.expand(
        [
            (backend, batch_size)
            for backend in [None, "hardware", "gpu_hybrid"]
            for batch_size in [1, 8, 64]
        ]
    )
    def test_batch_matches_single_image(
        self, backend: str | None, batch_size: int
    ) -> None:
        """Batch decoding gives the same images as single-image decoding."""
        data = [_encode_jpeg(160, 120, seed=i) for i in range(batch_size)]

        try:
            batch = _decode_batch(
                data, scale_width=96, scale_height=64, backend=backend
            )
        except RuntimeError as e:
            if "hardware JPEG decoder is not available" in str(e):
                self.skipTest(str(e))
            raise
        reference = _decode_each(data, scale_width=96, scale_height=64)

        self.assertEqual(batch.shape, torch.Size([batch_size, 3, 64, 96]))
        self.assert_close_to_single_image_decoding(batch, reference)

    @parameterized.expand([(None,), ("gpu_hybrid",)])
    def test_batch_mixed_formats(self, backend: str | None) -> None:
        """A batch with 4:2:0, 4:4:4, 4:2:2, grayscale and progressive images
        of different sizes is decoded and resized."""
        data = _mixed_images()

        batch = _decode_batch(data, scale_width=128, scale_height=96, backend=backend)
        reference = _decode_each(data, scale_width=128, scale_height=96)

        self.assert_close_to_single_image_decoding(batch, reference)
        gray = batch[3]
        self.assertTrue(torch.equal(gray[0], gray[1]))
        self.assertTrue(torch.equal(gray[1], gray[2]))

    def test_batch_progressive(self) -> None:
        """Progressive images, which the hardware decoder does not support,
        are decoded."""
        data = [_encode_jpeg(200, 150, seed=i, progressive=True) for i in range(3)]

        batch = _decode_batch(data, scale_width=100, scale_height=75)
        reference = _decode_each(data, scale_width=100, scale_height=75)

        self.assert_close_to_single_image_decoding(batch, reference)

    def test_batch_without_resize(self) -> None:
        """Images with the same size are decoded without resizing."""
        data = [_encode_jpeg(200, 150, seed=i) for i in range(4)]
        data.append(_encode_jpeg(200, 150, seed=4, progressive=True))

        batch = _decode_batch(data)
        reference = _decode_each(data)

        self.assertEqual(batch.shape, torch.Size([5, 3, 150, 200]))
        self.assert_close_to_single_image_decoding(batch, reference)

    def test_batch_without_resize_interleaved(self) -> None:
        """The interleaved pixel format gives the shape [N, H, W, C]."""
        data = [_encode_jpeg(200, 150, seed=i) for i in range(2)]

        batch = _decode_batch(data, pix_fmt="rgb24")
        reference = _decode_each(data, pix_fmt="rgb24")

        self.assertEqual(batch.shape, torch.Size([2, 150, 200, 3]))
        self.assert_close_to_single_image_decoding(batch, reference)

    def test_batch_without_resize_rejects_different_sizes(self) -> None:
        """Without resizing, images with different sizes cause an error."""
        data = [_encode_jpeg(200, 150), _encode_jpeg(160, 120)]

        with self.assertRaisesRegex(
            RuntimeError,
            "must have the same size. The image at index 1 is 160x120",
        ):
            spdl.io.decode_image_nvjpeg(
                data,
                device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            )

    def test_load_image_batch_without_size(self) -> None:
        """`load_image_batch_nvjpeg` does not resize without width and height."""
        data = [_encode_jpeg(200, 150, seed=i) for i in range(2)]

        buffer = spdl.io.load_image_batch_nvjpeg(
            data,
            device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
        )

        self.assertEqual(spdl.io.to_torch(buffer).shape, torch.Size([2, 3, 150, 200]))

    def test_batch_corrupt_image(self) -> None:
        """A corrupt image causes an error that gives its index. Then, the
        next batch is decoded."""
        data = [_encode_jpeg(160, 120, seed=i) for i in range(3)]
        corrupt = [data[0], randbytes(2096), data[1]]

        with self.assertRaisesRegex(RuntimeError, "image at index 1"):
            _decode_batch(corrupt, scale_width=80, scale_height=60)

        batch = _decode_batch(data, scale_width=80, scale_height=60)
        reference = _decode_each(data, scale_width=80, scale_height=60)
        self.assert_close_to_single_image_decoding(batch, reference)

    def test_batch_rejects_unknown_backend(self) -> None:
        """An unknown backend causes an error."""
        with self.assertRaisesRegex(RuntimeError, "Unexpected backend"):
            _decode_batch([_encode_jpeg(160, 120)], backend="foo")

    def test_batch_waits_for_queued_work_on_stream(self) -> None:
        """The batched decoder does not write the output before the work that
        is already queued on the stream runs."""
        data = [_encode_jpeg(456, 256, seed=i) for i in range(16)]
        reference = _decode_each(data)
        stream = torch.cuda.Stream(device=DEFAULT_CUDA)
        device_config = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA,
            stream=stream.cuda_stream,
            allocator=(
                torch.cuda.caching_allocator_alloc,
                torch.cuda.caching_allocator_delete,
            ),
        )

        for _ in range(10):
            with torch.cuda.stream(stream):
                # Queue a late write to a block, then free the block. The
                # allocator can give the same block to the next output.
                block = torch.empty(
                    reference.numel(), dtype=torch.uint8, device=reference.device
                )
                torch.cuda._sleep(50_000_000)
                block.fill_(7)
                del block
            batch = spdl.io.decode_image_nvjpeg(data, device_config=device_config)
            torch.cuda.synchronize(DEFAULT_CUDA)
            self.assert_close_to_single_image_decoding(
                spdl.io.to_torch(batch), reference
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

    def test_batch_resize_to_same_size_decodes_directly(self) -> None:
        """Resizing to the source size gives the same pixels as no resizing."""
        data = [_encode_jpeg(200, 150, seed=i) for i in range(4)]

        resized = _decode_batch(data, scale_width=200, scale_height=150)
        reference = _decode_batch(data)

        self.assertTrue(torch.equal(resized, reference))

    def test_batch_resize_with_some_images_at_output_size(self) -> None:
        """In a batch where only some images have the output size, every image
        is the same as single-image decoding."""
        data = [
            _encode_jpeg(200, 150, seed=0),
            _encode_jpeg(320, 240, seed=1),
            _encode_jpeg(200, 150, seed=2, progressive=True),
            _encode_jpeg(160, 120, seed=3),
        ]

        batch = _decode_batch(data, scale_width=200, scale_height=150)
        reference = _decode_each(data, scale_width=200, scale_height=150)

        self.assert_close_to_single_image_decoding(batch, reference)
        self.assertTrue(torch.equal(batch[0], _decode_batch(data[:1])[0]))

    def test_single_image_resize_to_same_size(self) -> None:
        """Resizing one image to its own size gives the decoded pixels."""
        data = _encode_jpeg(200, 150)
        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        resized = spdl.io.to_torch(
            spdl.io.decode_image_nvjpeg(
                data, device_config=device_config, scale_width=200, scale_height=150
            )
        )
        reference = spdl.io.to_torch(
            spdl.io.decode_image_nvjpeg(data, device_config=device_config)
        )

        self.assertTrue(torch.equal(resized, reference))

    @parameterized.expand([("default_allocator", False), ("torch_allocator", True)])
    def test_async_batches_reuse_intermediate_buffer(
        self, _: str, torch_allocator: bool
    ) -> None:
        """Consecutive asynchronous batches with resize, where the intermediate
        buffer must grow, give the same images as single-image decoding."""
        batches = [
            [_encode_jpeg(160, 120, seed=i) for i in range(4)],
            [_encode_jpeg(320, 240, seed=i) for i in range(8)],
            [_encode_jpeg(200, 150, seed=i) for i in range(2)],
        ]
        device_config = (
            spdl.io.cuda_config(
                device_index=DEFAULT_CUDA,
                allocator=(
                    torch.cuda.caching_allocator_alloc,
                    torch.cuda.caching_allocator_delete,
                ),
            )
            if torch_allocator
            else spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        )

        outputs = [
            spdl.io._core._libspdl_nvjpeg.decode_image_nvjpeg(
                [memoryview(d) for d in data],
                device_config=device_config,
                scale_width=96,
                scale_height=64,
                sync=False,
            )
            for data in batches
        ]
        torch.cuda.synchronize(DEFAULT_CUDA)

        for data, output in zip(batches, outputs, strict=True):
            reference = _decode_each(data, scale_width=96, scale_height=64)
            self.assert_close_to_single_image_decoding(
                spdl.io.to_torch(output), reference
            )
