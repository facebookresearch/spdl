# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import io
import threading
import unittest
from typing import Any

import numpy as np
import spdl.io
import spdl.io.utils
import torch
from parameterized import parameterized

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


def _encode_jpeg(
    width: int, height: int, seed: int, progressive: bool = False
) -> bytes:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    gradient = np.stack([x * 255 // width, y * 255 // height, (x + y) % 256], axis=-1)
    noise = rng.integers(0, 40, (height, width, 3))
    image = _import_pil_image().fromarray(
        (gradient + noise).clip(0, 255).astype(np.uint8)
    )
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, progressive=progressive)
    return buffer.getvalue()


def _images(
    num: int, width: int = 200, height: int = 150, seed: int = 0
) -> list[bytes]:
    return [_encode_jpeg(width, height, seed=seed + i) for i in range(num)]


def _caching_config(stream: torch.cuda.Stream | None = None) -> spdl.io.CUDAConfig:
    return spdl.io.cuda_config(
        device_index=DEFAULT_CUDA,
        **({} if stream is None else {"stream": stream.cuda_stream}),
        allocator=(
            torch.cuda.caching_allocator_alloc,
            torch.cuda.caching_allocator_delete,
        ),
    )


def _reference(data: list[bytes], **kwargs: int) -> torch.Tensor:
    """The output of the wrapper of the current API."""
    width, height = kwargs.get("scale_width"), kwargs.get("scale_height")
    return spdl.io.to_torch(
        spdl.io.load_image_batch_nvjpeg(
            data,
            device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            width=width,
            height=height,
        )
    ).clone()


class TestCudaJpegDecoders(unittest.TestCase):
    @parameterized.expand([("no_resize", -1, -1), ("resize", 96, 64)])
    def test_decode_matches_wrapper(self, _: str, width: int, height: int) -> None:
        """`decode` gives the same output as `load_image_batch_nvjpeg`."""
        data = _images(8)
        reference = (
            _reference(data, scale_width=width, scale_height=height)
            if width > 0
            else _reference(data)
        )

        with spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        ) as decoders:
            output = spdl.io.to_torch(
                decoders.decode(data, scale_width=width, scale_height=height)
            )

            self.assertTrue(torch.equal(output, reference))

    def test_decode_image_matches_wrapper(self) -> None:
        """`decode_image` gives the same output as `decode_image_nvjpeg`."""
        data = _encode_jpeg(200, 150, seed=0)
        cfg = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        reference = spdl.io.to_torch(
            spdl.io.decode_image_nvjpeg(
                data, device_config=cfg, scale_width=96, scale_height=64
            )
        ).clone()

        with spdl.io.cuda_jpeg_decoders(cfg) as decoders:
            output = spdl.io.to_torch(
                decoders.decode_image(data, scale_width=96, scale_height=64)
            )

            self.assertTrue(torch.equal(output, reference))

    def test_concurrent_threads(self) -> None:
        """Threads that call one object at the same time get correct outputs,
        and the pool has at most one state for each thread."""
        batches = [_images(4, seed=10 * i) for i in range(4)]
        references = [_reference(b, scale_width=96, scale_height=64) for b in batches]
        num_threads = 8
        mismatches: list[int] = []
        errors: list[BaseException] = []

        decoders = spdl.io.cuda_jpeg_decoders(_caching_config())

        def work(slot: int) -> None:
            try:
                for i in range(10):
                    k = (slot + i) % len(batches)
                    out = decoders.decode(batches[k], scale_width=96, scale_height=64)
                    if not torch.equal(spdl.io.to_torch(out), references[k]):
                        mismatches.append(k)
            except BaseException as e:  # noqa: B036
                errors.append(e)

        threads = [threading.Thread(target=work, args=(s,)) for s in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(mismatches, [])
        self.assertGreaterEqual(decoders.num_states, 1)
        self.assertLessEqual(decoders.num_states, num_threads)
        decoders.shutdown()

    def test_new_thread_per_call_reuses_state(self) -> None:
        """A new thread for each call uses the state of the earlier calls."""
        data = _images(4)
        reference = _reference(data)
        decoders = spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        )
        outputs: list[torch.Tensor] = []

        def work() -> None:
            outputs.append(spdl.io.to_torch(decoders.decode(data)).clone())

        for _ in range(5):
            t = threading.Thread(target=work)
            t.start()
            t.join()

        self.assertEqual(decoders.num_states, 1)
        for output in outputs:
            self.assertTrue(torch.equal(output, reference))
        decoders.shutdown()

    def test_max_states_makes_calls_wait(self) -> None:
        """With `max_states=1`, two threads share one state and both
        complete."""
        data = _images(4)
        reference = _reference(data)
        decoders = spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA), max_states=1
        )
        outputs: list[torch.Tensor] = []

        def work() -> None:
            for _ in range(5):
                outputs.append(spdl.io.to_torch(decoders.decode(data)).clone())

        threads = [threading.Thread(target=work) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(decoders.num_states, 1)
        self.assertEqual(len(outputs), 10)
        for output in outputs:
            self.assertTrue(torch.equal(output, reference))
        decoders.shutdown()

    def test_decode_buffer_grows_in_steps(self) -> None:
        """The decode buffer grows to the largest batch, in steps of 2 MiB,
        and is kept."""
        small, large = _images(2), _images(16, width=640, height=480)
        decoders = spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        )

        decoders.decode(small, scale_width=96, scale_height=64)
        after_small = decoders.decode_buffer_bytes
        decoders.decode(large, scale_width=96, scale_height=64)
        after_large = decoders.decode_buffer_bytes
        decoders.decode(small, scale_width=96, scale_height=64)

        self.assertEqual(after_small, 2 * 1024 * 1024)
        self.assertEqual(after_large % (2 * 1024 * 1024), 0)
        self.assertGreaterEqual(after_large, 16 * 640 * 480 * 3)
        self.assertEqual(decoders.decode_buffer_bytes, after_large)
        decoders.shutdown()
        self.assertEqual(decoders.decode_buffer_bytes, 0)

    def test_decode_buffer_cap_uses_temporary_allocation(self) -> None:
        """A batch above the cap uses a temporary allocation."""
        data = _images(4)
        reference = _reference(data, scale_width=96, scale_height=64)
        decoders = spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA), decode_buffer_bytes=1
        )

        output = decoders.decode(data, scale_width=96, scale_height=64)

        self.assertTrue(torch.equal(spdl.io.to_torch(output), reference))
        self.assertEqual(decoders.decode_buffer_bytes, 0)
        decoders.shutdown()

    def test_max_batch_size_splits_batch(self) -> None:
        """A batch longer than `max_batch_size` gives the same output."""
        data = _images(8)
        reference = _reference(data)

        with spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA), max_batch_size=3
        ) as decoders:
            output = spdl.io.to_torch(decoders.decode(data))

            self.assertTrue(torch.equal(output, reference))

    def test_progressive_images(self) -> None:
        """Images that the batched decoder does not support are decoded."""
        data = [
            _encode_jpeg(200, 150, seed=i, progressive=i % 2 == 0) for i in range(4)
        ]
        reference = _reference(data)

        with spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        ) as decoders:
            output = spdl.io.to_torch(decoders.decode(data))

            self.assertTrue(torch.equal(output, reference))

    def test_outputs_come_from_the_allocator(self) -> None:
        """After warm-up, each call allocates only its output with the allocator
        of the config. The decode buffer does not use it."""
        data = _images(4)
        calls: list[int] = []

        def alloc(size: int, device: int, stream: int) -> int:
            calls.append(size)
            return torch.cuda.caching_allocator_alloc(size, device, stream)

        cfg = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA,
            allocator=(alloc, torch.cuda.caching_allocator_delete),
        )
        decoders = spdl.io.cuda_jpeg_decoders(cfg)
        decoders.decode(data, scale_width=96, scale_height=64)
        calls.clear()

        decoders.decode(data, scale_width=96, scale_height=64)

        self.assertEqual(calls, [4 * 3 * 64 * 96])
        decoders.shutdown()

    def test_shutdown(self) -> None:
        """`shutdown` can be called two times. Later calls raise."""
        decoders = spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        )
        decoders.decode(_images(2))

        decoders.shutdown()
        decoders.shutdown()

        self.assertEqual(decoders.num_states, 0)
        with self.assertRaisesRegex(RuntimeError, "shut down"):
            decoders.decode(_images(2))

    def test_unknown_backend(self) -> None:
        """An unknown backend causes an error."""
        decoders = spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA), backend="foo"
        )
        with self.assertRaisesRegex(RuntimeError, "Unexpected backend"):
            decoders.decode(_images(1))

    def test_single_backend(self) -> None:
        """The "single" backend decodes the images one by one."""
        data = _images(4)
        reference = _reference(data)

        with spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA), backend="single"
        ) as decoders:
            output = spdl.io.to_torch(decoders.decode(data))

            self.assertEqual(decoders.backend, "single")
            self.assertEqual(output.shape, reference.shape)
            diff = (output.int() - reference.int()).abs()
            self.assertLessEqual(diff.max().item(), 8)

    @unittest.skipIf(torch.cuda.device_count() < 2, "Needs two GPUs.")
    def test_other_device_config_raises(self) -> None:
        """A config for another device raises `ValueError`."""
        decoders = spdl.io.cuda_jpeg_decoders(
            spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        )
        with self.assertRaises(ValueError):
            decoders.decode(
                _images(1), device_config=spdl.io.cuda_config(device_index=1)
            )


class TestCudaJpegDecodersStreams(unittest.TestCase):
    """A consumer on another stream protects the output before it is freed."""

    def _consume_and_free(self, protect: str) -> tuple[torch.Tensor, torch.Tensor]:
        x = _images(8, width=640, height=480, seed=0)
        y = _images(8, width=640, height=480, seed=100)
        reference_x = _reference(x)
        stream_a = torch.cuda.Stream(device=DEFAULT_CUDA)
        stream_b = torch.cuda.Stream(device=DEFAULT_CUDA)
        decoders = spdl.io.cuda_jpeg_decoders(_caching_config(stream_a))
        torch.cuda.synchronize(DEFAULT_CUDA)

        buffer = decoders.decode(x)
        tensor = spdl.io.to_torch(buffer)
        stream_b.wait_stream(stream_a)
        with torch.cuda.stream(stream_b):
            torch.cuda._sleep(200_000_000)
            copy = tensor.clone()
        if protect == "wait_stream":
            stream_a.wait_stream(stream_b)
        elif protect == "synchronize":
            stream_b.synchronize()
        del tensor, buffer
        decoders.decode(y)
        torch.cuda.synchronize(DEFAULT_CUDA)
        decoders.shutdown()
        return copy, reference_x

    def test_decoder_stream_waits_for_consumer(self) -> None:
        copy, reference = self._consume_and_free("wait_stream")
        self.assertTrue(torch.equal(copy, reference))

    def test_host_waits_for_consumer(self) -> None:
        copy, reference = self._consume_and_free("synchronize")
        self.assertTrue(torch.equal(copy, reference))

    def test_async_on_same_stream(self) -> None:
        """With `sync=False`, a consumer on the same stream reads the output."""
        data = _images(4)
        reference = _reference(data, scale_width=96, scale_height=64)
        stream = torch.cuda.Stream(device=DEFAULT_CUDA)
        decoders = spdl.io.cuda_jpeg_decoders(_caching_config(stream))

        buffer = decoders.decode(data, scale_width=96, scale_height=64, sync=False)
        with torch.cuda.stream(stream):
            copy = spdl.io.to_torch(buffer).clone()
        stream.synchronize()

        self.assertTrue(torch.equal(copy, reference))
        decoders.shutdown()

    def test_async_on_two_streams_in_turn(self) -> None:
        """With `sync=False` on two streams in turn, the decode buffer of the
        state is reused only after the earlier resize."""
        batches = [_images(4, seed=10 * i) for i in range(6)]
        references = [_reference(b, scale_width=96, scale_height=64) for b in batches]
        streams = [torch.cuda.Stream(device=DEFAULT_CUDA) for _ in range(2)]
        configs = [_caching_config(s) for s in streams]
        decoders = spdl.io.cuda_jpeg_decoders(configs[0], max_states=1)

        outputs = [
            decoders.decode(
                b,
                scale_width=96,
                scale_height=64,
                device_config=configs[i % 2],
                sync=False,
            )
            for i, b in enumerate(batches)
        ]
        torch.cuda.synchronize(DEFAULT_CUDA)

        for output, reference in zip(outputs, references, strict=True):
            self.assertTrue(torch.equal(spdl.io.to_torch(output), reference))
        decoders.shutdown()
