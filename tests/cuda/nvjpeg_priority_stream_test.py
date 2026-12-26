# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import importlib
import io
import multiprocessing
import os
import unittest

import numpy as np
import spdl.io
import spdl.io.utils
import torch

if not spdl.io.utils.built_with_nvjpeg():
    raise unittest.SkipTest("SPDL is not compiled with NVJPEG support")

_ENV = "SPDL_NVJPEG_HIGH_PRIORITY_STREAM"


def _encode(seed: int) -> bytes:
    pil_image = importlib.import_module("PIL.Image")
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, (144, 320, 3)).astype(np.uint8)
    buffer = io.BytesIO()
    pil_image.fromarray(array).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _decode_in_process(env: str | None) -> tuple[str, list[bool]] | None:
    """Decode a batch with the hardware engines on a new stream.

    Return the SHA-256 of the output, and for each kernel of nvJPEG whether
    it ran on the stream of the call. `None` if the GPU has no hardware
    engines.
    """
    from torch.profiler import profile, ProfilerActivity

    if env is not None:
        os.environ[_ENV] = env
    stream = torch.cuda.Stream()
    cfg = spdl.io.cuda_config(device_index=0, stream=stream.cuda_stream)
    decoders = spdl.io.cuda_jpeg_decoders(cfg, max_batch_size=64)
    if not decoders.has_hardware:
        return None
    data = [_encode(i) for i in range(32)]
    decoders.decode(data)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        with torch.cuda.stream(stream):
            # A kernel on the stream of the call, to find its ID in the trace.
            torch.zeros(1, device="cuda").add_(1)
        output = spdl.io.to_torch(decoders.decode(data))
        stream.synchronize()
    events = [
        e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    marker = next(e for e in events if "nvjpeg" not in e.name)
    on_call_stream = [
        getattr(e, "device_resource_id", None) == marker.device_resource_id
        for e in events
        if "nvjpeg" in e.name
    ]
    digest = hashlib.sha256(output.cpu().numpy().tobytes()).hexdigest()
    return digest, on_call_stream


def _run(env: str | None) -> tuple[str, list[bool]] | None:
    # A new process, because the variable is read once for each process.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(_decode_in_process, (env,))


class NvjpegPriorityStreamTest(unittest.TestCase):
    def test_switch_keeps_the_output_and_uses_the_stream_of_the_call(self) -> None:
        """With the switch off, nvJPEG's kernels run on the stream of the call,
        and the output is the same."""
        try:
            importlib.import_module("PIL.Image")
        except ImportError:
            self.skipTest("Pillow is not installed.")
        default = _run(None)
        if default is None:
            self.skipTest("The GPU has no hardware JPEG decoders.")
        switched = _run("0")
        if switched is None:
            self.fail("The GPU has no hardware JPEG decoders in a new process.")

        self.assertEqual(default[0], switched[0])
        if not switched[1] or not all(switched[1]):
            # On some GPUs (for example, H100), nvJPEG runs its kernels on
            # its own streams, so the stream of the decode is not visible.
            self.skipTest("nvJPEG does not run its kernels on the given stream.")
        self.assertFalse(any(default[1]))
