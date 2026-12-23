#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.metadata
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import spdl.io
import spdl.io.utils


def check_cuda() -> None:
    print("Checking that SPDL is built with CUDA", flush=True)
    assert spdl.io.utils.built_with_cuda()


def check_nvdec() -> None:
    print("Checking that SPDL is built with NVDEC", flush=True)
    assert spdl.io.utils.built_with_nvcodec()


def check_nvjpeg() -> None:
    print("Checking that SPDL is built with NVJPEG", flush=True)
    assert spdl.io.utils.built_with_nvjpeg()


def check_nvjpeg_static() -> None:
    print("Checking that nvJPEG decoding works without libnvjpeg", flush=True)
    packages = [
        d.metadata["Name"]
        for d in importlib.metadata.distributions()
        if (d.metadata["Name"] or "").lower().startswith("nvidia-nvjpeg")
    ]
    assert not packages, f"nvJPEG packages are installed: {packages}"

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.jpg"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi"]
            + ["-i", "testsrc=size=64x48", "-frames:v", "1", str(path)],
            check=True,
        )
        data = path.read_bytes()
    buffer = spdl.io.decode_image_nvjpeg(
        data, device_config=spdl.io.cuda_config(device_index=0)
    )
    shape = list(spdl.io.to_torch(buffer).shape)
    assert shape == [3, 48, 64], shape

    with open("/proc/self/maps") as f:
        loaded = {line.split()[-1] for line in f if "libnvjpeg" in line}
    assert not loaded, f"libnvjpeg is loaded: {loaded}"


def check_rocm() -> None:
    print("Checking that SPDL is built with ROCm", flush=True)
    assert spdl.io.utils.built_with_rocm()


def main():
    logging.basicConfig(level=logging.DEBUG)

    check_cuda()
    if "nvdec" in sys.argv:
        check_nvdec()
    if "nvjpeg" in sys.argv:
        check_nvjpeg()
    if "nvjpeg-static" in sys.argv:
        check_nvjpeg_static()
    if "rocm" in sys.argv:
        check_rocm()


if __name__ == "__main__":
    main()
