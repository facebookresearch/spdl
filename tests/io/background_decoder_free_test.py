# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoders are freed on background threads of the library.

The library reads ``SPDL_FREE_DECODERS_IN_BACKGROUND`` once per process, so
the reference run that frees decoders on the calling thread
(``SPDL_FREE_DECODERS_IN_BACKGROUND=0``) is in a subprocess.
"""

import multiprocessing
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import spdl.io
from numpy.typing import NDArray

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_ENV = "SPDL_FREE_DECODERS_IN_BACKGROUND"
_THREAD_NAME = "spdl_ctx_free"
_SRC = "-f lavfi -i testsrc2=s=320x240:r=30 -frames:v 90"
_CMDS = {
    "h264": f"{FFMPEG_CLI} -hide_banner -y {_SRC} -c:v libx264 -bf 3 -g 30 sample.mp4",
    "hevc": f"{FFMPEG_CLI} -hide_banner -y {_SRC} -c:v libx265 "
    "-x265-params log-level=error -g 30 sample.mp4",
}
_INDICES = [3, 17, 40, 41, 75]


def _decode(src: str, threads: int, indices: list[int] | None) -> NDArray[np.uint8]:
    packets = spdl.io.demux_video(src)
    cfg = spdl.io.decode_config(decoder_options={"threads": str(threads)})
    if indices is None:
        frames = spdl.io.decode_packets(packets, decode_config=cfg)
    else:
        frames = spdl.io.sample_decode_video(
            packets, sampling_config=indices, decode_config=cfg
        )
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _jobs(paths: dict[str, str]) -> list[tuple[str, int, list[int] | None]]:
    return [
        (paths[name], threads, indices)
        for name in sorted(paths)
        for threads in (1, 4, 16)
        for indices in (None, _INDICES)
    ]


def _thread_name(task: Path) -> str:
    try:
        return (task / "comm").read_text().strip()
    except (FileNotFoundError, ProcessLookupError):  # The thread ended.
        return ""


def _count_threads() -> int:
    """The threads of this process that free decoders (Linux only)."""
    return sum(
        _thread_name(task) == _THREAD_NAME for task in Path("/proc/self/task").iterdir()
    )


def _decode_on_calling_thread(
    paths: dict[str, str],
    queue: "multiprocessing.Queue[tuple[list[NDArray[np.uint8]], int]]",
) -> None:
    os.environ[_ENV] = "0"
    frames = [_decode(*job) for job in _jobs(paths)]
    queue.put((frames, _count_threads()))


@unittest.skipUnless(sys.platform == "linux", "Thread names need /proc.")
class BackgroundDecoderFreeTest(unittest.TestCase):
    samples: dict[str, SrcInfo]
    paths: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = {k: get_sample(cmd) for k, cmd in _CMDS.items()}
        cls.paths = {k: s.path for k, s in cls.samples.items()}

    def test_same_frames_as_freeing_on_the_calling_thread(self) -> None:
        """Frames are the same as when the calling thread frees the decoders."""
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
        ctx = multiprocessing.get_context("spawn")
        queue: multiprocessing.Queue[tuple[list[NDArray[np.uint8]], int]] = ctx.Queue()
        proc = ctx.Process(target=_decode_on_calling_thread, args=(self.paths, queue))
        proc.start()
        ref, num_threads_ref = queue.get(timeout=120)
        proc.join(timeout=60)

        hyp = [_decode(*job) for job in _jobs(self.paths)]

        self.assertEqual(proc.exitcode, 0)
        self.assertEqual(num_threads_ref, 0)
        self.assertEqual(_count_threads(), 2)
        for h, r in zip(hyp, ref, strict=True):
            np.testing.assert_array_equal(h, r, strict=True)

    def test_concurrent_callers(self) -> None:
        """16 concurrent callers get the same frames, and the threads stay bounded."""
        jobs = _jobs(self.paths)
        expected = [_decode(*job) for job in jobs]

        with ThreadPoolExecutor(16) as executor:
            got = list(executor.map(lambda job: _decode(*job), jobs * 4))

        for frames, ref in zip(got, expected * 4, strict=True):
            np.testing.assert_array_equal(frames, ref, strict=True)
        self.assertLessEqual(_count_threads(), 2)
