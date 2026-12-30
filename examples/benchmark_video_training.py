#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""End-to-end benchmark: video model training with CPU and GPU video decoding.

Trains a video classification model with
:py:class:`torch.nn.parallel.DistributedDataParallel` (one process per GPU,
launched with ``torchrun``) on Kinetics-style clips, with one data-loading arm
per run, and measures what each arm delivers to the training loop:

.. list-table::
   :header-rows: 1

   * - arm
     - loader subprocess (CPU)
     - trainer process
   * - ``cpu``
     - read, demux, decode with FFmpeg (:py:func:`spdl.io.decode_packets`), then
       convert (BT.709 limited-range YUV to full-range RGB), resize and crop the
       selected frames in one filter graph
     - batch, host-to-device copy
   * - ``nvdec``
     - read, demux
     - :py:func:`spdl.io.decode_packets_nvdec` (NVDEC resizes and converts to
       RGB), frame selection and crop
   * - ``cuda_video_decoders``
     - read, demux to Annex B
     - one ``spdl.io.cuda_video_decoders`` per GPU (RGB output), frame selection,
       resize and crop on the GPU, on a side CUDA stream
   * - ``rocm_video_decoders``
     - read, demux to Annex B
     - as ``cuda_video_decoders``, with one ``spdl.io.rocm_video_decoders`` per AMD GPU
       (PyTorch's ROCm build)
   * - ``synthetic``
     - none
     - one random batch, reused: the model's own speed

Every arm reads the same clips in the same order, decodes the same time window
of each clip, selects the same frames, resizes and crops them to the same size,
and feeds ``float32 [B, 3, T, H, W]`` in ``[0, 1]`` to the same model with the
same seed. The loader runs as an SPDL :py:class:`~spdl.pipeline.Pipeline` split
across a subprocess (CPU stages, with
:py:func:`~spdl.pipeline.run_pipeline_in_subprocess`) and the trainer process
(GPU stages). The CPU arm's host-to-device copy runs on a side CUDA stream,
and each batch carries an event the training step waits for.

**Models and input recipes** (``--model``)

- ``videomae``: VideoMAE ViT-B/16 video classification (``transformers``
  ``VideoMAEForVideoClassification`` with the configuration of
  ``MCG-NJU/videomae-base-finetuned-kinetics``: 16 frames, tubelet 2, patch 16,
  224x224, 400 classes), randomly initialized, with PyTorch's scaled dot product
  attention. Input: VideoMAE's Kinetics fine-tuning recipe, 16 frames at stride
  4 from a random start (drawn per clip from a seeded generator), short side
  resized to 256, center crop 224, ImageNet normalization. Each sample decodes
  about 145 frames (from the key frame before the 64-frame window). AdamW
  (lr 1e-4, weight decay 0.05), BF16 autocast, batch 16 per GPU.
- ``r3d18``: R3D-18 (``torchvision``), as
  :py:mod:`spdl.examples.video_classification`: 16 frames spread over the first
  0.5 s, resized to 112x112. AdamW (lr 1e-3), BF16 autocast, batch 16 per GPU.

**Results**

These results were measured with SPDL 0.10.0 on one host with 8 NVIDIA H100
GPUs, with Python 3.14 and the free-threaded Python 3.14t (the two Python
builds used the same packages; ``sys._is_gil_enabled()`` was ``False`` on
Python 3.14t for both models). Kinetics-400 clips (H.264, up to 720p) on local
disk, 600 measured steps after 100 warmup steps per run, arms alternating
within a job, mean and standard deviation (SD) over 2 runs. ``% of
model-only`` is the throughput as a fraction of the ``synthetic`` arm's. A
model that is the bottleneck cannot show a gain from any loader.

VideoMAE ViT-B/16:

.. code-block:: text

   arm                                Python   samples/s   SD   % of model-only   CPU %
   ------------------------------------------------------------------------------------
   no loader (model only)             3.14         1,519    4               100%     3.6
   no loader (model only)             3.14t        1,523    6               100%     3.6
   cpu (64 decode threads/rank)       3.14           323    0                21%    75.9
   cpu (64 decode threads/rank)       3.14t          341    1                22%    77.2
   nvdec (7 threads/rank)             3.14           470    1                31%    10.3
   nvdec (7 threads/rank)             3.14t          471    1                31%    10.5
   nvdec (28 threads/rank)            3.14           669    2                44%    26.2
   nvdec (28 threads/rank)            3.14t          652    6                43%    29.2
   cuda_video_decoders (32 threads)   3.14           701    1                46%    21.1
   cuda_video_decoders (32 threads)   3.14t          689    2                45%    20.7

``CPU %`` is the CPU time of the trainer and loader processes as a percentage
of the host's CPUs. With VideoMAE's input, data loading is the bottleneck. The
NVDEC arm with enough threads (28 per rank) is about twice as fast as the CPU
arm, at about a third of its CPU. With ``cuda_video_decoders`` (32 decoding
threads per rank), training reaches 701 samples/s on Python 3.14, 46% of
model-only and 5% more than the NVDEC arm with 28 threads, at about a quarter
of the CPU arm's CPU. It is limited by the NVDEC engines and by the decoders'
interference with the training step in the same process (see below). The two
Python builds give about the same results with VideoMAE (within 6%).

R3D-18 (a light model, 0.5 s windows):

.. code-block:: text

   arm                                Python   samples/s   SD   % of model-only   CPU %
   ------------------------------------------------------------------------------------
   no loader (model only)             3.14         3,601    1               100%     3.6
   no loader (model only)             3.14t        3,611    2               100%     3.6
   cpu (default threads)              3.14         1,409   13                39%    46.1
   cpu (default threads)              3.14t        1,687    9                47%    56.7
   nvdec (14 threads/rank)            3.14         1,671   17                46%     9.3
   nvdec (14 threads/rank)            3.14t        1,805   13                50%     9.5
   cuda_video_decoders (32 threads)   3.14         2,075    6                58%    10.9
   cuda_video_decoders (32 threads)   3.14t        2,491    1                69%    11.2

With R3D-18, ``cuda_video_decoders`` reaches 2,075 samples/s on Python 3.14,
58% of model-only and 47% more than the CPU arm. On Python 3.14t, the CPU arm
and ``cuda_video_decoders`` are about 20% faster than on Python 3.14 (1,687 and
2,491 samples/s), and ``cuda_video_decoders`` reaches 69% of model-only.

The following figure shows the VideoMAE results on both Python builds.

.. image:: ../../_static/data/example_benchmark_video_training_h100.png

**Where to run** ``cuda_video_decoders``

.. note::

   The results in this section, the AMD MI300X section and the hybrid
   decoding section below were measured with SPDL 0.10.0 pre-release builds,
   not with the release.

With ``cuda_video_decoders`` in the trainer process, a training step on the H100
host takes about 175 ms even when its batch is ready, against 91 ms for the
model alone. The decoders map, convert and copy every frame of the 64-frame
window on their worker threads, and these CUDA calls, made in the trainer's
CUDA context, slow down the kernel launches of the training threads (from
about 5 us to 17-43 us on average, with stalls of up to tens of
milliseconds): the step becomes bound by kernel launches, and
``DistributedDataParallel`` makes every rank wait for the slowest one.
Dropping the decoded frames does not help, nor do fewer frames in flight or
more hardware queues (``CUDA_DEVICE_MAX_CONNECTIONS``); the same decoders in
another process on the same GPU leave the step at 105-135 ms. Two options
remove most of it:

- ``--gpu-decode-in-subprocess`` decodes and post-processes the clips in the
  loader subprocess (on the rank's GPU) and hands them to the trainer with
  CUDA IPC (:py:mod:`torch.multiprocessing`).
- ``--gpu-select-frames`` passes the sampled frame indices to the decoder,
  which then outputs only those 16 frames instead of the 64 of the window
  (``sample_decode`` of ``CudaVideoDecoders`` and ``RocmVideoDecoders``).

VideoMAE ViT-B/16, NVIDIA H100 host, ``cuda_video_decoders`` with 14 lanes (the
default) and 32 decoding threads per rank, 300 measured steps per run:

.. code-block:: text

   placement                         samples/s   % of model-only   step, data ready   CPU %
   trainer process                     567 ± 15               41%             174 ms    20.3
   trainer process, frame selection    690 ± 2                49%             115 ms    14.4
   loader subprocess                   689 ± 24               49%             150 ms    24.8
   loader subprocess, frame selection  719 ± 13               51%             141 ms    13.4

Both options, alone or together, reach about half of model-only, against 41%
in the trainer process and 24% with CPU decoding. The rest of the gap is the
hardware: at 14 lanes (the default) the NVDEC engines are about 90% busy, as
each sample decodes about 145 frames. Fewer lanes leave the engines idle (33-35%
of model-only with 7), and more lanes add conversion work on the GPU without
adding decoding (40-46% with 21-28).

**AMD MI300X**

.. note::

   **Compare arms within a host only.** The H100 and MI300X hosts differ in
   their GPUs (vendor, generation, and video decode engines: 7 NVDEC engines
   per H100, 4 per MI300X), their CPUs and their software (ROCm defaults with
   no tuning on the AMD host), and each was measured on one host. Neither
   host's model-only rate is a statement about that vendor's training
   performance.

VideoMAE ViT-B/16, one host with 8 AMD MI300X GPUs, as above, 3 runs per
arm. Each arm uses its fastest setting in the sweep below:

.. code-block:: text

   arm                                         samples/s    % of model-only   CPU %
   no loader (model only)                     1,628 ± 17              100%      4.2
   cpu (160 decode threads/rank)                775 ± 1                48%     82.9
   rocm_video_decoders (16 lanes, 64 threads)   554 ± 1                34%     18.6
   rocm_video_decoders, frame selection
     (16 lanes, 48 threads)                     636 ± 2                39%     17.2

On this host the CPU arm is the fastest. With frame selection,
``rocm_video_decoders`` reaches 82% of the CPU arm's throughput at about a fifth of
its CPU. It is limited by the four decode engines per GPU, which it keeps
busy with 16 lanes, and by sharing the GPU with training: a step with its
batch ready takes 100-125 ms, against 79 ms for the model alone.
``RocmVideoDecoders`` does not decode the pictures that it neither outputs nor
uses as references, which on these clips (H.264 with B-frames) is a large
share of the 145 frames each sample decodes.

The sweep that chose the settings ran on another MI300X host (2 runs per
setting, samples/s; lanes per GPU, decoding threads per rank). The same
setting can differ by up to 5% between the two hosts, so compare settings
within the sweep only. The CPU arm's 160 and 192 threads ran with the table.

.. code-block:: text

   cpu                                      64: 641   96: 733   128: 776
   cpu (the table's host, 3 runs)          128: 761  160: 775   192: 774
   rocm_video_decoders, frame selection
     8 lanes                                32: 578   48: 576    64: 576
     12 lanes                               32: 603   48: 603    64: 603
     16 lanes                               32: 602   48: 608    64: 608
   rocm_video_decoders
     8 / 12 / 16 lanes        (32 / 48 / 64 threads)  508 / 529 / 535

``--gpu-decode-in-subprocess`` is not supported with ``rocm_video_decoders``: the
output of :py:class:`~spdl.io.RocmVideoDecoders` must be used in the process that
decodes it.

.. image:: ../../_static/data/example_benchmark_video_training_mi300x.png

**Hybrid decoding** (``--hybrid``)

With ``cuda_video_decoders`` or ``rocm_video_decoders`` and frame selection, a
:py:meth:`~spdl.pipeline.PipelineBuilder.path_variants` stage in the loader
subprocess sends each clip either to the GPU decoders or to FFmpeg on a CPU
thread pool, which decodes only the sampled frames and the pictures they
reference (:py:func:`spdl.io.sample_decode_video`) to NV12.
With ``--hybrid dispatch`` (work-conserving), a clip goes to the GPU path while
fewer than ``--hybrid-gpu-budget`` clips are in flight on it, else to the CPU
path while fewer than ``--cpu-decode-threads`` are, else it waits for the first
free slot; the CPU share follows from the speeds of the two decoders.
``--hybrid fraction`` sends a fixed ``--cpu-decode-share`` instead. The CPU
path's frames are converted with the GPU decoders' conversion and the same
post-processing, so both paths give bit-identical clips (H.264 decoding is
exact). With ``--gpu-decode-in-subprocess`` the loader subprocess finishes the
CPU path's clips on the GPU; otherwise (``rocm_video_decoders``) it sends the NV12
frames to the trainer process, which uploads and finishes them.

With ``--gpu-decode-in-subprocess`` both decoders run in the loader
subprocess, and only finished clips cross to the trainer, as CUDA IPC handles:

.. image:: ../../_static/data/example_benchmark_video_training_hybrid_subprocess.png

Otherwise the GPU decoders run in the trainer process. The GPU path sends
encoded packets to it, the CPU path sends NV12 frames (about 5.5 MB per clip at
360p and 22 MB at 720p), and a shared counter tracks the clips in flight on
the GPU path:

.. image:: ../../_static/data/example_benchmark_video_training_hybrid_trainer.png

VideoMAE ViT-B/16, Kinetics-400 clips read from remote storage in the job's
region, 3 runs per arm in one job per host (samples/s):

.. code-block:: text

   8x H100 (model only: 1,397)
     cuda_video_decoders, frame selection, loader subprocess    830 ± 85
     cpu, 64 threads/rank, sample_decode_video                  440 ± 3
     hybrid dispatch, 24 CPU threads/rank                       932 ± 9   (38% on CPU)

   8x MI300X (model only: 1,571)
     rocm_video_decoders, frame selection (16 lanes, 48 thr.)   616 ± 10
     cpu, 160 threads/rank, sample_decode_video               1,027 ± 4
     hybrid fraction 0.7, 96 CPU threads/rank                 1,157 ± 8
     hybrid dispatch, 96 CPU threads/rank                     1,026 ± 5   (51% on CPU)

8x MI300X, the clips on local disk, 4 runs per arm in one job (model only:
1,570):

.. code-block:: text

   rocm_video_decoders, frame selection (16 lanes, 48 thr.)   601 ± 2
   cpu, 160 threads/rank, sample_decode_video               1,066 ± 3
   hybrid fraction 0.7, 96 CPU threads/rank                 1,194 ± 14
   hybrid dispatch, GPU budget 16, 96 CPU threads           1,229 ± 14  (64% on CPU)
   hybrid dispatch, GPU budget 20, 128 CPU threads          1,236 ± 15  (63% on CPU)

On H100 the training step, not the decoders, is the limit: the data wait is
under 1%, but a step with its batch ready takes 153 ms against 92 ms for the
model alone, because of the loader's GPU work on the same GPU. Decoding a part
of the clips on the CPU shortens the step to 136 ms. On MI300X ``RocmVideoDecoders``
decodes in the trainer process, and each clip it decodes costs the trainer
CPU time and step time. With the default GPU budget, dispatch keeps half of
the clips on the GPU. With a budget near the number of lanes
(``--hybrid-gpu-budget 16`` or ``20``), it settles at 63-64% on the CPU by
itself and beats the hand-tuned 0.7 split on the same host (1,236 against
1,194 samples/s), with no fraction to tune.

**Measurement scopes**

- ``samples_per_s``: training samples per second over the measured steps (all
  ranks); ``step_time_ms`` the mean step; ``data_wait_fraction`` the fraction of
  each step spent waiting for the next batch (mean over ranks, and the rank
  that waited most).
- ``sys``: sampled once per second on the host of local rank 0: GPU and NVDEC
  utilization (NVML) or GPU busy (amdgpu sysfs), GPU memory, host CPU, the
  container's CPU (cgroup ``cpu.stat``), and the CPU time and memory of the
  trainer processes and of their descendants (the loader subprocesses).
- ``stages``: SPDL pipeline statistics of every rank within the measured window
  (average task time and output queue occupancy per stage).
- ``loss``: the first steps' loss, to check that every arm trains on the same
  input.
- ``--profile`` traces 30 steps of rank 0 with :py:mod:`torch.profiler` and
  reports where the step's time goes on the GPU and on the training thread.

**Notes**

- Keep the loader subprocesses free of libraries that install a global FFmpeg
  log callback which takes the GIL (``--block-pyav`` makes PyAV unimportable;
  ``torchvision`` imports it when available). With such a callback, SPDL's
  demuxing and decoding threads queue on the GIL and stop scaling.
- Ranks launched without ``torchrun`` need ``OMP_NUM_THREADS=1``.

**Example**

.. code-block:: shell

   $ torchrun --nproc-per-node 8 benchmark_video_training.py \\
         --manifest kinetics400.csv --model videomae --arm nvdec \\
         --decode-threads 28 --output results.jsonl
   $ python benchmark_video_training_plot.py \\
         --input "H100=results.jsonl" --output plots/

The manifest is a CSV file with the columns ``path`` and ``label``, and
optionally ``fps``, ``duration_s``, ``width`` and ``height`` (otherwise probed
from the files).
"""

from __future__ import annotations

__all__ = [
    "BenchmarkConfig",
    "Clip",
    "Loader",
    "build_loader",
    "build_model",
    "crop_trace",
    "load_clips",
    "main",
    "parse_args",
    "run",
]

import argparse
import asyncio
import contextlib
import csv
import ctypes
import dataclasses
import functools
import gc
import glob
import importlib
import json
import logging
import multiprocessing
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from functools import partial
from typing import Any

import spdl.io
import spdl.pipeline
import spdl.source.utils
import torch
import torch.distributed as dist
import torch.nn.functional as F
from spdl.pipeline import PipelineBuilder
from spdl.pipeline.defs import Pipe
from spdl.source import DistributedRandomSampler
from torch.nn.parallel import DistributedDataParallel as DDP

_LG: logging.Logger = logging.getLogger(__name__)

ARMS: tuple[str, ...] = (
    "synthetic",
    "cpu",
    "nvdec",
    "cuda_video_decoders",
    "rocm_video_decoders",
)
"""The data-loading arms."""
_DECODERS_ARMS: tuple[str, ...] = ("cuda_video_decoders", "rocm_video_decoders")
"""The arms with a decoder object per GPU (``_GpuDecoders``)."""

RECIPES: dict[str, dict[str, Any]] = {
    "r3d18": {
        "num_frames": 16,
        "height": 112,
        "width": 112,
        "frame_stride": 0,
        "span_frames": 0,
        "short_side": 0,
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 0.01,
    },
    "videomae": {
        "num_frames": 16,
        "height": 224,
        "width": 224,
        "frame_stride": 4,
        "span_frames": 64,
        "short_side": 256,
        "batch_size": 16,
        "lr": 1e-4,
        "weight_decay": 0.05,
    },
}
"""Input recipe and optimizer of each model.

``frame_stride`` 0 spreads the frames evenly over the first 0.5 s; otherwise
every ``frame_stride``-th frame of a ``span_frames`` window from a random start.
``short_side`` 0 resizes to the output size; otherwise the short side is resized
to it before the center crop."""

# BT.709 limited range to full range RGB, as SPDL's NVDEC kernels. Rows: R, G,
# B; columns: Y-16, U-128, V-128.
_BT709 = (
    (1.1644, 0.0, 1.8337),
    (1.1644, -0.2181, -0.5451),
    (1.1644, 2.1606, 0.0),
)
_CPU_FILTER = (
    "{src},scale=w={w}:h={h}:flags=bilinear:in_color_matrix=bt709:in_range=tv:"
    "out_range=pc,crop=w={cw}:h={ch},format=pix_fmts=rgb24,buffersink"
)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_STEP_ANNOTATION = "benchmark_train_step"
_POST_ANNOTATION = "benchmark_decode_post"

Batch = dict[str, Any]


@dataclass(frozen=True)
class Clip:
    """Clip()

    One training sample: a video file, its label, and the part of it to use."""

    path: str
    """Path of the video file."""
    label: int
    """Class index."""
    start: float = 0.0
    """Start of the decoded time window [s]."""
    end: float = 0.5
    """End of the decoded time window [s]."""
    resize: tuple[int, int] | None = None
    """``(height, width)`` before the center crop; ``None`` resizes to the
    output size."""


@dataclass(frozen=True)
class BenchmarkConfig:
    """BenchmarkConfig()

    Configuration of one run (one arm)."""

    arm: str = "cpu"
    """One of :py:data:`ARMS`."""
    model: str = "videomae"
    """``"videomae"`` or ``"r3d18"`` (see :py:data:`RECIPES`)."""
    batch_size: int = 16
    """Per GPU."""
    num_frames: int = 16
    height: int = 224
    width: int = 224
    frame_stride: int = 4
    num_classes: int = 400
    lr: float = 1e-4
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    measure_steps: int = 600
    loss_steps: int = 300
    """The first steps whose loss is reported."""
    num_fetch_threads: int = 8
    num_demux_threads: int = 3
    num_decode_threads: int = 32
    """``cpu``: decode concurrency in the loader subprocess; GPU arms:
    concurrency of the decode stage."""
    num_lanes: int | None = None
    """``cuda_video_decoders``, ``rocm_video_decoders``: lanes (``None``: the default)."""
    frames_in_flight: int = 2
    gpu_decoder_mode: str = "thread"
    """``"thread"`` (blocking calls in a thread pool) or ``"async"``."""
    gpu_pix_fmt: str = "rgb"
    """``cuda_video_decoders``, ``rocm_video_decoders`` output: ``"rgb"`` or ``"nv12"``."""
    gpu_select_frames: bool = False
    """``cuda_video_decoders``, ``rocm_video_decoders``: pass the sampled frame indices to
    the decoder, so that it outputs only those frames (``sample_decode`` of
    ``CudaVideoDecoders`` and ``RocmVideoDecoders``)."""
    gpu_decode_in_subprocess: bool = False
    """``cuda_video_decoders``: decode and post-process in the loader subprocess (on
    the rank's GPU) instead of the trainer process; the clips are handed to the
    trainer with CUDA IPC. Not supported by ``rocm_video_decoders``, whose output
    must be used in the process that decodes it."""
    cpu_select_frames: bool = False
    """``cpu``: decode only the sampled frames and the pictures they reference
    (:py:func:`spdl.io.sample_decode_video`)."""
    hybrid: str = ""
    """``cuda_video_decoders``, ``rocm_video_decoders`` (needs ``gpu_select_frames``):
    decode part of the clips with FFmpeg on the CPU, the rest with the GPU
    decoders. ``""``: off; ``"dispatch"``: work-conserving dispatch, each clip
    goes to whichever decoder has a free slot (``hybrid_gpu_budget`` clips in
    flight on the GPU path, ``cpu_decode_threads`` on the CPU path), so both
    stay busy; ``"fraction"``: a fixed ``cpu_decode_share`` of the clips.
    With ``gpu_decode_in_subprocess``, the loader subprocess uploads and
    finishes the CPU-decoded clips (RGB); otherwise the trainer process does,
    from NV12 frames sent by the loader subprocess."""
    cpu_decode_share: float = 0.25
    """``hybrid="fraction"``: the fraction of clips decoded on the CPU."""
    cpu_decode_threads: int = 16
    """Hybrid decoding: concurrent CPU decodes per rank."""
    cpu_decode_processes: int = 0
    """``hybrid="fraction"``: ``0`` decodes on threads of the loader
    subprocess; otherwise on this many worker processes per rank
    (``cpu_decode_threads`` is then ignored)."""
    hybrid_gpu_budget: int = 0
    """``hybrid="dispatch"``: clips in flight on the GPU path before a clip goes
    to the CPU (``0``: ``num_decode_threads + num_demux_threads``, plus the
    clips in transit to the trainer process when it decodes)."""
    gpu_collate_in_subprocess: bool = False
    """With ``gpu_decode_in_subprocess``: batch the clips in the loader
    subprocess too, so that the trainer receives one tensor (one CUDA IPC
    handle) per batch instead of one per clip."""
    block_pyav: bool = True
    """Make PyAV unimportable in the trainer and loader processes."""
    train_on_synthetic: bool = False
    """Diagnostic: load batches as usual, but train on one fixed batch."""
    profile: bool = False
    """Trace 30 steps of rank 0 with the PyTorch profiler."""
    decoder_gpu_offset: int = 0
    """Diagnostic: run the GPU decoders on GPU ``(rank + offset) % n``."""
    drop_outputs: bool = False
    """Diagnostic: drop the decoded frames (no post-processing)."""
    post_only: bool = False
    """Diagnostic: post-process a synthetic decoded clip, without decoding."""
    decoder_process: bool = False
    """Diagnostic: decode in a separate process on the rank's GPU (dropping the
    frames) while the trainer trains on a fixed batch."""
    cuda_max_connections: int = 0
    """Set ``CUDA_DEVICE_MAX_CONNECTIONS`` (0: CUDA's default)."""
    report_stats_interval: float = 20.0
    fetcher: str = ""
    """Import path (``module:function``) of a function that returns the bytes
    of a clip given its manifest path, used instead of reading the file (for
    example to read the clips from a storage service)."""
    seed: int = 0
    tag: str = ""
    """Free text, reported with the results (e.g. the build)."""
    output: str = ""
    """JSON lines file the result is appended to (rank 0)."""
    log_dir: str = ""
    """Directory of the per-rank logs (default: a temporary directory)."""


# ---------------------------------------------------------------------------
# Clips
# ---------------------------------------------------------------------------


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _probe(path: str) -> dict[str, str]:
    packets = spdl.io.demux_video(path)
    codec = packets.codec
    ts = packets.get_timestamps()
    num, den = codec.frame_rate if codec is not None else (30, 1)
    return {
        "fps": str(num / den),
        "duration_s": str(max(ts) if ts else 0.0),
        "width": str(codec.width if codec is not None else 0),
        "height": str(codec.height if codec is not None else 0),
    }


def load_clips(
    manifest: str, model: str, data_dir: str = "", seed: int = 0
) -> tuple[list[Clip], int]:
    """Read a manifest and assign each clip its window and resize.

    Args:
        manifest: CSV file with the columns ``path`` and ``label``, and
            optionally ``fps``, ``duration_s``, ``width`` and ``height``
            (otherwise probed from the files).
        model: The model whose input recipe applies (:py:data:`RECIPES`).
        data_dir: Directory relative paths are resolved against (default: the
            manifest's directory).
        seed: Seed of the window starts. Every rank and every arm gets the same
            windows.

    Returns:
        The clips and the number of classes.
    """
    recipe = RECIPES[model]
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    base = data_dir or os.path.dirname(os.path.abspath(manifest))
    for r in rows:
        r["path"] = os.path.join(base, r["path"])
    missing = [
        r
        for r in rows
        if not all(r.get(k) for k in ("fps", "duration_s", "width", "height"))
    ]
    if missing and (recipe["span_frames"] or recipe["short_side"]):
        with ThreadPoolExecutor(32) as pool:
            for r, info in zip(
                missing, pool.map(_probe, [r["path"] for r in missing]), strict=True
            ):
                r.update(info)
    labels = sorted({r["label"] for r in rows})
    index = {label: i for i, label in enumerate(labels)}
    rng = random.Random(seed)
    clips = []
    for r in rows:
        start, end, resize = 0.0, 0.5, None
        if span := recipe["span_frames"]:
            length = span / (float(r["fps"]) or 30.0)
            start = rng.random() * max(float(r["duration_s"]) - length, 0.0)
            end = start + length
        if short := recipe["short_side"]:
            w, h = int(r["width"]), int(r["height"])
            scale = short / min(w, h)
            resize = (_even(h * scale), _even(w * scale))
        clips.append(Clip(r["path"], index[r["label"]], start, end, resize))
    return clips, len(labels)


# ---------------------------------------------------------------------------
# Preprocessing shared by the arms
# ---------------------------------------------------------------------------


def _frame_indices(num_decoded: int, num_frames: int, stride: int) -> list[int]:
    if stride > 0:
        return [min(i * stride, num_decoded - 1) for i in range(num_frames)]
    if num_decoded >= num_frames:
        return torch.linspace(0, num_decoded - 1, num_frames).long().tolist()
    return list(range(num_decoded)) + [num_decoded - 1] * (num_frames - num_decoded)


def _resize_size(clip: Clip, cfg: BenchmarkConfig) -> tuple[int, int]:
    return clip.resize or (cfg.height, cfg.width)


def _crop_box(clip: Clip, cfg: BenchmarkConfig) -> tuple[int, int]:
    h, w = _resize_size(clip, cfg)
    return (h - cfg.height) // 2, (w - cfg.width) // 2


def _selection(
    timestamps: Sequence[float], clip: Clip, cfg: BenchmarkConfig
) -> tuple[list[int], list[int]]:
    """With frame selection: the frames to output (``sample_decode`` indices, among the
    frames of the clip's window) and the position of each sampled frame in
    that output."""
    n = sum(clip.start <= t < clip.end for t in timestamps)
    idx = _frame_indices(max(n, 1), cfg.num_frames, cfg.frame_stride)
    unique = sorted(set(idx))
    pos = {i: p for p, i in enumerate(unique)}
    return unique, [pos[i] for i in idx]


def _select(
    frames: torch.Tensor, cfg: BenchmarkConfig, idx: list[int] | None = None
) -> torch.Tensor:
    # Stacked from views: no host-to-device copy of an index tensor, which
    # would block the calling thread.
    if idx is None:
        idx = _frame_indices(len(frames), cfg.num_frames, cfg.frame_stride)
    return torch.stack([frames[i] for i in idx])


def _finish_rgb(
    frames: torch.Tensor, cfg: BenchmarkConfig, clip: Clip, idx: list[int] | None = None
) -> torch.Tensor:
    """[T, 3, H, W] uint8 -> [3, num_frames, h, w] float in [0, 1]."""
    x = _select(frames, cfg, idx).float()
    size = _resize_size(clip, cfg)
    if x.shape[-2:] != size:
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True)
        x = x.round_().clamp_(0, 255)
    top, left = _crop_box(clip, cfg)
    x = x[..., top : top + cfg.height, left : left + cfg.width]
    return x.permute(1, 0, 2, 3).div_(255.0)


def _finish_nv12(
    frames: torch.Tensor, cfg: BenchmarkConfig, clip: Clip, idx: list[int] | None = None
) -> torch.Tensor:
    """[T, H*3/2, W] NV12 (uint8) or P016 (uint16) -> [3, num_frames, h, w]
    float in [0, 1]: resize the planes, crop, then convert (BT.709)."""
    x = _select(frames, cfg, idx)
    if x.dtype == torch.uint16:
        x = (x.to(torch.int32) >> 8).to(torch.uint8)
    t, h3, w = x.shape
    h = h3 * 2 // 3
    size = _resize_size(clip, cfg)
    top, left = _crop_box(clip, cfg)
    rows, cols = slice(top, top + cfg.height), slice(left, left + cfg.width)
    y = x[:, None, :h, :].float()
    uv = x[:, h:, :].reshape(t, h // 2, w // 2, 2).permute(0, 3, 1, 2).float()
    y = F.interpolate(y, size=size, mode="bilinear", antialias=True)[:, 0, rows, cols]
    uv = F.interpolate(uv, size=size, mode="bilinear", antialias=True)[..., rows, cols]
    y, u, v = y - 16.0, uv[:, 0] - 128.0, uv[:, 1] - 128.0
    m = _BT709
    rgb = torch.stack([m[c][0] * y + m[c][1] * u + m[c][2] * v for c in range(3)])
    return rgb.clamp_(0, 255).round_().div_(255.0)


# ---------------------------------------------------------------------------
# Loader subprocess stages (module-level functions, for pickling)
# ---------------------------------------------------------------------------


def _block_pyav() -> None:
    sys.modules["av"] = None  # type: ignore[assignment]


def _init_worker(rank: int, log_path: str, block_pyav: bool) -> None:
    torch.set_num_threads(1)
    if block_pyav:
        _block_pyav()
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [%(levelname).1s] [Rank{rank}/loader] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path)],
        force=True,
    )


@functools.cache
def _resolve(spec: str) -> Callable[[str], bytes]:
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def _fetch(
    index: int, *, clips: Sequence[Clip], fetcher: str = ""
) -> tuple[bytes, Clip]:
    clip = clips[index]
    if fetcher:
        return _resolve(fetcher)(clip.path), clip
    with open(clip.path, "rb") as f:
        return f.read(), clip


def _demux(item: tuple[bytes, Clip], *, bsf: str | None) -> tuple[Any, Clip]:
    data, clip = item
    return spdl.io.demux_video(data, timestamp=(clip.start, clip.end), bsf=bsf), clip


def _cpu_decode(
    item: tuple[bytes, Clip], *, cfg: BenchmarkConfig
) -> tuple[torch.Tensor, int]:
    data, clip = item
    packets = spdl.io.demux_video(data, timestamp=(clip.start, clip.end))
    if (codec := packets.codec) is None:
        raise ValueError(f"{clip.path}: no video stream")
    if cfg.cpu_select_frames:
        unique, idx = _selection(packets.get_timestamps(), clip, cfg)
        sampled = spdl.io.sample_decode_video(
            packets, sampling_config=unique, filter_desc=None
        )
        selected: list[Any] = [sampled[i] for i in idx]
    else:
        # A pass-through filter keeps the frames' timestamps for the time window.
        frames = spdl.io.decode_packets(packets, filter_desc="null")
        idx = _frame_indices(len(frames), cfg.num_frames, cfg.frame_stride)
        selected = [frames[idx]]
    h, w = _resize_size(clip, cfg)
    graph = spdl.io.FilterGraph(
        _CPU_FILTER.format(
            src=spdl.io.get_buffer_desc(codec), w=w, h=h, cw=cfg.width, ch=cfg.height
        )
    )
    for frames in selected:
        graph.add_frames(frames)
    graph.flush()
    if (out := graph.get_frames()) is None:
        raise ValueError(f"{clip.path}: no frames in the window")
    hwc = spdl.io.to_torch(spdl.io.convert_frames(out))  # [T, h, w, 3]
    return hwc.permute(3, 0, 1, 2).contiguous(), clip.label


def _cpu_decode_nv12(
    item: tuple[bytes, Clip], *, cfg: BenchmarkConfig
) -> tuple[torch.Tensor, list[int], Clip]:
    """Hybrid decoding, CPU path: decode the clip's window with FFmpeg and
    return what the GPU decoders would decode with ``sample_decode``, as NV12:
    ``[k, H*3/2, W]`` uint8, and the position of each sampled frame in it. As
    the GPU decoders, it does not decode the pictures that are neither selected
    nor referenced. H.264 decoding is exact, so the GPU's RGB conversion of
    these frames (:py:class:`_CpuClipUpload`) matches the GPU decoders'
    output."""
    data, clip = item
    packets = spdl.io.demux_video(data, timestamp=(clip.start, clip.end))
    unique, idx = _selection(packets.get_timestamps(), clip, cfg)
    frames = spdl.io.sample_decode_video(
        packets, sampling_config=unique, filter_desc="format=pix_fmts=nv12"
    )
    nv12 = spdl.io.to_torch(spdl.io.convert_frames(frames))
    return nv12.reshape(len(unique), -1, nv12.shape[-1]), idx, clip


# ---------------------------------------------------------------------------
# Trainer-process stages
# ---------------------------------------------------------------------------


class _NvdecDecode:
    def __init__(self, cfg: BenchmarkConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.cuda_cfg = spdl.io.cuda_config(
            device_index=device.index or 0,
            allocator=(
                torch.cuda.caching_allocator_alloc,
                torch.cuda.caching_allocator_delete,
            ),
        )

    def __call__(self, item: tuple[Any, Clip]) -> dict[str, torch.Tensor]:
        packets, clip = item
        h, w = _resize_size(clip, self.cfg)
        buffer = spdl.io.decode_packets_nvdec(
            packets,
            device_config=self.cuda_cfg,
            scale_width=w,
            scale_height=h,
            pix_fmt="rgb",
        )
        frames = spdl.io.to_torch(buffer)  # [T, 3, h, w]
        cfg = self.cfg
        idx = torch.tensor(
            _frame_indices(len(frames), cfg.num_frames, cfg.frame_stride)
        )
        top, left = _crop_box(clip, cfg)
        frames = frames[idx][..., top : top + cfg.height, left : left + cfg.width]
        return {
            "video": frames.permute(1, 0, 2, 3).float() / 255.0,
            "label": torch.tensor(clip.label, dtype=torch.long, device=self.device),
        }


class _GpuDecoders:
    """One ``CudaVideoDecoders`` (or ``RocmVideoDecoders``) per GPU, shared by the decode
    stage's concurrent tasks; outputs are post-processed on a side stream."""

    def __init__(self, cfg: BenchmarkConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.train_device = device
        if cfg.decoder_gpu_offset:
            n = torch.cuda.device_count()
            device = torch.device(
                f"cuda:{((device.index or 0) + cfg.decoder_gpu_offset) % n}"
            )
        self.device = device
        self.side_stream = torch.cuda.Stream(device)
        self.decoders: Any = None
        self.gpu_inflight: Any = None
        self._cuda_cfg: Any = None
        self._fake: torch.Tensor | None = None
        self._kwargs: dict[str, Any] = {}
        self._finish: Callable[..., torch.Tensor] = _finish_nv12
        if cfg.post_only:
            # A decoded clip of a typical size: 64 RGB frames of 480x360.
            self._fake = torch.randint(
                0, 256, (64, 3, 360, 480), dtype=torch.uint8, device=device
            )
            self._finish = _finish_rgb
            return
        stream = self.side_stream.cuda_stream
        allocator = (
            torch.cuda.caching_allocator_alloc,
            torch.cuda.caching_allocator_delete,
        )
        if cfg.arm == "rocm_video_decoders":
            # On PyTorch's ROCm build, `torch.cuda` drives the AMD GPU: the
            # stream is a HIP stream and the allocator allocates HIP memory.
            decoders = spdl.io.rocm_video_decoders(
                spdl.io.rocm_config(
                    device_index=device.index or 0, stream=stream, allocator=allocator
                ),
                frames_in_flight=cfg.frames_in_flight,
                num_lanes=cfg.num_lanes,
            )
        else:
            self._cuda_cfg = spdl.io.cuda_config(
                device_index=device.index or 0, stream=stream, allocator=allocator
            )
            decoders = spdl.io.cuda_video_decoders(
                self._cuda_cfg,
                frames_in_flight=cfg.frames_in_flight,
                num_lanes=cfg.num_lanes,
            )
        self._kwargs = {"pix_fmt": cfg.gpu_pix_fmt}
        if cfg.gpu_pix_fmt == "rgb":
            self._finish = _finish_rgb
        decoders.__enter__()
        self.decoders = decoders

    def _selection(
        self, packets: Any, clip: Clip
    ) -> tuple[str, dict[str, Any], list[int] | None]:
        """The decoder method and its arguments, and with ``gpu_select_frames``,
        the positions in the clip of the frames the decoder outputs."""
        if not self.cfg.gpu_select_frames:
            return "decode", self._kwargs, None
        unique, idx = _selection(packets.get_timestamps(), clip, self.cfg)
        return "sample_decode", {**self._kwargs, "sampling_config": unique}, idx

    def _output(
        self, frames: Any, clip: Clip, idx: list[int] | None = None
    ) -> tuple[torch.Tensor, int]:
        if self.cfg.drop_outputs:
            return torch.zeros(0, device=self.train_device), clip.label
        with torch.cuda.device(self.device), torch.cuda.stream(self.side_stream):
            with torch.profiler.record_function(_POST_ANNOTATION):
                if not isinstance(frames, torch.Tensor):
                    frames = torch.from_dlpack(frames)
                video = self._finish(frames, self.cfg, clip, idx)
            if self.device != self.train_device:
                # Diagnostic path (``decoder_gpu_offset``): the copy runs on
                # ``side_stream`` and is finished before the clip is returned,
                # so the collate stream can read it.
                self.side_stream.synchronize()
                video = video.to(self.train_device)
                self.side_stream.synchronize()
        return video, clip.label

    async def decode_async(self, item: tuple[Any, Clip]) -> tuple[torch.Tensor, int]:
        packets, clip = item
        if self._fake is not None:
            return self._output(self._fake, clip)
        method, kwargs, idx = self._selection(packets, clip)
        decode = getattr(self.decoders, f"{method}_async")
        return self._output(await decode(packets, **kwargs), clip, idx)

    def decode(self, item: tuple[Any, Clip]) -> tuple[torch.Tensor, int]:
        packets, clip = item
        if self._fake is not None:
            return self._output(self._fake, clip)
        method, kwargs, idx = self._selection(packets, clip)
        decode = getattr(self.decoders, method)
        return self._output(decode(packets, **kwargs), clip, idx)

    def finish_cpu_clip(
        self, item: tuple[torch.Tensor, list[int], Clip]
    ) -> tuple[torch.Tensor, int]:
        """Hybrid decoding in the trainer process: upload a clip decoded on the
        CPU (NV12, :py:func:`_cpu_decode_nv12`) and finish it as the decoders'
        output (RGB: with the decoders' conversion kernel; CUDA only)."""
        nv12, idx, clip = item
        if self.cfg.gpu_pix_fmt == "rgb":
            buffer = spdl.io.transfer_buffer(nv12, device_config=self._cuda_cfg)
            frames = torch.from_dlpack(
                spdl.io.nv12_to_rgb(buffer, device_config=self._cuda_cfg)
            )
            return self._output(frames, clip, idx)
        with torch.cuda.device(self.device), torch.cuda.stream(self.side_stream):
            frames = nv12.pin_memory().to(self.device, non_blocking=True)
        return self._output(frames, clip, idx)

    def decode_hybrid(self, item: tuple[Any, ...]) -> tuple[torch.Tensor, int]:
        """Decode packets, or finish a clip decoded on the CPU. A decoded clip
        frees its slot of the dispatch router (``gpu_inflight``)."""
        if len(item) == 3:
            return self.finish_cpu_clip(item)
        try:
            return self.decode(item)
        finally:
            if self.gpu_inflight is not None:
                with self.gpu_inflight.get_lock():
                    self.gpu_inflight.value -= 1

    def stats(self) -> dict[str, int]:
        if self.decoders is None:
            return {}
        s = self.decoders.stats()
        if isinstance(s, dict):
            return dict(s)
        # `spdl.io.DecodersStats` exposes the counters as attributes.
        return {k: getattr(s, k) for k in dir(s) if not k.startswith("_")}

    def close(self) -> None:
        if self.decoders is not None:
            self.decoders.shutdown(wait=False)


_SUBPROCESS_INIT = threading.Lock()


class _SubprocessDecode:
    """The GPU decode stage of the loader subprocess (created on first use)."""

    def __init__(self, cfg: BenchmarkConfig, device_index: int) -> None:
        self.cfg = cfg
        self.device_index = device_index
        self.gpu: _GpuDecoders | None = None

    def __call__(self, item: tuple[Any, Clip]) -> tuple[torch.Tensor, int]:
        if self.gpu is None:
            with _SUBPROCESS_INIT:
                if self.gpu is None:
                    torch.cuda.set_device(self.device_index)
                    self.gpu = _GpuDecoders(
                        self.cfg, torch.device(f"cuda:{self.device_index}")
                    )
        video, label = self.gpu.decode(item)
        # CUDA IPC orders the receiver after the sender's current stream when
        # the clip is pickled, not after the side stream: finish it here.
        self.gpu.side_stream.synchronize()
        return video, label


class _CpuClipUpload:
    """Hybrid decoding, CPU path in the loader subprocess: upload the NV12
    frames to the rank's GPU, convert them to RGB with the GPU decoders' kernel
    (:py:func:`spdl.io.nv12_to_rgb`, BT.709) and finish them as the GPU path
    does (created on first use)."""

    def __init__(self, cfg: BenchmarkConfig, device_index: int) -> None:
        self.cfg = cfg
        self.device_index = device_index
        self.stream: torch.cuda.Stream | None = None
        self.cuda_cfg: Any = None

    def _init(self) -> None:
        with _SUBPROCESS_INIT:
            if self.stream is None:
                torch.cuda.set_device(self.device_index)
                stream = torch.cuda.Stream(torch.device(f"cuda:{self.device_index}"))
                self.cuda_cfg = spdl.io.cuda_config(
                    device_index=self.device_index,
                    stream=stream.cuda_stream,
                    allocator=(
                        torch.cuda.caching_allocator_alloc,
                        torch.cuda.caching_allocator_delete,
                    ),
                )
                self.stream = stream

    def __call__(
        self, item: tuple[torch.Tensor, list[int], Clip]
    ) -> tuple[torch.Tensor, int]:
        if self.stream is None:
            self._init()
        assert self.stream is not None
        nv12, idx, clip = item
        buffer = spdl.io.transfer_buffer(nv12, device_config=self.cuda_cfg)
        rgb = spdl.io.nv12_to_rgb(buffer, device_config=self.cuda_cfg)
        with torch.cuda.device(self.device_index), torch.cuda.stream(self.stream):
            video = _finish_rgb(torch.from_dlpack(rgb), self.cfg, clip, idx)
        self.stream.synchronize()
        return video, clip.label


class _FractionRouter:
    """Hybrid decoding: send ``share`` of the clips, evenly spread, to the CPU
    path (1), the others to the GPU path (0)."""

    def __init__(self, share: float) -> None:
        self.share = share
        self.n = 0

    async def __call__(self, item: object) -> int:
        self.n += 1
        return int(self.n * self.share) - int((self.n - 1) * self.share)


class _DispatchRouter:
    """Hybrid decoding, work-conserving dispatch: each clip goes to whichever
    decoder has a free slot. The GPU path (0) takes it while fewer than
    ``gpu_budget`` clips are in flight on it, else the CPU path (1) while fewer
    than ``cpu_budget`` are, else the router waits for the first slot to free
    (checking every millisecond). The GPU preference only breaks ties: the CPU
    share follows from the speeds of the two decoders.

    A clip is in flight from routing until its path's decoder finishes it.
    When the trainer process decodes the GPU path, ``gpu_inflight`` (a
    ``multiprocessing.Value``) counts its clips across the two processes."""

    def __init__(
        self, gpu_budget: int, cpu_budget: int, gpu_inflight: Any = None
    ) -> None:
        self.budgets = (gpu_budget, cpu_budget)
        self.gpu_inflight = gpu_inflight
        self.inflight = [0, 0]
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "_lock"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def _count(self, path: int) -> int:
        if path == 0 and self.gpu_inflight is not None:
            return self.gpu_inflight.value
        return self.inflight[path]

    def _add(self, path: int, n: int) -> None:
        if path == 0 and self.gpu_inflight is not None:
            with self.gpu_inflight.get_lock():
                self.gpu_inflight.value += n
        else:
            with self._lock:
                self.inflight[path] += n

    async def __call__(self, item: object) -> int:
        while True:
            for path in (0, 1):
                if self._count(path) < self.budgets[path]:
                    self._add(path, 1)
                    return path
            await asyncio.sleep(0.001)

    def done(self, path: int) -> None:
        self._add(path, -1)


class _Done:
    """A stage of a hybrid path: call ``fn``, and tell the dispatch router that
    the clip left the path when ``fn`` fails, or after it if ``last``."""

    def __init__(
        self, fn: Callable[[Any], Any], router: Any, path: int, last: bool = True
    ) -> None:
        self.fn = fn
        self.router = router
        self.path = path
        self.last = last

    def __call__(self, item: Any) -> Any:
        if not isinstance(self.router, _DispatchRouter):
            return self.fn(item)
        try:
            ret = self.fn(item)
        except BaseException:
            self.router.done(self.path)
            raise
        if self.last:
            self.router.done(self.path)
        return ret


def _collate_ipc(
    items: list[tuple[torch.Tensor, int]],
    *,
    device: torch.device,
    stream: torch.cuda.Stream,
) -> Batch:
    """Batch clips received with CUDA IPC (ordered on the default stream when
    unpickled), and wait for the copy before the clips are released."""
    label = torch.tensor([lbl for _, lbl in items], dtype=torch.long).pin_memory()
    stream.wait_stream(torch.cuda.default_stream(device))
    with torch.cuda.stream(stream):
        batch: Batch = {
            "video": torch.stack([v for v, _ in items]),
            "label": label.to(device, non_blocking=True),
        }
    stream.synchronize()
    return batch


def _collate_subprocess(items: list[tuple[torch.Tensor, int]]) -> Batch:
    """Batch finished clips on their GPU in the loader subprocess (the clips
    were finished before they were returned)."""
    video = torch.stack([v for v, _ in items])
    torch.cuda.current_stream(video.device).synchronize()
    label = torch.tensor([lbl for _, lbl in items], dtype=torch.long)
    return {"video": video, "label": label}


def _receive_ipc_batch(
    batch: Batch, *, device: torch.device, stream: torch.cuda.Stream
) -> Batch:
    """Copy a batch received with CUDA IPC (ordered on the default stream when
    unpickled), and wait for the copy before the received batch is released."""
    label = batch["label"].pin_memory()
    stream.wait_stream(torch.cuda.default_stream(device))
    with torch.cuda.stream(stream):
        out: Batch = {
            "video": batch["video"].clone(),
            "label": label.to(device, non_blocking=True),
        }
    stream.synchronize()
    return out


def _collate(items: list[dict[str, torch.Tensor]]) -> Batch:
    return {
        "video": torch.stack([it["video"] for it in items]),
        "label": torch.stack([it["label"] for it in items]),
    }


def _collate_on_stream(
    items: list[tuple[torch.Tensor, int]],
    *,
    device: torch.device,
    stream: torch.cuda.Stream,
    to_device: bool,
) -> Batch:
    """Batch on ``stream``; the batch carries the event to wait for."""
    label = torch.tensor([lbl for _, lbl in items], dtype=torch.long).pin_memory()
    with torch.cuda.stream(stream):
        # GPU clips were made on ``stream``, or finished before they were
        # returned. Their memory must not be reused before the stack runs.
        for v, _ in items:
            if v.is_cuda:
                v.record_stream(stream)
        video = torch.stack([v for v, _ in items])
        if to_device:
            video = video.pin_memory().to(device, non_blocking=True).float().div_(255.0)
        batch: Batch = {"video": video, "label": label.to(device, non_blocking=True)}
        ready = torch.cuda.Event()
        ready.record(stream)
    batch["ready"] = ready
    return batch


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


@dataclass
class Loader:
    """Loader()

    The batches of one rank, and what to report and close."""

    iterator: Iterator[Batch]
    """Batches, across epochs."""
    pipeline: Any = None
    gpu_decoders: Any = None
    decoder_process: Any = None

    def stats(self) -> dict[str, int] | None:
        """Counters of the GPU decoders, if any."""
        if self.decoder_process is not None:
            _, count, _, started = self.decoder_process
            elapsed = time.time() - started.value
            return {
                "clips": count.value,
                "clips_per_s_x1000": int(1000 * count.value / elapsed)
                if started.value
                else 0,
            }
        return self.gpu_decoders.stats() if self.gpu_decoders else None

    def close(self) -> None:
        """Stop the pipeline and the decoders."""
        if self.pipeline is not None:
            # Stopping also waits for the loader subprocess to exit, which can
            # take more than 30 seconds before it is terminated.
            self.pipeline.stop(timeout=60)
        if self.gpu_decoders is not None:
            self.gpu_decoders.close()
        if self.decoder_process is not None:
            proc, _, stop, _ = self.decoder_process
            stop.set()
            proc.join(30)
            if proc.is_alive():
                proc.kill()


def _synthetic(cfg: BenchmarkConfig, device: torch.device) -> Iterator[Batch]:
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    shape = (cfg.batch_size, 3, cfg.num_frames, cfg.height, cfg.width)
    batch = {
        "video": torch.rand(shape, device=device, generator=gen),
        "label": torch.randint(
            0, cfg.num_classes, (cfg.batch_size,), device=device, generator=gen
        ),
    }
    while True:
        yield batch


def _epochs(pipeline: Any) -> Iterator[Batch]:
    while True:
        yield from pipeline.get_iterator(timeout=600)


def _decode_process(
    cfg: BenchmarkConfig,
    clips: Sequence[Clip],
    rank: int,
    world_size: int,
    device_index: int,
    count: Any,
    stop: Any,
    started: Any,
) -> None:
    """Diagnostic: fetch, demux and decode with ``CudaVideoDecoders`` (or
    ``RocmVideoDecoders``) on
    the rank's GPU, dropping the frames, until ``stop`` is set. ``rank`` is the
    global rank, which selects the shard of clips."""
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    cfg = dataclasses.replace(cfg, drop_outputs=True)
    gpu = _GpuDecoders(cfg, device)
    source = spdl.source.utils.embed_shuffle(
        DistributedRandomSampler(len(clips), rank=rank, world_size=world_size)
    )
    pipeline = (
        PipelineBuilder()
        .add_source(source, continuous=True)
        .pipe(
            partial(_fetch, clips=clips, fetcher=cfg.fetcher),
            concurrency=cfg.num_fetch_threads,
        )
        .pipe(
            partial(_demux, bsf="h264_mp4toannexb"), concurrency=cfg.num_demux_threads
        )
        .pipe(
            gpu.decode,
            concurrency=cfg.num_decode_threads,
            executor=ThreadPoolExecutor(max_workers=cfg.num_decode_threads),
        )
        .add_sink(buffer_size=8)
        .build(num_threads=4)
    )
    with pipeline.auto_stop():
        while not stop.is_set():
            for _ in pipeline.get_iterator(timeout=600):
                if not started.value:
                    started.value = time.time()
                count.value += 1
                if stop.is_set():
                    break
    gpu.close()


_HYBRID_UPLOAD_THREADS = 4
"""Hybrid decoding: concurrency of the CPU path's upload stage."""
_HYBRID_TRANSIT_CLIPS = 8
"""Hybrid decoding in the trainer process: clips in transit from the router to
the trainer's decode stage (queues), counted in the GPU path's budget."""


def _init_cpu_worker(block_pyav: bool) -> None:
    torch.set_num_threads(1)
    if block_pyav:
        _block_pyav()


def _hybrid_paths(
    backend: PipelineBuilder,
    cfg: BenchmarkConfig,
    device_index: int,
    gpu_inflight: Any = None,
) -> PipelineBuilder:
    """Hybrid decoding: route each fetched clip to the GPU path or to the CPU
    path (FFmpeg decode to NV12). With ``gpu_decode_in_subprocess``, both
    paths finish the clip on the rank's GPU in the loader subprocess (GPU
    path: demux, ``CudaVideoDecoders``; CPU path: upload, RGB conversion), handed to
    the trainer with CUDA IPC. Otherwise the GPU path only demuxes and the
    trainer process decodes the packets or finishes the CPU path's frames
    (:py:meth:`_GpuDecoders.decode_hybrid`)."""
    if cfg.hybrid == "fraction":
        router: Any = _FractionRouter(cfg.cpu_decode_share)
    else:
        cpu_budget = cfg.cpu_decode_processes or cfg.cpu_decode_threads
        gpu_budget = cfg.num_decode_threads + cfg.num_demux_threads
        if cfg.gpu_decode_in_subprocess:
            cpu_budget += _HYBRID_UPLOAD_THREADS
        else:
            gpu_budget += _HYBRID_TRANSIT_CLIPS
        router = _DispatchRouter(
            cfg.hybrid_gpu_budget or gpu_budget, cpu_budget, gpu_inflight
        )
    if cfg.cpu_decode_processes:
        cpu_concurrency = cfg.cpu_decode_processes
        executor: Any = ProcessPoolExecutor(
            max_workers=cfg.cpu_decode_processes,
            initializer=_init_cpu_worker,
            initargs=(cfg.block_pyav,),
        )
    else:
        cpu_concurrency = cfg.cpu_decode_threads
        executor = ThreadPoolExecutor(max_workers=cfg.cpu_decode_threads)
    # A failed clip frees its slot in the stage that fails.
    demux = Pipe(
        _Done(partial(_demux, bsf="h264_mp4toannexb"), router, 0, last=False),
        concurrency=cfg.num_demux_threads,
        name="demux",
    )
    # In the trainer process mode, the trainer only uploads the CPU path's
    # clips: they leave the path here.
    cpu_decode = Pipe(
        _Done(
            partial(_cpu_decode_nv12, cfg=cfg),
            router,
            1,
            last=not cfg.gpu_decode_in_subprocess,
        ),
        concurrency=cpu_concurrency,
        executor=executor,
        name="cpu_decode",
    )
    if not cfg.gpu_decode_in_subprocess:
        return backend.path_variants(
            router, [[demux], [cpu_decode]], name="hybrid_router"
        )
    gpu_path = [
        demux,
        Pipe(
            _Done(_SubprocessDecode(cfg, device_index), router, 0),
            concurrency=cfg.num_decode_threads,
            name=f"{cfg.arm}_decode",
        ),
    ]
    cpu_path = [
        cpu_decode,
        Pipe(
            _Done(_CpuClipUpload(cfg, device_index), router, 1),
            concurrency=_HYBRID_UPLOAD_THREADS,
            name="cpu_upload",
        ),
    ]
    return backend.path_variants(router, [gpu_path, cpu_path], name="hybrid_router")


def build_loader(
    cfg: BenchmarkConfig,
    clips: Sequence[Clip],
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    log_path: str,
) -> Loader:
    """Build the data loader of one rank for ``cfg.arm``.

    Args:
        cfg: The run's configuration.
        clips: All clips; each rank reads its shard
            (:py:class:`~spdl.source.DistributedRandomSampler`).
        rank, world_size: The rank and the number of ranks.
        device: The rank's GPU.
        log_path: The log file of the loader subprocess (stage statistics).
    """
    if cfg.arm == "synthetic":
        return Loader(_synthetic(cfg, device))
    gpu_inflight: Any = None
    if cfg.decoder_process:
        ctx = multiprocessing.get_context("spawn")
        count, stop, started = ctx.Value("q", 0), ctx.Event(), ctx.Value("d", 0.0)
        proc = ctx.Process(
            target=_decode_process,
            args=(
                cfg,
                clips,
                rank,
                world_size,
                device.index or 0,
                count,
                stop,
                started,
            ),
            daemon=True,
        )
        proc.start()
        return Loader(
            _synthetic(cfg, device), decoder_process=(proc, count, stop, started)
        )
    source = spdl.source.utils.embed_shuffle(
        DistributedRandomSampler(len(clips), rank=rank, world_size=world_size)
    )
    backend = (
        PipelineBuilder()
        .add_source(source, continuous=True)
        .pipe(
            partial(_fetch, clips=clips, fetcher=cfg.fetcher),
            concurrency=cfg.num_fetch_threads,
            output_order="input",
            name="fetch",
        )
    )
    if cfg.arm == "cpu":
        backend = backend.pipe(
            partial(_cpu_decode, cfg=cfg),
            concurrency=cfg.num_decode_threads,
            output_order="input",
            name="cpu_decode",
        ).add_sink(buffer_size=cfg.batch_size * 2)
        threads = max(cfg.num_fetch_threads, cfg.num_decode_threads)
    else:
        bsf = None if cfg.arm == "nvdec" else "h264_mp4toannexb"
        if cfg.hybrid:
            if cfg.hybrid == "dispatch" and not cfg.gpu_decode_in_subprocess:
                gpu_inflight = multiprocessing.get_context("forkserver").Value("i", 0)
            backend = _hybrid_paths(backend, cfg, device.index or 0, gpu_inflight)
            threads = cfg.num_fetch_threads + cfg.num_demux_threads
            if cfg.gpu_decode_in_subprocess:
                threads += cfg.num_decode_threads + _HYBRID_UPLOAD_THREADS
        else:
            backend = backend.pipe(
                partial(_demux, bsf=bsf),
                concurrency=cfg.num_demux_threads,
                output_order="input",
                name="demux",
            )
            threads = max(cfg.num_fetch_threads, cfg.num_demux_threads)
            if cfg.gpu_decode_in_subprocess and cfg.arm in _DECODERS_ARMS:
                backend = backend.pipe(
                    _SubprocessDecode(cfg, device.index or 0),
                    concurrency=cfg.num_decode_threads,
                    output_order="input",
                    name=f"{cfg.arm}_decode",
                )
                threads = (
                    cfg.num_fetch_threads
                    + cfg.num_demux_threads
                    + cfg.num_decode_threads
                )
        if cfg.gpu_collate_in_subprocess:
            backend = backend.aggregate(cfg.batch_size, drop_last=True).pipe(
                _collate_subprocess, name="collate"
            )
            backend = backend.add_sink(buffer_size=2)
        else:
            backend = backend.add_sink(
                buffer_size=cfg.batch_size if cfg.gpu_decode_in_subprocess else 3
            )
    src = spdl.pipeline.run_pipeline_in_subprocess(
        backend.get_config(),
        num_threads=threads,
        mp_context="forkserver",
        report_stats_interval=cfg.report_stats_interval,
        initializer=partial(_init_worker, rank, log_path, cfg.block_pyav),
    )
    frontend = PipelineBuilder().add_source(src, continuous=True)
    gpu = None
    if cfg.arm == "cpu":
        frontend = frontend.aggregate(cfg.batch_size, drop_last=True).pipe(
            partial(
                _collate_on_stream,
                device=device,
                stream=torch.cuda.Stream(device),
                to_device=True,
            ),
            name="collate_h2d",
        )
    elif cfg.arm == "nvdec":
        frontend = (
            frontend.pipe(
                _NvdecDecode(cfg, device),
                concurrency=cfg.num_decode_threads,
                executor=ThreadPoolExecutor(max_workers=cfg.num_decode_threads),
                output_order="input",
                name="nvdec_decode",
            )
            .aggregate(cfg.batch_size, drop_last=True)
            .pipe(_collate, name="collate")
        )
    elif cfg.gpu_collate_in_subprocess:
        frontend = frontend.pipe(
            partial(
                _receive_ipc_batch, device=device, stream=torch.cuda.Stream(device)
            ),
            name="receive",
        )
    elif cfg.gpu_decode_in_subprocess:
        frontend = frontend.aggregate(cfg.batch_size, drop_last=True).pipe(
            partial(_collate_ipc, device=device, stream=torch.cuda.Stream(device)),
            name="collate",
        )
    else:
        gpu = _GpuDecoders(cfg, device)
        gpu.gpu_inflight = gpu_inflight
        if cfg.gpu_decoder_mode == "async":
            frontend = frontend.pipe(
                gpu.decode_async,
                concurrency=cfg.num_decode_threads,
                output_order="input",
                name=f"{cfg.arm}_decode",
            )
        else:
            frontend = frontend.pipe(
                gpu.decode_hybrid if cfg.hybrid else gpu.decode,
                concurrency=cfg.num_decode_threads,
                executor=ThreadPoolExecutor(max_workers=cfg.num_decode_threads),
                # Hybrid: a CPU-decoded clip, only uploaded here, must not wait
                # behind the clips being decoded.
                output_order="completion" if cfg.hybrid else "input",
                name=f"{cfg.arm}_decode",
            )
        stream = gpu.side_stream if gpu.device == device else torch.cuda.Stream(device)
        frontend = frontend.aggregate(cfg.batch_size, drop_last=True).pipe(
            partial(_collate_on_stream, device=device, stream=stream, to_device=False),
            name="collate",
        )
    pipeline = frontend.add_sink(buffer_size=5).build(
        num_threads=2, report_stats_interval=cfg.report_stats_interval
    )
    return Loader(_epochs(pipeline), pipeline, gpu)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class _VideoMAE(torch.nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # Optional dependency, imported only for this model.
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification

        config = VideoMAEConfig(
            image_size=224,
            patch_size=16,
            num_channels=3,
            num_frames=16,
            tubelet_size=2,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            qkv_bias=True,
            use_mean_pooling=True,
            num_labels=num_classes,
            attn_implementation="sdpa",
        )
        self.model = VideoMAEForVideoClassification(config)
        self.register_buffer(
            "mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1, 1), persistent=False
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        x = ((video - self.mean) / self.std).permute(0, 2, 1, 3, 4)  # [B, T, 3, H, W]
        return self.model(pixel_values=x).logits


def build_model(name: str, num_classes: int) -> torch.nn.Module:
    """The model: ``"videomae"`` (VideoMAE ViT-B/16, randomly initialized, SDPA
    attention; needs ``transformers``) or ``"r3d18"`` (needs ``torchvision``).

    Imported lazily: the loader subprocesses import the main module, and the
    model libraries must not be loaded there."""
    if name == "videomae":
        return _VideoMAE(num_classes)
    from torchvision.models.video import r3d_18

    return r3d_18(num_classes=num_classes)


# ---------------------------------------------------------------------------
# Host sampling (local rank 0)
# ---------------------------------------------------------------------------

_CLK_TCK: int = os.sysconf("SC_CLK_TCK")
_PAGE: int = os.sysconf("SC_PAGE_SIZE")


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _num_cpus() -> int:
    """The host's CPUs, as ``/proc/stat`` counts them (the CPU percentages
    divide its counters). ``os.cpu_count()`` can be smaller in a container."""
    stat = _read("/proc/stat") or ""
    n = sum(
        1
        for line in stat.splitlines()
        if line.startswith("cpu") and line[3:4].isdigit()
    )
    return n or os.cpu_count() or 1


class _Nvml:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit failed")
        count = ctypes.c_uint()
        self.lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
        self.handles = []
        for i in range(count.value):
            h = ctypes.c_void_p()
            self.lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h))
            self.handles.append(h)

    def sample(self) -> list[tuple[float, float, float]]:
        out = []
        for h in self.handles:
            util = (ctypes.c_uint * 2)()
            mem = (ctypes.c_ulonglong * 3)()
            dec, period = ctypes.c_uint(), ctypes.c_uint()
            self.lib.nvmlDeviceGetUtilizationRates(h, util)
            self.lib.nvmlDeviceGetDecoderUtilization(
                h, ctypes.byref(dec), ctypes.byref(period)
            )
            self.lib.nvmlDeviceGetMemoryInfo(h, mem)
            out.append((float(util[0]), float(dec.value), mem[2] / 2**20))
        return out


class _HostSampler:
    """Samples the host once per second: GPUs, host and container CPU, and the
    CPU time and memory of the trainer processes and their descendants."""

    def __init__(self, trainer_pids: Sequence[int]) -> None:
        self.trainer_pids = set(trainer_pids)
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        cg = next(
            (
                line[3:].strip()
                for line in (_read("/proc/self/cgroup") or "").splitlines()
                if line.startswith("0::")
            ),
            "",
        )
        self._cgroup = "/sys/fs/cgroup" + cg
        self._amd = sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"))
        self._nvml: _Nvml | None = None
        if not self._amd:
            try:
                self._nvml = _Nvml()
            except (OSError, RuntimeError):
                _LG.warning("NVML is not available; no GPU samples")

    def __enter__(self) -> _HostSampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._sample())
            self._stop.wait(1.0)

    def _procs(self) -> tuple[float, float, int, int]:
        table: dict[int, tuple[int, float, int]] = {}
        for d in os.listdir("/proc"):
            if d.isdigit() and (stat := _read(f"/proc/{d}/stat")):
                rest = stat[stat.rfind(")") + 2 :].split()
                table[int(d)] = (
                    int(rest[1]),
                    (int(rest[11]) + int(rest[12])) / _CLK_TCK,
                    int(rest[21]) * _PAGE,
                )
        children: dict[int, list[int]] = defaultdict(list)
        for pid, (ppid, _, _) in table.items():
            children[ppid].append(pid)
        t_cpu = l_cpu = 0.0
        t_rss = l_rss = 0
        stack = [p for p in self.trainer_pids if p in table]
        while stack:
            pid = stack.pop()
            _, cpu, rss = table[pid]
            if pid in self.trainer_pids:
                t_cpu, t_rss = t_cpu + cpu, t_rss + rss
            else:
                l_cpu, l_rss = l_cpu + cpu, l_rss + rss
            stack.extend(children[pid])
        return t_cpu, l_cpu, t_rss, l_rss

    def _sample(self) -> dict[str, Any]:
        s: dict[str, Any] = {"t": time.time(), "gpu": [], "dec": [], "mem": []}
        if self._nvml is not None:
            for g, d, m in self._nvml.sample():
                s["gpu"].append(g)
                s["dec"].append(d)
                s["mem"].append(m)
        for busy in self._amd:
            s["gpu"].append(float((_read(busy) or "nan").strip()))
            used = _read(os.path.join(os.path.dirname(busy), "mem_info_vram_used"))
            s["mem"].append(int(used) / 2**20 if used else float("nan"))
        s["trainer_cpu"], s["loader_cpu"], s["trainer_rss"], s["loader_rss"] = (
            self._procs()
        )
        for line in (_read(os.path.join(self._cgroup, "cpu.stat")) or "").splitlines():
            if line.startswith("usage_usec"):
                s["cgroup_cpu"] = int(line.split()[1]) / 1e6
        if stat := _read("/proc/stat"):
            f = [int(x) for x in stat.splitlines()[0].split()[1:]]
            s["host_cpu"] = (f[0] + f[1] + f[2] + f[5] + f[6] + f[7]) / _CLK_TCK
        if mem := _read(os.path.join(self._cgroup, "memory.current")):
            s["cgroup_mem"] = int(mem)
        return s

    def window(self, t0: float, t1: float) -> dict[str, float | None]:
        win = [s for s in self.samples if t0 <= s["t"] <= t1]
        if len(win) < 2:
            return {}
        a, b = win[0], win[-1]
        dt = b["t"] - a["t"]
        ncpu = _num_cpus()

        def rate(key: str) -> float | None:
            return (b[key] - a[key]) / dt if key in a and key in b else None

        def mean(key: str) -> float | None:
            vals = [statistics.fmean(s[key]) for s in win if s[key]]
            return statistics.fmean(vals) if vals else None

        host, cgroup = rate("host_cpu"), rate("cgroup_cpu")
        return {
            "gpu_util_pct": mean("gpu"),
            "dec_util_pct": mean("dec"),
            "gpu_mem_max_mb": max(
                (max(s["mem"]) for s in win if s["mem"]), default=None
            ),
            "host_cpu_pct": 100 * host / ncpu if host is not None else None,
            "cgroup_cpu_pct": 100 * cgroup / ncpu if cgroup is not None else None,
            "trainer_cpu_cores": max(rate("trainer_cpu") or 0.0, 0.0),
            "loader_cpu_cores": max(rate("loader_cpu") or 0.0, 0.0),
            "proc_cpu_pct": 100
            * (
                max(rate("trainer_cpu") or 0.0, 0.0)
                + max(rate("loader_cpu") or 0.0, 0.0)
            )
            / ncpu,
            "outside_cgroup_cores": host - cgroup
            if host is not None and cgroup is not None
            else None,
            "cgroup_mem_max_gb": max((s.get("cgroup_mem", 0) for s in win), default=0)
            / 1e9,
            "trainer_rss_max_gb": max(s["trainer_rss"] for s in win) / 1e9,
            "loader_rss_max_gb": max(s["loader_rss"] for s in win) / 1e9,
        }


# ---------------------------------------------------------------------------
# Pipeline statistics from the per-rank logs
# ---------------------------------------------------------------------------

_STAT_RE = re.compile(r"^(\S+ \S+) \[I\] \[Rank(\d+)(/loader)?\] \S+: \[(.+?)\]\t(.*)$")


def _stage_stats(
    paths: Sequence[str], t0: float, t1: float
) -> dict[str, dict[str, float]]:
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for path in paths:
        for line in (_read(path) or "").splitlines():
            if not (m := _STAT_RE.match(line)):
                continue
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
            body = m.group(5)
            if not t0 <= ts <= t1:
                continue
            info = m.group(4).split(":")
            name = ("loader " if m.group(3) else "trainer ") + ":".join(
                info[1:] if len(info) >= 3 else info
            )
            times = [
                float(v) * (1e-3 if u == "ms" else 1.0)
                for v, u in re.findall(r"([\d.]+) \[(ms|sec)\]", body)
            ]
            if body.startswith("Completed"):
                if times:
                    acc[name]["ave_task_ms"].append(1e3 * times[0])
            elif body.startswith("Processed"):
                name = name.removesuffix("_queue") + " (queue)"
                if occ := re.search(r"Occupancy rate: (\d+)%", body):
                    acc[name]["occupancy_pct"].append(float(occ.group(1)))
                if q := re.search(r"QPS:\s*([\d.]+)", body):
                    acc[name]["qps"].append(float(q.group(1)))
    return {
        n: {k: statistics.fmean(v) for k, v in f.items() if v} for n, f in acc.items()
    }


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------


def _union(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for s, e in sorted(intervals):
        if s > end:
            total, end = total + e - s, e
        elif e > end:
            total, end = total + e - end, e
    return total


def _pct(values: list[float], q: float) -> float:
    return sorted(values)[min(int(len(values) * q), len(values) - 1)]


def _summarize_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Where the profiled steps' time goes (microseconds per step).

    The training stream is the one with the most kernels. ``launch`` covers the
    kernel launch calls of the training thread and of the other threads; the
    longest training-thread launches list the calls other threads were in at
    the time."""
    events = [e for e in trace.get("traceEvents", []) if e.get("ph") == "X"]
    steps = sorted(
        (e["ts"], e["ts"] + e["dur"], e["tid"])
        for e in events
        if e.get("name") == _STEP_ANNOTATION and e.get("cat") == "user_annotation"
    )
    if not steps:
        return {"error": "no step annotations"}
    t0, t1, main_tid = steps[0][0], steps[-1][1], steps[0][2]
    n = len(steps)

    def inside(e: dict[str, Any]) -> bool:
        return t0 <= e["ts"] and e["ts"] + e.get("dur", 0) <= t1

    def busy(es: list[dict[str, Any]]) -> float:
        return _union([(e["ts"], e["ts"] + e["dur"]) for e in es])

    gpu_cats = ("kernel", "gpu_memcpy", "gpu_memset")
    gpu = [e for e in events if e.get("cat") in gpu_cats and inside(e)]
    by_stream: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in gpu:
        by_stream[int(e.get("args", {}).get("stream", -1))].append(e)
    if not by_stream:
        return {"error": "no GPU activity", "steps": n}

    def kernels(es: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [e for e in es if e["cat"] == "kernel"]

    train_stream = max(by_stream, key=lambda s: len(kernels(by_stream[s])))
    train = sorted(by_stream[train_stream], key=lambda e: e["ts"])
    gaps = [
        (b["ts"] - a["ts"] - a["dur"], a["ts"] + a["dur"], b["ts"])
        for a, b in zip(train, train[1:], strict=False)
        if b["ts"] > a["ts"] + a["dur"]
    ]
    other = [e for s, es in by_stream.items() if s != train_stream for e in es]
    streams = {}
    for s, es in sorted(by_stream.items(), key=lambda kv: -busy(kv[1])):
        names: dict[str, float] = defaultdict(float)
        for e in kernels(es):
            names[e["name"][:60]] += e["dur"]
        streams[str(s)] = {
            "kernels_per_step": len(kernels(es)) / n,
            "kernel_us": sum(e["dur"] for e in kernels(es)) / n,
            "memcpy_us": sum(e["dur"] for e in es if e["cat"] == "gpu_memcpy") / n,
            "busy_us": busy(es) / n,
            "top_kernels": {
                k: v / n for k, v in sorted(names.items(), key=lambda kv: -kv[1])[:3]
            },
        }
    api = [
        e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and inside(e)
    ]
    main_api: dict[str, list[float]] = defaultdict(list)
    rest_api: dict[str, list[float]] = defaultdict(list)
    for e in api:
        (main_api if e["tid"] == main_tid else rest_api)[e["name"]].append(e["dur"])

    def top(d: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        rows = sorted(d.items(), key=lambda kv: -sum(kv[1]))[:8]
        return {
            k: {
                "per_step_us": sum(v) / n,
                "calls_per_step": len(v) / n,
                "mean_us": statistics.fmean(v),
                "p90_us": _pct(v, 0.9),
                "max_us": max(v),
            }
            for k, v in rows
        }

    launch_names = (
        "cudaLaunchKernel",
        "hipLaunchKernel",
        "cuLaunchKernel",
        "cuLaunchKernelEx",
    )
    main_launch = sorted(
        (e for e in api if e["tid"] == main_tid and e["name"] in launch_names),
        key=lambda e: -e["dur"],
    )
    longest = []
    for e in main_launch[:5]:
        s0, s1 = e["ts"], e["ts"] + e["dur"]
        overlap: dict[str, int] = defaultdict(int)
        for o in api:
            if o["tid"] != main_tid and o["ts"] < s1 and o["ts"] + o["dur"] > s0:
                overlap[o["name"]] += 1
        longest.append(
            {
                "name": e["name"],
                "us": e["dur"],
                "concurrent_calls_in_other_threads": dict(overlap),
            }
        )
    biggest_gaps = []
    for g, g0, g1 in sorted(gaps, reverse=True)[:5]:
        during: dict[str, float] = defaultdict(float)
        for o in other:
            lo, hi = max(g0, o["ts"]), min(g1, o["ts"] + o["dur"])
            if hi > lo:
                during[o["name"][:50]] += hi - lo
        main_calls: dict[str, float] = defaultdict(float)
        for o in api:
            if o["tid"] == main_tid:
                lo, hi = max(g0, o["ts"]), min(g1, o["ts"] + o["dur"])
                if hi > lo:
                    main_calls[o["name"]] += hi - lo
        biggest_gaps.append(
            {
                "us": g,
                "other_streams": dict(
                    sorted(during.items(), key=lambda kv: -kv[1])[:4]
                ),
                "training_thread_calls": dict(
                    sorted(main_calls.items(), key=lambda kv: -kv[1])[:4]
                ),
            }
        )
    launches = [e["dur"] for e in main_launch]
    return {
        "steps": n,
        "step_us": (t1 - t0) / n,
        "train_stream": train_stream,
        "train_stream_kernels_per_step": len(kernels(train)) / n,
        "train_stream_kernel_us": sum(e["dur"] for e in kernels(train)) / n,
        "train_stream_busy_us": busy(train) / n,
        "train_stream_gap_us": sum(g for g, _, _ in gaps) / n,
        "train_stream_gap_over_1ms_us": sum(g for g, _, _ in gaps if g > 1000) / n,
        "other_streams_busy_us": busy(other) / n,
        "overlap_us": (busy(train) + busy(other) - busy(gpu)) / n,
        "streams": streams,
        "training_thread_launch": {
            "per_step": len(launches) / n,
            "mean_us": statistics.fmean(launches) if launches else None,
            "p50_us": _pct(launches, 0.5) if launches else None,
            "p99_us": _pct(launches, 0.99) if launches else None,
            "over_1ms_per_step": sum(1 for d in launches if d > 1000) / n,
            "over_1ms_us": sum(d for d in launches if d > 1000) / n,
        },
        "longest_training_thread_launches": longest,
        "biggest_training_stream_gaps": biggest_gaps,
        "training_thread_api": top(main_api),
        "other_threads_api": top(rest_api),
    }


def crop_trace(path: str, num_steps: int = 2) -> dict[str, Any]:
    """The GPU, CUDA API and step events of the middle ``num_steps`` profiled
    steps of a trace written by :py:func:`run` (a small trace to look at)."""
    with open(path) as f:
        trace = json.load(f)
    events = trace.get("traceEvents", [])
    steps = sorted(
        (e["ts"], e["ts"] + e["dur"])
        for e in events
        if e.get("name") == _STEP_ANNOTATION
        and e.get("ph") == "X"
        and e.get("cat") == "user_annotation"
    )
    if not steps:
        return {"traceEvents": []}
    mid = len(steps) // 2
    t0, t1 = steps[mid][0], steps[min(mid + num_steps, len(steps)) - 1][1]
    keep = (
        "kernel",
        "gpu_memcpy",
        "gpu_memset",
        "cuda_runtime",
        "cuda_driver",
        "user_annotation",
    )
    return {
        "traceEvents": [
            e
            for e in events
            if e.get("ph") == "M"
            or (e.get("cat") in keep and t0 <= e.get("ts", 0) <= t1)
        ]
    }


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def _summary(values: Sequence[float]) -> dict[str, float]:
    s = sorted(values)
    return (
        {
            "mean": statistics.fmean(s),
            "p50": s[len(s) // 2],
            "p90": s[int(len(s) * 0.9)],
            "max": s[-1],
        }
        if s
        else {}
    )


def run(cfg: BenchmarkConfig, clips: Sequence[Clip]) -> dict[str, Any] | None:
    """Train ``cfg.warmup_steps + cfg.measure_steps`` steps on this rank's GPU
    with ``cfg.arm``'s loader, and measure.

    Call it in every rank, with the default process group initialized (NCCL,
    one GPU per rank, all ranks on one host for the host sampling and the
    pipeline statistics).

    Returns:
        The result on rank 0 (``None`` on the other ranks): configuration,
        throughput, step and data-wait times, host samples, pipeline
        statistics, the first steps' loss, decoder counters, and the profile.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.set_num_threads(1)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    log_dir = [
        cfg.log_dir or (tempfile.mkdtemp(prefix="video_training_") if rank == 0 else "")
    ]
    dist.broadcast_object_list(log_dir)
    log_path = os.path.join(log_dir[0], f"rank{rank}.log")
    handler = logging.FileHandler(log_path)
    handler.setFormatter(
        logging.Formatter(
            f"%(asctime)s [%(levelname).1s] [Rank{rank}] %(name)s: %(message)s"
        )
    )
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    pids: list[int] = [0] * world_size
    dist.all_gather_object(pids, os.getpid())

    model = DDP(
        build_model(cfg.model, cfg.num_classes).to(device), device_ids=[local_rank]
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True
    )
    loader = build_loader(
        cfg, clips, rank=rank, world_size=world_size, device=device, log_path=log_path
    )
    fixed = next(_synthetic(cfg, device)) if cfg.train_on_synthetic else None
    sampler = _HostSampler(pids) if local_rank == 0 else None
    profiler: Any = None
    profile: dict[str, Any] | None = None
    prof_start = cfg.warmup_steps + 50
    waits: list[float] = []
    steps: list[float] = []
    losses: list[float] = []
    t_start = 0.0
    gc.disable()
    with sampler if sampler is not None else contextlib.nullcontext():
        for step in range(cfg.warmup_steps + cfg.measure_steps):
            if step == cfg.warmup_steps:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                t_start = time.time()
            if cfg.profile and rank == 0 and step == prof_start:
                profiler = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                )
                profiler.__enter__()
            with torch.profiler.record_function(_STEP_ANNOTATION):
                t0 = time.perf_counter()
                batch = next(loader.iterator)
                if (ready := batch.pop("ready", None)) is not None:
                    stream = torch.cuda.current_stream(device)
                    stream.wait_event(ready)
                    for t in batch.values():
                        t.record_stream(stream)
                if fixed is not None:
                    batch = fixed
                t1 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(batch["video"]), batch["label"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                loss_value = loss.item()
                t2 = time.perf_counter()
            if profiler is not None and step == prof_start + 29:
                torch.cuda.synchronize()
                profiler.__exit__(None, None, None)
                path = os.path.join(log_dir[0], "trace.json")
                profiler.export_chrome_trace(path)
                with open(path) as f:
                    profile = {"trace": path, **_summarize_trace(json.load(f))}
                profiler = None
            if rank == 0 and (step + 1) % 50 == 0:
                _LG.info(
                    "Step %d: loss %.3f, data wait %.1f ms, step %.1f ms",
                    step + 1,
                    loss_value,
                    1e3 * (t1 - t0),
                    1e3 * (t2 - t0),
                )
            if step < cfg.loss_steps:
                losses.append(loss_value)
            if step >= cfg.warmup_steps:
                waits.append(t1 - t0)
                steps.append(t2 - t0)
        t_end = time.time()
    local = {
        "rank": rank,
        "wait_s": sum(waits),
        "step_s": sum(steps),
        "wait": _summary(waits),
        "step": _summary(steps),
        "losses": losses,
        "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "decoder_stats": loader.stats(),
        "profile": profile,
    }
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, local)
    loader.close()
    if rank != 0:
        return None
    elapsed = t_end - t_start
    n = min(len(r["losses"]) for r in gathered)
    result = {
        "config": asdict(cfg),
        "world_size": world_size,
        "samples_per_s": cfg.measure_steps * cfg.batch_size * world_size / elapsed,
        "step_time_ms": 1e3 * elapsed / cfg.measure_steps,
        "data_wait_fraction": statistics.fmean(
            r["wait_s"] / r["step_s"] for r in gathered
        ),
        "data_wait_fraction_max_rank": max(r["wait_s"] / r["step_s"] for r in gathered),
        "step_with_data_ready_ms": 1e3
        * min((r["step_s"] - r["wait_s"]) for r in gathered)
        / cfg.measure_steps,
        "mean_loss": [
            statistics.fmean(r["losses"][i] for r in gathered) for i in range(n)
        ],
        "sys": sampler.window(t_start, t_end) if sampler is not None else {},
        "stages": _stage_stats(
            [os.path.join(log_dir[0], f"rank{r}.log") for r in range(world_size)],
            t_start,
            t_end,
        ),
        "per_rank": [{k: v for k, v in r.items() if k != "losses"} for r in gathered],
    }
    if cfg.output:
        with open(cfg.output, "a") as f:
            f.write(json.dumps(result) + "\n")
    return result


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

_FLAGS: dict[str, str] = {
    "num_fetch_threads": "fetch-threads",
    "num_demux_threads": "demux-threads",
    "num_decode_threads": "decode-threads",
    "num_lanes": "lanes",
}


# Options that only the ``cuda_video_decoders`` and ``rocm_video_decoders`` arms use.
_DECODERS_ONLY = (
    "gpu_select_frames",
    "gpu_decode_in_subprocess",
    "decoder_gpu_offset",
    "drop_outputs",
    "post_only",
    "decoder_process",
    "hybrid",
    "gpu_collate_in_subprocess",
)


def parse_args(
    argv: Sequence[str] | None = None,
) -> tuple[BenchmarkConfig, argparse.Namespace]:
    """Parse the command line into the run's configuration (the model's
    recipe, then the explicit flags) and the remaining arguments
    (``manifest``, ``data_dir``)."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--data-dir", default="")
    defaults = BenchmarkConfig()
    for f in dataclasses.fields(BenchmarkConfig):
        flag = "--" + _FLAGS.get(f.name, f.name.replace("_", "-"))
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            p.add_argument(
                flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None
            )
        elif f.name == "num_lanes":
            p.add_argument(flag, dest=f.name, type=int, default=None)
        else:
            p.add_argument(flag, dest=f.name, type=type(default), default=None)
    args = p.parse_args(argv)
    values = {
        k: v
        for k, v in RECIPES[args.model or defaults.model].items()
        if k in {f.name for f in dataclasses.fields(BenchmarkConfig)}
    }
    values.update(
        {
            f.name: getattr(args, f.name)
            for f in dataclasses.fields(BenchmarkConfig)
            if getattr(args, f.name) is not None
        }
    )
    cfg = BenchmarkConfig(**values)
    if cfg.arm not in ARMS:
        p.error(f"--arm must be one of {ARMS}")
    if cfg.arm not in _DECODERS_ARMS:
        for name in _DECODERS_ONLY:
            if getattr(cfg, name) != getattr(defaults, name):
                flag = "--" + _FLAGS.get(name, name.replace("_", "-"))
                p.error(f"{flag} applies only to --arm {' and '.join(_DECODERS_ARMS)}")
    if cfg.gpu_collate_in_subprocess and not cfg.gpu_decode_in_subprocess:
        p.error("--gpu-collate-in-subprocess needs --gpu-decode-in-subprocess")
    if cfg.hybrid:
        if cfg.hybrid not in ("dispatch", "fraction"):
            p.error("--hybrid must be dispatch or fraction")
        if not 0.0 <= cfg.cpu_decode_share <= 1.0:
            p.error("--cpu-decode-share must be in [0, 1]")
        if cfg.hybrid == "dispatch" and cfg.cpu_decode_processes:
            # The router counts the clips in flight in the loader subprocess.
            p.error("--hybrid dispatch decodes on threads (no --cpu-decode-processes)")
        if not cfg.gpu_select_frames:
            p.error("--hybrid needs --gpu-select-frames")
        if cfg.gpu_decode_in_subprocess and cfg.gpu_pix_fmt != "rgb":
            p.error("--hybrid with --gpu-decode-in-subprocess needs --gpu-pix-fmt rgb")
        if not cfg.gpu_decode_in_subprocess and cfg.gpu_decoder_mode != "thread":
            p.error("--hybrid in the trainer process needs --gpu-decoder-mode thread")
        if cfg.arm == "rocm_video_decoders" and cfg.gpu_pix_fmt != "nv12":
            p.error("--hybrid with --arm rocm_video_decoders needs --gpu-pix-fmt nv12")
    if cfg.arm == "rocm_video_decoders" and cfg.gpu_decode_in_subprocess:
        p.error(
            "--gpu-decode-in-subprocess is not supported with --arm "
            "rocm_video_decoders: RocmVideoDecoders' output must be used in the process "
            "that decodes it."
        )
    return cfg, args


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of one rank, launched with ``torchrun``."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname).1s] %(name)s: %(message)s"
    )
    cfg, args = parse_args(argv)
    if cfg.block_pyav:
        _block_pyav()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if cfg.cuda_max_connections:
        # Read when the CUDA context is created.
        os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(cfg.cuda_max_connections)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl",
        timeout=timedelta(minutes=20),
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    try:
        clips, num_classes = load_clips(
            args.manifest, cfg.model, args.data_dir, cfg.seed
        )
        result = run(dataclasses.replace(cfg, num_classes=num_classes), clips)
        if result is not None:
            keys = (
                "samples_per_s",
                "step_time_ms",
                "data_wait_fraction",
                "step_with_data_ready_ms",
            )
            print(
                json.dumps(
                    {
                        "arm": cfg.arm,
                        **{k: result[k] for k in keys},
                        "sys": result["sys"],
                    }
                )
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
