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

8 GPUs per host, Kinetics-400 clips (H.264, up to 720p) on local disk, 600
measured steps after 100 warmup steps per run, arms alternating within a job,
mean ± standard deviation over runs. ``% of model-only`` is the throughput as a
fraction of the ``synthetic`` arm's on the same host.

.. note::

   **Compare arms within a host only.** The two hosts have different GPUs
   (vendor and generation), and each was measured on one host. The AMD numbers
   use untuned ROCm defaults (library defaults, no kernel tuning, not
   profiled); neither host's model-only rate is a statement about that vendor's
   training performance. A host whose model is the bottleneck cannot show a
   gain from any loader.

VideoMAE ViT-B/16, NVIDIA H100 host:

.. code-block:: text

   arm                              samples/s    % of model-only   data wait   CPU %
   no loader (model only)          1,398 ± 4               100%       0.000          3.6
   cpu (64 decode threads/rank)      338 ± 2                24%       0.096         77.2
   nvdec (7 threads/rank)            359 ± 0                26%       0.591          6.5
   nvdec (28 threads/rank)           444 ± 1                32%       0.201         12.3

VideoMAE ViT-B/16, AMD MI300X host (read the note above):

.. code-block:: text

   arm                              samples/s    % of model-only   data wait   CPU %
   no loader (model only)          1,602 ± 34              100%       0.000          4.2
   cpu (96 decode threads/rank)      716 ± 4                45%       0.070         63.5

``CPU %`` is the CPU time of the trainer and loader processes as a percentage
of the host's CPUs. With VideoMAE's input, data loading is the bottleneck on
both hosts. On the NVIDIA host, the NVDEC arm with enough threads is 31% faster
than the CPU arm, at a sixth of its CPU. On the AMD host, the CPU arm with 96
decoding threads per rank reaches 45% of model-only. With R3D-18 (a light
model, 0.5 s windows), the AMD host is model-bound (the CPU arm within 2% of
model-only); on the NVIDIA host the CPU arm reaches 1,629 samples/s (47% of
model-only) and the NVDEC arm 1,807 with 14 threads per rank.

.. image:: ../../_static/data/example_benchmark_video_training_h100.png

.. image:: ../../_static/data/example_benchmark_video_training_mi300x.png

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
import contextlib
import csv
import ctypes
import dataclasses
import gc
import glob
import json
import logging
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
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
from spdl.source import DistributedRandomSampler
from torch.nn.parallel import DistributedDataParallel as DDP

_LG: logging.Logger = logging.getLogger(__name__)

ARMS: tuple[str, ...] = ("synthetic", "cpu", "nvdec")
"""The data-loading arms."""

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

_CPU_FILTER = (
    "{src},scale=w={w}:h={h}:flags=bilinear:in_color_matrix=bt709:in_range=tv:"
    "out_range=pc,crop=w={cw}:h={ch},format=pix_fmts=rgb24,buffersink"
)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_STEP_ANNOTATION = "benchmark_train_step"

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
    """``cpu``: decode concurrency in the loader subprocess; ``nvdec``: decoding
    threads in the trainer process."""
    block_pyav: bool = True
    """Make PyAV unimportable in the trainer and loader processes."""
    train_on_synthetic: bool = False
    """Diagnostic: load batches as usual, but train on one fixed batch."""
    profile: bool = False
    """Trace 30 steps of rank 0 with the PyTorch profiler."""
    cuda_max_connections: int = 0
    """Set ``CUDA_DEVICE_MAX_CONNECTIONS`` (0: CUDA's default)."""
    report_stats_interval: float = 20.0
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


def _fetch(index: int, *, clips: Sequence[Clip]) -> tuple[bytes, Clip]:
    clip = clips[index]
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
    # A pass-through filter keeps the frames' timestamps for the time window.
    frames = spdl.io.decode_packets(packets, filter_desc="null")
    frames = frames[_frame_indices(len(frames), cfg.num_frames, cfg.frame_stride)]
    h, w = _resize_size(clip, cfg)
    graph = spdl.io.FilterGraph(
        _CPU_FILTER.format(
            src=spdl.io.get_buffer_desc(codec), w=w, h=h, cw=cfg.width, ch=cfg.height
        )
    )
    graph.add_frames(frames)
    graph.flush()
    if (out := graph.get_frames()) is None:
        raise ValueError(f"{clip.path}: no frames in the window")
    hwc = spdl.io.to_torch(spdl.io.convert_frames(out))  # [T, h, w, 3]
    return hwc.permute(3, 0, 1, 2).contiguous(), clip.label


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
) -> Batch:
    """Batch, then copy to the GPU on ``stream``; the batch carries the event to
    wait for."""
    label = torch.tensor([lbl for _, lbl in items], dtype=torch.long).pin_memory()
    video = torch.stack([v for v, _ in items]).pin_memory()
    with torch.cuda.stream(stream):
        video = video.to(device, non_blocking=True).float().div_(255.0)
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

    def close(self) -> None:
        """Stop the pipeline."""
        if self.pipeline is not None:
            # Stopping also waits for the loader subprocess to exit, which can
            # take more than 30 seconds before it is terminated.
            self.pipeline.stop(timeout=60)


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
    source = spdl.source.utils.embed_shuffle(
        DistributedRandomSampler(len(clips), rank=rank, world_size=world_size)
    )
    backend = (
        PipelineBuilder()
        .add_source(source, continuous=True)
        .pipe(
            partial(_fetch, clips=clips),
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
        backend = backend.pipe(
            partial(_demux, bsf=None),
            concurrency=cfg.num_demux_threads,
            output_order="input",
            name="demux",
        ).add_sink(buffer_size=3)
        threads = max(cfg.num_fetch_threads, cfg.num_demux_threads)
    src = spdl.pipeline.run_pipeline_in_subprocess(
        backend.get_config(),
        num_threads=threads,
        mp_context="forkserver",
        report_stats_interval=cfg.report_stats_interval,
        initializer=partial(_init_worker, rank, log_path, cfg.block_pyav),
    )
    frontend = PipelineBuilder().add_source(src, continuous=True)
    if cfg.arm == "cpu":
        frontend = frontend.aggregate(cfg.batch_size, drop_last=True).pipe(
            partial(
                _collate_on_stream,
                device=device,
                stream=torch.cuda.Stream(device),
            ),
            name="collate_h2d",
        )
    else:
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
    pipeline = frontend.add_sink(buffer_size=5).build(
        num_threads=2, report_stats_interval=cfg.report_stats_interval
    )
    return Loader(_epochs(pipeline), pipeline)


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
        ncpu = os.cpu_count() or 1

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
}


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
    if values.get("arm", defaults.arm) not in ARMS:
        p.error(f"--arm must be one of {ARMS}")
    return BenchmarkConfig(**values), args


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
