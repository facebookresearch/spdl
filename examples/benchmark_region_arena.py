# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

r"""Compare ordinary IPC with explicit caller-owned output arenas.

This benchmark shows how using a reusable shared-memory arena at a process
region's output boundary affects throughput, CPU time, and memory use. It runs
with ordinary IPC (``ipc``) or arena-backed transport (``pool`` or ``ring``).
Both arms use the same private CPU collation with ``torch.cat`` or
``torch.stack``, so only output transport changes. See
:ref:`transparent-region-arenas` for usage, ownership, and cleanup.

Run one CPU trial, for example::

    python benchmark_region_arena.py --transport ipc --size-mib 8 \
        --source-commit local --output ipc

Repeat in a fresh process with ``--transport pool --output pool``, keeping the
other settings identical. For the separate normalized pinned workflow, add
``--pin-memory --h2d`` to both arms on a CUDA-eligible consumer.

.. _region-arena-benchmark-results:

Measured output-transport comparisons
-------------------------------------

The table compares ordinary IPC and a shared segment pool on the output
boundary with the same float32 stack. It does not measure ring transport,
direct collation, or the effect of enabling pinning by itself.

.. image:: /_static/data/region_arena_object_results.png
   :alt: IPC and pool throughput, total process CPU and process-group PSS for
      separate CPU and normalized H2D workflows

These results were measured with SPDL 0.10.0, with Python 3.14 and the
free-threaded Python 3.14t (the two Python builds used the same packages).
The CPU workflow ran on a Linux host with an x86-64 server CPU; the
normalized H2D workflow ran on a host with NVIDIA H100 GPUs, using one GPU.
Absolute throughput depends on the environment (both arms are lower than in
earlier versions of this page, which used a different environment), so compare
the arms within one table.

.. csv-table:: Caller-owned output transport, Python 3.14, three paired process repetitions
   :header-rows: 1

   Workflow,MiB,IPC items/s,SD,Pool items/s,SD,Pool/IPC,IPC CPU ms/batch,Pool CPU ms/batch,IPC group PSS MiB,Pool group PSS MiB,IPC pin prep ms,Pool pin prep ms,IPC H2D ms,Pool H2D ms
   cpu,1,863.852,21.706,1017.510,42.264,1.178,3.188,2.726,1197.757,1199.966,N/A,N/A,N/A,N/A
   cpu,2,506.450,2.696,618.815,19.588,1.222,4.870,4.178,1226.860,1227.956,N/A,N/A,N/A,N/A
   cpu,4,283.084,4.868,378.278,11.160,1.336,7.898,6.882,1274.880,1277.852,N/A,N/A,N/A,N/A
   cpu,8,147.823,1.103,196.292,4.683,1.328,14.125,11.741,1378.456,1361.999,N/A,N/A,N/A,N/A
   cpu,16,87.160,1.423,120.225,1.117,1.379,23.953,15.482,1683.262,1603.823,N/A,N/A,N/A,N/A
   cpu,32,50.052,0.699,73.921,0.814,1.477,43.184,25.234,1832.626,1870.014,N/A,N/A,N/A,N/A
   cpu,64,24.747,0.192,38.702,0.343,1.564,84.014,48.273,2291.954,2475.897,N/A,N/A,N/A,N/A
   cpu,128,13.468,0.158,19.035,0.394,1.413,160.431,98.933,2527.950,2945.954,N/A,N/A,N/A,N/A
   cpu,256,6.843,0.140,10.046,0.140,1.468,307.830,195.904,3538.574,4782.715,N/A,N/A,N/A,N/A
   cpu,512,3.500,0.053,5.227,0.040,1.493,600.268,388.645,6948.162,8351.552,N/A,N/A,N/A,N/A
   cpu,1024,1.830,0.035,2.586,0.028,1.413,1155.696,804.367,12206.455,15389.421,N/A,N/A,N/A,N/A
   h2d,1,584.343,6.794,669.793,22.404,1.146,4.469,3.707,1274.754,1272.910,0.260,0.082,0.240,0.334
   h2d,2,243.995,3.143,283.346,3.412,1.161,8.137,6.812,1301.294,1297.253,0.357,0.083,0.169,0.215
   h2d,4,128.366,1.370,178.553,1.032,1.391,14.625,10.834,1353.977,1341.388,0.696,0.083,0.199,0.206
   h2d,8,62.308,1.602,91.903,1.314,1.475,28.698,20.213,1454.451,1428.427,1.404,0.089,0.296,0.283
   h2d,16,31.927,1.644,46.118,0.224,1.444,54.615,39.113,1695.102,1669.718,3.162,0.087,0.493,0.465
   h2d,32,13.538,0.146,16.310,0.153,1.205,128.237,105.131,1861.593,1920.666,7.038,0.079,0.879,0.842
   h2d,64,6.643,0.120,7.819,0.025,1.177,265.545,215.276,2469.794,2300.423,14.099,0.087,1.487,1.496
   h2d,128,3.256,0.007,3.823,0.013,1.174,541.745,459.807,2477.383,2909.955,28.052,0.081,2.723,2.739
   h2d,256,1.584,0.007,1.843,0.004,1.163,1125.249,991.610,3737.496,4998.979,55.782,0.099,5.186,5.202
   h2d,512,0.798,0.003,0.921,0.004,1.155,2309.566,2101.767,6126.977,8353.318,112.264,0.091,10.082,10.094
   h2d,1024,0.399,0.001,0.459,0.001,1.152,4794.779,4492.018,10932.883,16328.521,222.462,0.091,19.872,19.869

.. csv-table:: Caller-owned output transport, Python 3.14t (free-threaded), three paired process repetitions
   :header-rows: 1

   Workflow,MiB,IPC items/s,SD,Pool items/s,SD,Pool/IPC,IPC CPU ms/batch,Pool CPU ms/batch,IPC group PSS MiB,Pool group PSS MiB,IPC pin prep ms,Pool pin prep ms,IPC H2D ms,Pool H2D ms
   cpu,1,1149.108,17.705,1410.028,15.365,1.227,2.927,2.609,1438.685,1407.858,N/A,N/A,N/A,N/A
   cpu,2,567.655,3.739,730.183,33.595,1.286,4.673,4.090,1471.504,1441.513,N/A,N/A,N/A,N/A
   cpu,4,296.552,6.767,433.312,56.397,1.461,7.721,6.612,1518.080,1497.099,N/A,N/A,N/A,N/A
   cpu,8,150.465,0.718,193.177,3.659,1.284,14.220,11.801,1640.848,1601.864,N/A,N/A,N/A,N/A
   cpu,16,92.619,12.020,121.227,0.560,1.309,23.355,15.437,1901.820,1877.421,N/A,N/A,N/A,N/A
   cpu,32,51.057,1.023,74.313,0.627,1.455,42.439,25.538,2008.709,2099.481,N/A,N/A,N/A,N/A
   cpu,64,25.714,0.884,37.728,0.956,1.467,83.742,50.586,2555.826,2727.569,N/A,N/A,N/A,N/A
   cpu,128,13.452,0.263,18.604,0.282,1.383,160.784,98.985,2842.701,3310.225,N/A,N/A,N/A,N/A
   cpu,256,6.923,0.162,9.846,0.061,1.422,304.473,192.249,4132.825,5216.724,N/A,N/A,N/A,N/A
   cpu,512,3.709,0.025,5.210,0.084,1.405,571.579,389.459,6959.045,8559.093,N/A,N/A,N/A,N/A
   cpu,1024,1.872,0.020,2.497,0.027,1.334,1174.566,831.221,12232.096,15400.728,N/A,N/A,N/A,N/A
   h2d,1,838.317,42.571,1204.823,2.410,1.437,3.750,2.900,1397.870,1376.972,0.178,0.006,0.134,0.135
   h2d,2,252.517,1.820,302.566,3.101,1.198,7.934,6.556,1408.954,1398.377,0.297,0.008,0.159,0.167
   h2d,4,131.106,16.109,181.529,0.875,1.385,14.768,10.536,1445.294,1444.323,0.638,0.008,0.206,0.208
   h2d,8,60.919,1.375,90.926,1.003,1.493,29.713,20.315,1544.769,1562.473,1.368,0.009,0.307,0.292
   h2d,16,32.366,2.905,46.237,0.407,1.429,54.984,39.649,1791.513,1767.259,3.157,0.011,0.519,0.484
   h2d,32,13.534,0.077,16.327,0.045,1.206,130.956,104.941,1913.266,2029.140,6.959,0.014,0.893,0.863
   h2d,64,6.508,0.032,7.792,0.035,1.197,270.684,221.612,2407.674,2355.551,14.186,0.018,1.502,1.510
   h2d,128,3.243,0.013,3.794,0.022,1.170,549.131,461.666,2574.890,3101.849,28.238,0.023,2.742,2.760
   h2d,256,1.603,0.019,1.853,0.010,1.156,1125.685,988.458,3839.740,5193.995,55.265,0.029,5.212,5.219
   h2d,512,0.800,0.004,0.931,0.005,1.164,2314.184,2079.526,6143.549,8735.848,110.647,0.035,10.104,10.111
   h2d,1024,0.400,0.002,0.461,0.003,1.150,4822.260,4482.010,11123.674,16393.061,222.522,0.039,19.878,19.882

**Column legend.** Items/s divides verified batches by summed timed epoch
durations, including generation, collation, transport, restoration, and full
value checks, but not setup, warmup, or teardown. SD is the sample standard
deviation across three fresh paired trials, not a confidence interval;
Pool/IPC is the ratio of mean throughput.

CPU rows use unpinned transport with host-to-device transfer off. In the
separate H2D workflow the IPC consumer normalizes input with ``pin_memory()``,
which may allocate a timed host copy; the pool uses registered shared backing.
Only output is pinned. CPU producers remain CUDA-uninitialized. Pin prep and
H2D are mean helper wall times per batch. H2D includes traversal, checks, and
synchronization, not pure DMA; full CPU and GPU-return value checks are in the
epoch time, outside the transfer helper. Overlapping phases are not additive.
``N/A`` means pinning or transfer was not run.

Group CPU sums the main process and both reported workers over the enclosing
interval, including possible prefetch and between-epoch work, then divides by
verified batches. Helper processes are excluded. Group PSS is the mean peak
of simultaneous process-group samples taken every 100 ms, not a sum of
independent peaks or an atomic peak. Cgroup memory is separate and may include
other work. Configured payload capacity excludes control and header mappings
and is not residency. Unavailable telemetry is not reported as zero.

What these examples show
~~~~~~~~~~~~~~~~~~~~~~~~

- In every one of the 22 measured cells, on both Python builds, each pool trial
  was faster than each IPC trial. On Python 3.14, CPU-transport throughput is
  1.178 to 1.564 times IPC (highest at 64 MiB) with 0.575 to 0.871 times the
  CPU per batch. In the normalized pinned/H2D workflow throughput is 1.146 to
  1.475 times IPC (highest at 8 MiB) with 0.704 to 0.937 times the CPU per
  batch. From 32 MiB up, the H2D gain is smaller (1.15 to 1.21 times).
  Python 3.14t gives similar ratios (CPU transport 1.227 to 1.467 times,
  H2D 1.150 to 1.493 times).
- The cost is memory at large batches. Up to 32 MiB, group PSS differs by at
  most about 6% in both workflows. From 128 MiB up, pool is higher: on Python
  3.14, for CPU transport 16.5% to 35.2% (26.1% at 1024 MiB, 15389.421 versus
  12206.455 MiB), and for H2D 17.5% to 49.4%.
- With normalized H2D at 1 GiB, IPC pin preparation is 222.462 ms/batch versus
  0.091 ms for pool on Python 3.14, while the transfer helper is 19.872 and
  19.869 ms. This is a staging-policy workflow comparison, not a pure
  device-transfer gain.
- Three repetitions on one host do not establish statistical significance, an
  all-workload speedup or a training/fleet-cost conclusion; retain the sample SD
  and memory tradeoff. The 1 GiB cells ran only three to five epochs.

Measurement configuration
~~~~~~~~~~~~~~~~~~~~~~~~~

The 132 measured trials per Python build used float32 stack, two workers,
one-item boundary buffering, two pool slots per worker, four parts and sixteen
rows. Each trial checked one excluded warmup and measured at least three epochs
of eight batches for a minimum 15-second enclosing interval. Sizes were powers
of two from 1 to 1024 MiB. Arm order rotated across three fresh process pairs
on the same host. On Python 3.14, the CPU and normalized-H2D populations
contain 201,056 and 107,248 fully verified measured batches respectively
(242,664 and 144,088 on Python 3.14t).

The synthetic payloads use no data-storage service. Full values are checked,
not serialized in the timing receipts. These results describe the measured
revision; later edits to the example are not new measurements. Absolute
throughput is not directly comparable to the direct-collation example, which
has a different input-generation and verification workload.


"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import multiprocessing as mp
import os
import platform
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from spdl.io import transfer_tensor_h2d
from spdl.pipeline import (
    build_pipeline,
    PipelineBuilder,
    SharedMemoryRingBuffer,
    SharedMemorySegmentPool,
)
from spdl.pipeline.defs import MAIN_PROCESS, ProcessPoolExecutorConfig

__all__ = ["make_parts", "worker", "verify_batch", "run_epoch", "run_benchmark", "main"]


@dataclass(frozen=True)
class _Batches:
    count: int

    def __iter__(self) -> Iterator[int]:
        yield from range(self.count)


def make_parts(
    index: int, *, parts: int, rows: int, columns: int, dtype: str
) -> list[torch.Tensor]:
    """Create fresh deterministic CPU inputs for an ordinary collation stage.

    Args:
        index: Batch identifier, used in each part's repeated value.
        parts: Positive number of input tensors.
        rows: Positive rows per part.
        columns: Positive columns per part.
        dtype: ``float16``, ``float32``, ``float64`` or ``uint8``.

    Returns:
        Fresh tensors, with part ``i`` filled by ``(index + i) % 251``.
        For example, ``make_parts(7, parts=2, rows=2, columns=3, dtype="uint8")``
        creates two 2-by-3 inputs without caching another batch's data.
    """
    if min(parts, rows, columns) <= 0 or dtype not in (
        "float16",
        "float32",
        "float64",
        "uint8",
    ):
        raise ValueError("Positive dimensions and a supported CPU dtype are required")
    return [
        torch.full((rows, columns), (index + part) % 251, dtype=getattr(torch, dtype))
        for part in range(parts)
    ]


def worker(
    index: int, *, parts: int, rows: int, columns: int, dtype: str, op: str
) -> dict[str, Any]:
    """Collate a fresh private CPU batch, identically for every transport arm.

    Args:
        index: Unique batch identifier.
        parts: Input tensor count.
        rows: Rows in each part.
        columns: Columns in each part.
        dtype: Supported CPU dtype name.
        op: ``cat`` or ``stack``, using the ordinary allocating Torch operation.

    Returns:
        Identifier, normal collated tensor, actual producer PID and observed
        CPU-only producer state. For example, ``worker(7, parts=2, rows=2,
        columns=3, dtype="float32", op="cat")`` creates a 4-by-3 tensor.
        No destination reservation, ``out=`` or allocation ticket is involved.
    """
    inputs = make_parts(index, parts=parts, rows=rows, columns=columns, dtype=dtype)
    if op == "cat":
        value = torch.cat(inputs)
    elif op == "stack":
        value = torch.stack(inputs)
    else:
        raise ValueError("Operation must be cat or stack")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU region producer unexpectedly initialized CUDA")
    return {
        "index": index,
        "value": value,
        "producer_pid": os.getpid(),
        "producer_cuda_initialized": False,
    }


def verify_batch(
    batch: dict[str, Any], args: argparse.Namespace, value: torch.Tensor | None = None
) -> torch.Tensor:
    """Reconstruct and verify the entire received CPU batch, shape, dtype and proof.

    Args:
        batch: Ordinary result dictionary from :py:func:`worker`.
        args: Parts, rows, columns, dtype and operation dimensions.
        value: Optional prepared pinned tensor; otherwise validate the received tensor.

    Returns:
        The independently reconstructed expected tensor, for optional full-value
        GPU verification. ``verify_batch(worker(...), args)`` verifies a complete
        batch; this work remains inside the measured epoch.

    Raises:
        RuntimeError: Any value, shape, dtype or CPU producer evidence differs.
    """
    if (
        batch.get("producer_cuda_initialized") is not False
        or type(batch.get("producer_pid")) is not int
    ):
        raise RuntimeError("Region result lacks actual CPU producer evidence")
    inputs = make_parts(
        batch["index"],
        parts=args.parts,
        rows=args.rows,
        columns=args.columns,
        dtype=args.dtype,
    )
    expected = torch.cat(inputs) if args.op == "cat" else torch.stack(inputs)
    actual = batch["value"] if value is None else value
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or not torch.equal(actual, expected)
    ):
        raise RuntimeError("Region collation content/shape/dtype mismatch")
    return expected


def _prepare(
    value: torch.Tensor, args: argparse.Namespace, warmup: bool
) -> tuple[torch.Tensor, float, bool]:
    if not args.pin_memory:
        return value, 0.0, False
    start = time.perf_counter()
    original = value.data_ptr()
    if args.transport == "ipc":
        value = value.pin_memory()
    elif not value.is_pinned():
        raise RuntimeError("Requested pinned arena restored unpinned storage")
    if not value.is_pinned():
        raise RuntimeError("Public pin normalization did not produce pinned storage")
    elapsed = time.perf_counter() - start
    copied = value.data_ptr() != original
    if warmup:
        alias = value.pin_memory()
        if alias.data_ptr() != value.data_ptr():
            raise RuntimeError("Prepared pinned storage was not reused by pin_memory")
    return value, elapsed, copied


def run_epoch(
    pipeline: Any, args: argparse.Namespace, *, warmup: bool = False
) -> dict[str, Any]:
    """Consume and fully verify one epoch with explicitly scoped public preparation.

    Args:
        pipeline: Started public pipeline producing ordinary collated batches.
        args: Count, dimensions, transport, pinning and optional H2D controls.
        warmup: Check pin alias identity in the excluded warmup only.

    Returns:
        Epoch/first-result wall time, actual checked batch and producer PID counts,
        public pin-preparation time, observed normalization-copy count and optional
        H2D helper time. Use ``run_epoch(pipeline, args)`` for a timed epoch.
        CPU reconstruction and GPU return-value verification are included in epoch
        time; H2D helper time includes public completion, not pure DMA bandwidth.
    """
    start, first = time.perf_counter(), None
    seen: set[int] = set()
    producers: set[int] = set()
    pin_s, h2d_s, copied = 0.0, 0.0, 0
    for batch in pipeline.get_iterator(timeout=120):
        if first is None:
            first = time.perf_counter()
        index = batch["index"]
        if index in seen:
            raise RuntimeError("Region benchmark duplicate batch")
        value, preparation, normalized_copy = _prepare(batch["value"], args, warmup)
        expected = verify_batch(batch, args, value)
        seen.add(index)
        producers.add(batch["producer_pid"])
        pin_s += preparation
        copied += int(normalized_copy)
        if args.h2d:
            before = time.perf_counter()
            device = transfer_tensor_h2d(value, num_caches=0)
            torch.cuda.synchronize()
            h2d_s += time.perf_counter() - before
            if not torch.equal(device.cpu(), expected):
                raise RuntimeError("Public H2D whole-value mismatch")
            del device
        del batch, value, expected
    if seen != set(range(args.batches)) or first is None:
        raise RuntimeError("Region benchmark missing or extra batches")
    return {
        "elapsed_s": time.perf_counter() - start,
        "first_result_s": first - start,
        "items": len(seen),
        "producer_pids": sorted(producers),
        "pin_prepare_s": pin_s if args.pin_memory else None,
        "pin_checked_batches": len(seen) if args.pin_memory else 0,
        "normalization_copied_batches": copied,
        "h2d_helper_s": h2d_s if args.h2d else None,
    }


def _initializer(pids: Any) -> None:
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU producer initializer unexpectedly initialized CUDA")
    pids.put(os.getpid())


def _cpu(pid: int) -> tuple[int, float] | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19]), (int(fields[11]) + int(fields[12])) / os.sysconf(
            "SC_CLK_TCK"
        )
    except (OSError, ValueError, IndexError):
        return None


def _worker_cpu(
    before: list[tuple[int, float] | None], after: list[tuple[int, float] | None]
) -> float | None:
    if any(value is None for value in before + after):
        return None
    total = 0.0
    for old, new in zip(before, after, strict=True):
        assert old is not None and new is not None
        if old[0] != new[0]:
            raise RuntimeError(
                "Reported worker PID identity changed during measurement"
            )
        total += new[1] - old[1]
    return total


def _pss(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _cgroup() -> Path | None:
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                path = (
                    Path("/sys/fs/cgroup")
                    / line.split("::", 1)[1].lstrip("/")
                    / "memory.current"
                )
                if path.is_file():
                    return path
    except OSError:
        return None
    return None


class _MemorySampler:
    def __init__(self, pids: list[int]) -> None:
        self.pids = pids
        self.group_pss_peak_bytes: int | None = None
        self.cgroup_peak_bytes: int | None = None
        self.samples = 0
        self._path = _cgroup()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        values = [_pss(pid) for pid in self.pids]
        if all(value is not None for value in values):
            self.group_pss_peak_bytes = max(
                self.group_pss_peak_bytes or 0,
                sum(value for value in values if value is not None),
            )
        if self._path is not None:
            try:
                value = int(self._path.read_text())
                self.cgroup_peak_bytes = max(self.cgroup_peak_bytes or 0, value)
            except (OSError, ValueError):
                pass
        self.samples += 1

    def _run(self) -> None:
        while not self._stop.wait(0.1):
            self._sample()

    def __enter__(self) -> _MemorySampler:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def _retire_caller_arenas(
    arenas: tuple[object, ...], primary: BaseException | None = None
) -> None:
    failure = primary
    for arena in arenas:
        assert isinstance(arena, (SharedMemorySegmentPool, SharedMemoryRingBuffer))
        try:
            arena.close()
            arena.unlink()
        except Exception as error:
            if failure is None:
                failure = error
            else:
                failure.add_note(f"Caller arena cleanup also failed: {error!r}")
    if primary is None and failure is not None:
        raise failure


def _arena_objects(args: argparse.Namespace) -> tuple[object, ...]:
    if args.transport == "ipc":
        return ()
    unit = (args.size_mib << 20) * args.buffer_size + 4096
    objects: list[object] = []
    try:
        for _ in range(args.workers):
            arena = (
                SharedMemorySegmentPool(
                    unit, args.slots, acquire_timeout=30, pin_memory=args.pin_memory
                )
                if args.transport == "pool"
                else SharedMemoryRingBuffer(
                    unit * args.slots, acquire_timeout=30, pin_memory=args.pin_memory
                )
            )
            objects.append(arena)
        return tuple(objects)
    except BaseException as error:
        _retire_caller_arenas(tuple(objects), error)
        raise


def _close_caller_arenas(arenas: tuple[object, ...], pids: list[int]) -> None:
    if not arenas:
        return
    if os.name != "posix" or len(set(pids)) != len(arenas) or len(pids) != len(arenas):
        raise RuntimeError("Worker reap cannot be confirmed; caller arenas retained")
    for pid in pids:
        if type(pid) is not int or pid <= 0:
            raise RuntimeError("Invalid worker PID; caller arenas retained")
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        except OSError as error:
            raise RuntimeError(
                f"Worker PID {pid} reap cannot be confirmed; caller arenas retained"
            ) from error
        raise RuntimeError(f"Worker PID {pid} still exists; caller arenas retained")
    _retire_caller_arenas(arenas)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run one borrowed output-arena trial with matched ordinary CPU collation.

    Args:
        args: CLI dimensions, public IPC/pool/ring choice, repetition/time bounds
            and optional pinned H2D workflow. ``runs`` counts timed epochs, not
            independent trials; obtain an equivalent Namespace through :py:func:`main`.

    Returns:
        Fully checked timing, main/all-reported-worker CPU, sampled group PSS and
        separate cgroup memory. One warmup is excluded. For comparison, repeat
        fresh invocations with identical dimensions/resources and rotate arm order.
        This entrypoint never launches infrastructure jobs or performance sweeps.
    """
    if args.transport != "ipc" and os.name != "posix":
        raise ValueError("Caller-owned arena trials require POSIX worker PID checks")
    if (
        args.parts * args.rows * args.columns * getattr(torch, args.dtype).itemsize
        != args.size_mib << 20
    ):
        raise ValueError("Dimensions do not match configured output byte size")
    context = mp.get_context("spawn")
    reports = context.Queue(args.workers)
    arenas: tuple[object, ...] = ()
    pids: list[int] = []
    pipeline = None
    build_attempted = False
    primary: BaseException | None = None
    try:
        arenas = _arena_objects(args)
        config = (
            PipelineBuilder()
            .add_source(_Batches(args.batches), continuous=True)
            .to(
                ProcessPoolExecutorConfig(
                    max_workers=args.workers,
                    mp_context="spawn",
                    initializer=_initializer,
                    initargs=(reports,),
                ),
                buffer_size=args.buffer_size,
            )
            .pipe(
                partial(
                    worker,
                    parts=args.parts,
                    rows=args.rows,
                    columns=args.columns,
                    dtype=args.dtype,
                    op=args.op,
                )
            )
            .to(
                MAIN_PROCESS,
                buffer_size=args.buffer_size,
                arena=(arenas[0] if len(arenas) == 1 else arenas) if arenas else None,
            )
            .add_sink(2)
            .get_config()
        )
        # Building a process region can start workers before it returns a Pipeline.
        build_attempted = True
        pipeline = build_pipeline(config, num_threads=3, max_failures=0)
        with pipeline.auto_stop():
            pids = [int(reports.get(timeout=120)) for _ in range(args.workers)]
            if len(set(pids)) != args.workers or os.getpid() in pids:
                raise RuntimeError("Worker initializer PID reports are not distinct")
            run_epoch(pipeline, args, warmup=True)
            before = [_cpu(pid) for pid in pids]
            main_start, wall_start = time.process_time(), time.perf_counter()
            epochs = []
            with _MemorySampler([os.getpid(), *pids]) as memory:
                while (
                    len(epochs) < args.runs
                    or time.perf_counter() - wall_start < args.duration_sec
                ):
                    epoch = run_epoch(pipeline, args)
                    if not set(epoch["producer_pids"]).issubset(pids):
                        raise RuntimeError(
                            "Stage PID does not match initializer reports"
                        )
                    epochs.append(epoch)
                live_cpu = _worker_cpu(before, [_cpu(pid) for pid in pids])
                main_cpu = time.process_time() - main_start
        seconds = sum(epoch["elapsed_s"] for epoch in epochs)
        items = args.batches * len(epochs)
        capacity = (
            0
            if args.transport == "ipc"
            else args.workers
            * args.slots
            * ((args.size_mib << 20) * args.buffer_size + 4096)
        )
        return {
            "source_commit": args.source_commit,
            "source_commit_scope": (
                "caller label; supplied metadata is not runtime authentication"
            ),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "workflow": "public-transparent-output-arena"
            if args.transport != "ipc"
            else "public-ordinary-ipc",
            "transport": args.transport,
            "op": args.op,
            "dtype": args.dtype,
            "workers": args.workers,
            "buffer_size": args.buffer_size,
            "slots": args.slots,
            "parts": args.parts,
            "rows": args.rows,
            "columns": args.columns,
            "actual_output_bytes": args.size_mib << 20,
            "epochs": len(epochs),
            "items": items,
            "verified_output_batches": items,
            "elapsed_s": seconds,
            "items_per_s": items / seconds,
            "output_bytes_per_s": items * (args.size_mib << 20) / seconds,
            "pipeline_epoch_elapsed_s": [epoch["elapsed_s"] for epoch in epochs],
            "first_result_s": [epoch["first_result_s"] for epoch in epochs],
            "main_cpu_s": main_cpu,
            "live_worker_cpu_s": live_cpu,
            "reported_worker_count": len(pids),
            "initializer_reported_worker_pids": pids,
            "group_pss_peak_bytes": memory.group_pss_peak_bytes,
            "cgroup_memory_peak_bytes": memory.cgroup_peak_bytes,
            "memory_samples": memory.samples,
            "configured_arena_payload_capacity_bytes": capacity,
            "pin_memory": args.pin_memory,
            "consumer_pin_prepare_s": sum(epoch["pin_prepare_s"] for epoch in epochs)
            if args.pin_memory
            else None,
            "consumer_pin_checked_batches": items if args.pin_memory else 0,
            "ipc_pin_normalization_copied_batches": sum(
                epoch["normalization_copied_batches"] for epoch in epochs
            ),
            "h2d_helper_s": sum(epoch["h2d_helper_s"] for epoch in epochs)
            if args.h2d
            else None,
            "h2d_verified_batches": items if args.h2d else 0,
            "all_producers_cuda_uninitialized": True,
            "timing_scope": (
                "fresh CPU parts/cat-or-stack, output transport, public pin preparation "
                "and whole-value verification; warmup excluded; H2D and GPU return "
                "verification included only when requested"
            ),
            "cpu_scope": (
                "main plus every initializer-reported live region worker; enclosing "
                "snapshots may include prefetch/between-epoch work; helper/"
                "resource-tracker processes excluded"
            ),
            "memory_scope": (
                "100ms sampled sum-of-process PSS peak for main/reported workers; "
                "separate cgroup view is not additive and may include other work"
            ),
            "capacity_scope": (
                "configured payload storage only; excludes control/header mappings; "
                "not physical residency"
            ),
            "pin_scope": (
                "IPC pin_memory normalization may allocate a timed host copy; arena "
                "pinning uses existing backend consumer behavior, not the same "
                "physical source allocation as IPC"
            ),
            "h2d_scope": (
                "public helper plus synchronize wall time, not pure DMA; CPU "
                "reconstruction and GPU-to-CPU whole-value verification are in epoch "
                "time, outside the helper field"
            ),
            "missing_telemetry": [
                "private transport copy/wait/fence counters",
                "exact occupancy peaks",
                "external registration byte counters",
            ],
        }
    except BaseException as error:
        primary = error
        raise
    finally:
        # The benchmark owns its public arena objects, not the pipeline. A
        # stopped continuous pipeline still owns prefetched restored batches, so
        # release it before retiring the storage those batches alias.
        pipeline = None
        gc.collect()
        try:
            if not build_attempted:
                _retire_caller_arenas(arenas, primary)
            elif len(pids) == args.workers:
                _close_caller_arenas(arenas, pids)
            # Once build was attempted, missing PID reports are not proof of reap.
        except Exception as failure:
            if primary is None:
                primary = failure
                raise
            primary.add_note(f"Caller arena cleanup also failed: {failure!r}")
        finally:
            try:
                reports.close()
                reports.join_thread()
            except Exception as failure:
                if primary is None:
                    raise
                primary.add_note(
                    f"Worker report queue cleanup also failed: {failure!r}"
                )


def _write(row: dict[str, Any], prefix: str) -> None:
    path = Path(prefix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(f"{path.name}.json").write_text(
        json.dumps(row, indent=2, sort_keys=True) + "\n"
    )
    flat = {
        key: json.dumps(value, sort_keys=True)
        if isinstance(value, (dict, list, tuple))
        else value
        for key, value in row.items()
    }
    with path.with_name(f"{path.name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat))
        writer.writeheader()
        writer.writerow(flat)
    print(json.dumps(row, sort_keys=True), flush=True)


def main(build_identity: dict[str, Any] | None = None) -> None:
    """Run one public IPC or transparent output-arena invocation and write receipts.

    Args:
        build_identity: Optional caller-supplied metadata with ``code_commit``
            source label. Recorded, not interpreted as hidden pipeline configuration.

    Returns:
        None. For example, ``python benchmark_region_arena.py --transport pool
        --size-mib 8 --source-commit local --output region`` compares ordinary
        collation via the public factory interface. Independent paired repeats
        and infrastructure allocation/launches remain the caller's responsibility.
    """
    parser = argparse.ArgumentParser(
        description="Public ordinary-collation IPC versus transparent output arenas"
    )
    parser.add_argument("--transport", choices=("ipc", "pool", "ring"), default="ipc")
    parser.add_argument("--op", choices=("cat", "stack"), default="stack")
    parser.add_argument(
        "--dtype", choices=("float16", "float32", "float64", "uint8"), default="float32"
    )
    for name, default in (
        ("size-mib", 8),
        ("workers", 2),
        ("buffer-size", 1),
        ("slots", 2),
        ("parts", 4),
        ("rows", 16),
        ("batches", 8),
        ("runs", 3),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--duration-sec", type=float, default=15)
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help=(
            "public consumer pinning; IPC normalization copy is timed; "
            "requires CUDA eligibility"
        ),
    )
    parser.add_argument(
        "--h2d",
        action="store_true",
        help=(
            "include public H2D helper/completion and whole GPU value verification; "
            "requires --pin-memory"
        ),
    )
    parser.add_argument(
        "--source-commit",
        required=build_identity is None,
        default=build_identity["code_commit"] if build_identity else None,
    )
    parser.add_argument("--output", default="region-results")
    args = parser.parse_args()
    if (
        min(
            args.size_mib,
            args.workers,
            args.buffer_size,
            args.slots,
            args.parts,
            args.rows,
            args.batches,
            args.runs,
        )
        <= 0
        or not math.isfinite(args.duration_sec)
        or args.duration_sec < 0
    ):
        parser.error("counts/sizes must be positive; duration finite and non-negative")
    denominator = args.parts * args.rows * getattr(torch, args.dtype).itemsize
    size = args.size_mib << 20
    if size % denominator or size < denominator:
        parser.error("output size must form whole columns for parts/rows/dtype")
    args.columns = size // denominator
    if args.h2d and not args.pin_memory:
        parser.error(
            "--h2d requires --pin-memory for the separate normalized pinned workflow"
        )
    if args.pin_memory and not torch.cuda.is_available():
        parser.error("--pin-memory requires a CUDA-eligible consumer")
    if (
        build_identity is not None
        and args.source_commit != build_identity["code_commit"]
    ):
        parser.error("--source-commit differs from the supplied build label")
    torch.set_num_threads(1)
    row = run_benchmark(args)
    if build_identity is not None:
        row["build_identity"] = build_identity
    _write(row, args.output)


if __name__ == "__main__":
    main()
