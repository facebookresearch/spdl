# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native release contracts for caller-owned arena reservations.

These contracts only hold on a free-threaded interpreter, so this module is
built for the free-threaded Python variant only (see ``BUCK``). Keeping them out
of ``direct_output_test.py`` stops the GIL-enabled variants from registering
tests that can never run.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import sysconfig
import threading
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import CodeType
from typing import Any
from unittest.mock import patch

import spdl.pipeline as pipeline_module
import torch
from spdl.pipeline import (
    config,
    SharedMemorySegmentPool,
    StatsQueue,
    TaskStatsHook,
)
from spdl.pipeline._arena import _direct, _pool as pool_module
from spdl.pipeline._arena._direct import ArenaReservation

from ._defaults import _DefaultsTestCase


def _cpu_defaults() -> None:
    config.set_default_build_callback(None)
    config.set_default_background_tasks([])
    config.set_default_hook_class(TaskStatsHook)
    config.set_default_queue_class(StatsQueue)
    torch.set_num_threads(1)


class _NativeReleaseProbe:
    def __init__(self, pool: SharedMemorySegmentPool) -> None:
        self.pool = pool
        self.owner = pool._prepare_direct()
        self.done = threading.Event()
        self.snapshots: list[tuple[int, ...]] = []
        self._release = self.owner._release_export
        self._patch = patch.object(self.owner, "_release_export", self._observe)

    def __enter__(self) -> _NativeReleaseProbe:
        self._patch.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._patch.stop()

    def _observe(self, unit: int, side: int, name: str) -> None:
        self._release(unit, side, name)
        with self.pool._close_lock:
            native = sum(self.pool._mapping_exports.values())
        counts = self.owner.counts()
        _, producer, consumer, state = self.owner._record(unit)
        self.snapshots.append((unit, side, native, producer, consumer, state, *counts))
        if native == 0:
            self.done.set()


def _ft_code_receipt(module: Any, class_name: str) -> dict[str, Any]:
    path = Path(module.__file__)
    source = path.read_bytes()
    compiled = compile(source, module.__file__, "exec", optimize=sys.flags.optimize)
    class_code = next(
        value
        for value in compiled.co_consts
        if isinstance(value, CodeType) and value.co_name == class_name
    )
    methods = {}
    if class_name == "_DirectPool":
        names = ("reserve", "finish", "_release_export")
    elif class_name == "_PoolWriter":
        names = ("begin_unit",)
    else:
        names = ("__init__", "__setstate__", "close", "unlink")
    for name in names:
        expected = next(
            value
            for value in class_code.co_consts
            if isinstance(value, CodeType) and value.co_name == name
        )
        actual = getattr(getattr(module, class_name), name).__code__
        methods[name] = {
            "co_names": actual.co_names,
            "bytecode_sha256": hashlib.sha256(actual.co_code).hexdigest(),
            "matches_source": actual.co_code == expected.co_code
            and actual.co_names == expected.co_names
            and actual.co_consts == expected.co_consts,
        }
    cached = getattr(module, "__cached__", None)
    return {
        "source": str(path),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "cached": cached,
        "pyc_sha256": hashlib.sha256(Path(cached).read_bytes()).hexdigest()
        if cached and Path(cached).is_file()
        else None,
        "methods": methods,
    }


@unittest.skipUnless(
    sysconfig.get_config_var("Py_GIL_DISABLED") == 1,
    "native release contracts require a free-threaded build",
)
class DirectFreeThreadingContractTest(_DefaultsTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._receipt: dict[str, Any] = {"case": self.id(), "pid": os.getpid()}
        self._weak: dict[str, Any] = {}
        self.addCleanup(self._write_receipt)
        _cpu_defaults()
        self.assertEqual(sysconfig.get_config_var("Py_GIL_DISABLED"), 1)
        code = {
            "direct": _ft_code_receipt(_direct, "_DirectPool"),
            "pool": _ft_code_receipt(pool_module, "SharedMemorySegmentPool"),
            "ordinary_writer": _ft_code_receipt(pool_module, "_PoolWriter"),
        }
        native = importlib.import_module("spdl.io.lib._buffer")
        native_file = getattr(native, "__file__", None)
        image = Path(native_file or sys.executable)
        self._receipt.update(
            {
                "python": sys.version,
                "executable": sys.executable,
                "torch": torch.__version__,
                "Py_GIL_DISABLED": sysconfig.get_config_var("Py_GIL_DISABLED"),
                "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: None)(),
                "effective_code": code,
                "native_module_file": native_file,
                "native_module_origin": str(
                    getattr(getattr(native, "__spec__", None), "origin", None)
                ),
                "hashed_runtime_image": str(image),
                "runtime_image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "phases": [],
            }
        )
        for receipt in code.values():
            self.assertTrue(
                all(value["matches_source"] for value in receipt["methods"].values()),
                receipt,
            )
        self.assertEqual(pool_module._CTRL.size, 42)
        self.assertFalse(hasattr(pipeline_module, "ArenaAllocationTicket"))
        self.assertIs(pipeline_module.ArenaReservation, ArenaReservation)

    def _pool(self, count: int = 1) -> SharedMemorySegmentPool:
        pool = SharedMemorySegmentPool(65536, count, acquire_timeout=10)
        self._receipt["acquire_timeout"] = pool._acquire_timeout
        self._receipt["count"] = count
        self.addCleanup(pool.unlink)
        self.addCleanup(pool.close)
        return pool

    def _record(
        self, phase: str, pool: SharedMemorySegmentPool, probe: _NativeReleaseProbe
    ) -> None:
        with pool._close_lock:
            native = sum(pool._mapping_exports.values())
        self._receipt["phases"].append(
            {
                "phase": phase,
                "native_exports": native,
                "counts": probe.owner.counts(),
                "weak_live": {
                    name: ref() is not None for name, ref in self._weak.items()
                },
                "callback_snapshots": list(probe.snapshots),
            }
        )

    def _write_receipt(self) -> None:
        directory = Path("/tmp/track_a_FT_contract_receipts")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self._testMethodName}.{os.getpid()}.{time.time_ns()}.json"
        path.write_text(json.dumps(self._receipt, sort_keys=True, indent=2) + "\n")

    def _wait_native(
        self, pool: SharedMemorySegmentPool, probe: _NativeReleaseProbe
    ) -> None:
        done = probe.done.wait(timeout=pool._acquire_timeout)
        self._record("native_wait_finished", pool, probe)
        self.assertTrue(done, self._receipt)
        self.assertEqual(sum(pool._mapping_exports.values()), 0, self._receipt)
        self.assertTrue(probe.snapshots)

    def _admit(self, pool: SharedMemorySegmentPool, unit_number: int) -> None:
        start = time.monotonic()
        with pool.reserve() as unit:
            self.assertEqual(unit._unit, unit_number)
            ticket = unit.seal()
        pool.discard(ticket)
        self.assertLessEqual(time.monotonic() - start, pool._acquire_timeout)

    def test_explicit_memoryview_release_drives_native_reclaim(self) -> None:
        """Live byte aliases gate reuse until actual native release callbacks."""
        pool = self._pool()
        with _NativeReleaseProbe(pool) as probe:
            with pool.reserve() as unit:
                output = unit.allocate_bytes(32)
                output[:] = b"a" * 32
                producer = memoryview(output)
                ticket = unit.seal()
            output.release()
            with pool.recover(ticket) as batch:
                consumer = memoryview(batch)
            del output, batch, unit
            self._weak = {
                "producer": weakref.ref(producer),
                "consumer": weakref.ref(consumer),
            }
            probe.done.clear()
            self._record("both_live_after_logical_exit", pool, probe)
            self.assertEqual(sum(pool._mapping_exports.values()), 2)
            self.assertEqual(pool._reclaimed, 0)
            self.assertEqual(bytes(producer), b"a" * 32)
            self.assertEqual(bytes(consumer), b"a" * 32)
            producer.release()
            self._record("consumer_only", pool, probe)
            self.assertEqual(pool._reclaimed, 0)
            self.assertFalse(probe.done.is_set())
            consumer.release()
            self._wait_native(pool, probe)
            self.assertEqual(pool._reclaimed, 1)
            self._admit(pool, 1)
            self._record("next_admitted", pool, probe)

    def test_torch_storage_owners_release_only_at_actual_native_free(self) -> None:
        """Escaped Torch storage owners survive wrapper and logical-context release."""
        pool = self._pool()
        with _NativeReleaseProbe(pool) as probe:
            with pool.reserve() as unit:
                data = unit.allocate_bytes(1024 * torch.int64.itemsize)
                output = torch.frombuffer(data.obj, dtype=torch.int64)
                output.fill_(41)
                producer = output.untyped_storage()
                ticket = unit.seal()
            data.release()
            context = pool.recover(ticket)
            with context as batch:
                consumer_tensor = torch.frombuffer(
                    batch.obj, dtype=torch.int64
                ).detach()
                consumer = consumer_tensor.untyped_storage()
                batch.release()
                self.assertEqual(consumer_tensor.tolist(), [41] * 1024)
            self._weak = {
                "producer_tensor": weakref.ref(output),
                "producer_storage": weakref.ref(producer),
                "consumer_tensor": weakref.ref(consumer_tensor),
                "consumer_storage": weakref.ref(consumer),
            }
            del data, output, batch, consumer_tensor, context, unit
            probe.done.clear()
            self._record("storage_live_after_wrapper_exit", pool, probe)
            self.assertEqual(pool._reclaimed, 0)
            self.assertEqual(sum(pool._mapping_exports.values()), 2)
            del producer
            self._record("consumer_storage_live", pool, probe)
            self.assertEqual(pool._reclaimed, 0)
            self.assertFalse(probe.done.is_set())
            del consumer
            self._wait_native(pool, probe)
            self.assertEqual(pool._reclaimed, 1)
            self._admit(pool, 1)
            self._record("next_admitted", pool, probe)

    def test_completed_later_unit_waits_for_old_native_export(self) -> None:
        """Later units reclaim in FIFO order after the oldest native release."""
        pool = self._pool(2)
        with _NativeReleaseProbe(pool) as probe:
            aliases = []
            tickets = []
            for value in (b"a", b"b"):
                with pool.reserve() as unit:
                    output = unit.allocate_bytes(32)
                    output[:] = value * 32
                    ticket = unit.seal()
                output.release()
                with pool.recover(ticket) as batch:
                    aliases.append(memoryview(batch))
                tickets.append(ticket)
                del output, batch, unit
            self._weak = {
                "old": weakref.ref(aliases[0]),
                "later": weakref.ref(aliases[1]),
            }
            probe.done.clear()
            aliases[1].release()
            self._record("later_complete_old_live", pool, probe)
            self.assertEqual(pool._reclaimed, 0)
            self.assertEqual(probe.owner._record(tickets[1].unit)[1:3], (0, 0))
            self.assertEqual(probe.owner._record(tickets[1].unit)[3], _direct._CONSUMED)
            self.assertEqual(bytes(aliases[0]), b"a" * 32)
            self.assertFalse(probe.done.is_set())
            aliases[0].release()
            self._wait_native(pool, probe)
            self.assertEqual(probe.owner.counts(), (2, 2, 2, 2))
            self._admit(pool, 2)
            self._record("next_admitted", pool, probe)

    def test_native_free_does_not_finish_an_active_logical_claim(self) -> None:
        """An active logical claim gates admission even after native release."""
        pool = self._pool()
        with _NativeReleaseProbe(pool) as probe:
            with pool.reserve() as unit:
                output = unit.allocate_bytes(32)
                ticket = unit.seal()
            output.release()
            context = pool.recover(ticket)
            batch = context.__enter__()
            self._weak = {"consumer": weakref.ref(batch)}
            probe.done.clear()
            batch.release()
            self._wait_native(pool, probe)
            self.assertEqual(pool._reclaimed, 0)
            entered = threading.Event()
            original = pool._wait_space

            def wait(*args: Any, **kwargs: Any) -> Any:
                entered.set()
                return original(*args, **kwargs)

            with (
                patch.object(pool, "_wait_space", wait),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                pending = executor.submit(pool.reserve)
                self.assertTrue(entered.wait(timeout=pool._acquire_timeout))
                self.assertFalse(pending.done())
                self._record("native_zero_logical_claim_live", pool, probe)
                context.__exit__(None, None, None)
                next_unit = pending.result(timeout=pool._acquire_timeout)
                with next_unit:
                    self.assertEqual(next_unit._unit, 1)
            self._record("logical_exit_next_admitted", pool, probe)
