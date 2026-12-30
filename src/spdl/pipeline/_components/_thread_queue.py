# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Thread-backed pipeline handoff and optional background statistics."""

from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from spdl.pipeline._common._misc import create_task

from ._common import _periodic_dispatch, _ShieldedHook, StageInfo
from ._queue import AsyncQueue, QueuePerfStats, StatsQueue
from ._thread_stats import _ThreadQueueWithStats

# How often a waiting ``put`` checks whether its caller was cancelled. [second]
_PUT_POLL_INTERVAL = 0.1

__all__ = [
    "ThreadOutputQueue",
    "StatsThreadOutputQueue",
    "_make_thread_output_queue",
    "_resolve_thread_output_queue_selection",
    "ThreadOutputQueueConfig",
    "get_default_thread_output_queue_config",
    "set_default_thread_output_queue_config",
]


class ThreadOutputQueue(AsyncQueue):
    """A thread-backed sink with direct foreground reads and no statistics.

    Pass this class, or a subclass, as ``use_thread_output_queue`` to
    :py:meth:`~spdl.pipeline.PipelineBuilder.build` or
    :py:func:`~spdl.pipeline.build_pipeline`. An omitted or ``None`` selector
    uses :py:class:`~spdl.pipeline.config.ThreadOutputQueueConfig`; its initial
    configuration selects the stats-enabled thread sink. ``False`` explicitly
    keeps the async sink, and ``True`` selects the configured thread-output
    class. An explicit class takes priority over the configuration.
    Pass a class, not a prebuilt instance; the builder constructs the sink.

    Internal stage queues still use ``queue_class``. This plain sink does not
    collect statistics, require logging, or persist data. For optional
    background measurements and custom reporting, use
    :py:class:`~spdl.pipeline.StatsThreadOutputQueue`.

    Subclasses must accept the constructor keywords below and preserve bounded
    queue and lifecycle semantics. Override ``stage_hook`` to customize
    initialization/finalization. Classes passed through subprocess configuration
    must be importable and picklable, like other pipeline configuration classes.

    Args:
        info: Stage identity assigned by the builder.
        buffer_size: Maximum queued items; zero permits unbounded buffering.
        interval: Reporting interval supplied by the builder. This plain base
            ignores it; statistics-enabled subclasses may use it.

    Example::

        from spdl.pipeline import PipelineBuilder, ThreadOutputQueue

        pipeline = (
            PipelineBuilder()
            .add_source(range(100))
            .add_sink(8)
            .build(num_threads=2, use_thread_output_queue=ThreadOutputQueue)
        )
        with pipeline.auto_stop():
            for item in pipeline:
                print(item)

    Benchmark comparison
    --------------------

    The complete three-way comparison below measures foreground iterator
    handoff latency with SPDL 0.10.0 on a Linux host with an x86-64 server CPU,
    with CPython 3.14.11 and the free-threaded CPython 3.14.11 (3.14t). Lower is
    better.
    It compares ``use_thread_output_queue=False``, ``ThreadOutputQueue`` and
    ``StatsThreadOutputQueue`` using the same source-to-sink workload: 500
    integer items, buffer capacity 8, two configured executor workers and 20
    warmup items. Timed and untimed reads alternate, giving 240 observations
    per cell. The tables show the mean and the 99th percentile (p99), in
    microseconds. The benchmark also prints p50 and p95.

    .. list-table:: Foreground handoff latency on Python 3.14 (us)
       :header-rows: 1
       :widths: 10 15 15 15 15 15 15

       * - Foreground work (ms)
         - ``False`` mean
         - ``False`` p99
         - ``ThreadOutputQueue`` mean
         - ``ThreadOutputQueue`` p99
         - ``StatsThreadOutputQueue`` mean
         - ``StatsThreadOutputQueue`` p99
       * - 0
         - 75.9
         - 350.6
         - 51.1
         - 222.0
         - 64.7
         - 326.5
       * - 3
         - 148.4
         - 378.5
         - 114.9
         - 311.5
         - 152.6
         - 449.0
       * - 6
         - 119.9
         - 429.4
         - 53.3
         - 382.9
         - 79.0
         - 422.7
       * - 9
         - 136.6
         - 511.2
         - 35.8
         - 307.4
         - 37.4
         - 375.2
       * - 12
         - 30.0
         - 269.5
         - 11.5
         - 17.6
         - 25.6
         - 308.3
       * - 15
         - 34.6
         - 291.4
         - 12.5
         - 21.4
         - 16.5
         - 32.0
       * - 18
         - 18.5
         - 38.5
         - 13.4
         - 33.0
         - 17.3
         - 31.1
       * - 21
         - 24.4
         - 55.7
         - 20.0
         - 55.3
         - 19.4
         - 37.3
       * - 24
         - 24.6
         - 47.8
         - 17.5
         - 31.8
         - 21.7
         - 33.1
       * - 27
         - 26.7
         - 56.3
         - 13.0
         - 25.9
         - 22.1
         - 37.6
       * - 30
         - 26.9
         - 52.2
         - 17.8
         - 25.0
         - 23.5
         - 48.7

    .. list-table:: Foreground handoff latency on Python 3.14t, free-threaded (us)
       :header-rows: 1
       :widths: 10 15 15 15 15 15 15

       * - Foreground work (ms)
         - ``False`` mean
         - ``False`` p99
         - ``ThreadOutputQueue`` mean
         - ``ThreadOutputQueue`` p99
         - ``StatsThreadOutputQueue`` mean
         - ``StatsThreadOutputQueue`` p99
       * - 0
         - 44.3
         - 58.2
         - 27.8
         - 43.2
         - 30.1
         - 39.9
       * - 3
         - 11.5
         - 24.1
         - 8.8
         - 15.2
         - 11.4
         - 15.8
       * - 6
         - 13.9
         - 26.7
         - 10.1
         - 14.3
         - 13.1
         - 22.5
       * - 9
         - 14.7
         - 28.1
         - 10.7
         - 15.7
         - 14.4
         - 24.3
       * - 12
         - 15.5
         - 28.9
         - 13.0
         - 37.4
         - 15.3
         - 20.8
       * - 15
         - 19.6
         - 33.8
         - 13.0
         - 17.6
         - 16.7
         - 23.4
       * - 18
         - 18.5
         - 29.7
         - 13.4
         - 26.2
         - 18.1
         - 26.9
       * - 21
         - 21.6
         - 49.6
         - 15.2
         - 22.4
         - 19.0
         - 26.5
       * - 24
         - 22.0
         - 43.1
         - 15.5
         - 24.7
         - 20.2
         - 31.4
       * - 27
         - 23.1
         - 35.1
         - 16.6
         - 31.0
         - 20.9
         - 34.1
       * - 30
         - 29.0
         - 47.1
         - 17.9
         - 34.1
         - 22.2
         - 33.1

    On Python 3.14, ``ThreadOutputQueue`` has the lowest mean at all work
    settings but one (21 ms). On Python 3.14t, it has the lowest mean at all
    work settings, and the latency of all three variants is lower than on
    Python 3.14 at work settings up to 9 ms.

    Results are one full sweep per Python build, in the listed variant order at
    each work setting, not interleaved repeated trials. The foreground work is a
    CPU busy loop that contends for the GIL on Python 3.14, not GPU work. The
    timed operation is advancing a newly created pipeline iterator, not a bare
    queue call.
    The ``False`` control uses the built-in ``StatsQueue``/sync-mirror sink;
    both thread classes are selected explicitly. Internal queues/task hooks
    use ordinary defaults in all variants. The statistics class retains
    collection and its default final reporting callback; periodic reporting
    is disabled. P99 has few tail samples, and these lightweight results do
    not establish sustained-load, GPU-overlap or training performance.

    Reproduce the sweep with
    :py:mod:`spdl.examples.benchmark_thread_output_queue`::

        python -m spdl.examples.benchmark_thread_output_queue

    .. versionadded:: 0.9.0
    """

    def __init__(
        self, info: StageInfo, *, buffer_size: int = 1, interval: float = -1
    ) -> None:
        # The thread buffer owns storage/accounting instead of asyncio.Queue.
        self.info = info
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=buffer_size)

    async def put(self, item: object) -> None:
        """Enqueue an item, delegating full or unbounded queues to an executor.

        Args:
            item: The value to enqueue. A bounded queue with available capacity
                accepts it directly without an executor round trip.
        """
        if self._queue.maxsize > 0:
            try:
                self._queue.put_nowait(item)
                return
            except queue.Full:
                pass
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        try:
            await loop.run_in_executor(None, self._put_until_cancelled, item, cancelled)
        except asyncio.CancelledError:
            # The executor call still waits for space. Let it end, so that it does
            # not keep the executor, and so the shutdown of the event loop (for
            # example in `Pipeline.stop`), waiting until the queue is read.
            cancelled.set()
            raise

    def _put_until_cancelled(self, item: object, cancelled: threading.Event) -> None:
        while True:
            try:
                self._queue.put(item, timeout=_PUT_POLL_INTERVAL)
                return
            except queue.Full:
                if cancelled.is_set():
                    return

    async def get(self) -> object:
        """Wait for an item through an executor without blocking the event loop.

        Returns:
            The next queued value.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._queue.get)

    def get_nowait(self) -> object:
        """Return a queued value without waiting, raising queue.Empty if unavailable.

        Returns:
            The next queued value.
        """
        return self._queue.get_nowait()

    def empty(self) -> bool:
        """Return whether the underlying thread buffer is empty."""
        return self._queue.empty()

    def qsize(self) -> int:
        """Return the number of queued items."""
        return self._queue.qsize()

    @property
    def maxsize(self) -> int:
        """The configured item-capacity limit; zero means unbounded."""
        return self._queue.maxsize

    def full(self) -> bool:
        """Return whether the underlying thread buffer is full."""
        return self._queue.full()

    def put_nowait(self, item: object) -> None:
        """Enqueue without waiting, raising queue.Full when capacity is exhausted.

        Args:
            item: The value to enqueue.
        """
        self._queue.put_nowait(item)

    def task_done(self) -> None:
        """Acknowledge one previously enqueued item for join accounting."""
        self._queue.task_done()

    async def join(self) -> None:
        """Wait for every queued item to be acknowledged with task_done."""
        await asyncio.get_running_loop().run_in_executor(None, self._queue.join)


@dataclass(frozen=True, kw_only=True)
class ThreadOutputQueueConfig:
    """Process-local defaults for selecting the final pipeline sink.

    Configure the sink explicitly with
    :py:func:`~spdl.pipeline.config.set_default_thread_output_queue_config` rather than
    changing build-function keyword defaults. An omitted or ``None``
    ``use_thread_output_queue`` option uses ``enabled``. Explicit ``False``
    always keeps the async sink; ``True`` selects ``queue_class``; a caller's
    explicit queue class takes priority over this configuration.

    Configure defaults before building pipelines. Existing pipelines retain
    their queue instances. Internal stage queues and task hooks are independent.

    Example::

        from spdl.pipeline import StatsThreadOutputQueue
        from spdl.pipeline.config import (
            ThreadOutputQueueConfig,
            set_default_thread_output_queue_config,
        )

        set_default_thread_output_queue_config(
            ThreadOutputQueueConfig(
                enabled=True, queue_class=StatsThreadOutputQueue
            )
        )

    .. versionadded:: 0.9.0

    .. versionchanged:: 0.9.0
       The initial configuration enables the thread sink and uses
       :py:class:`~spdl.pipeline.StatsThreadOutputQueue` to preserve sink statistics.
    """

    enabled: bool = True
    """Whether omitted/None build options select the thread-backed sink."""

    queue_class: type[ThreadOutputQueue] = field(
        default_factory=lambda: StatsThreadOutputQueue
    )
    """The class used when the thread-backed sink is enabled without an explicit class."""


_DEFAULT_THREAD_OUTPUT_QUEUE_CONFIG: ThreadOutputQueueConfig | None = None


def get_default_thread_output_queue_config() -> ThreadOutputQueueConfig:
    """Return the immutable process-local thread-sink configuration.

    Returns:
        The installed configuration, or the initial configuration with
        ``enabled=True`` and :py:class:`~spdl.pipeline.StatsThreadOutputQueue`.

    .. versionadded:: 0.9.0
    """
    if _DEFAULT_THREAD_OUTPUT_QUEUE_CONFIG is None:
        return ThreadOutputQueueConfig()
    return _DEFAULT_THREAD_OUTPUT_QUEUE_CONFIG


def set_default_thread_output_queue_config(config: ThreadOutputQueueConfig) -> None:
    """Set explicit thread-sink defaults for subsequently built pipelines.

    Args:
        config: Immutable defaults. Configure them before building pipelines;
            already-built pipelines and explicit caller selections are unchanged.

    Raises:
        TypeError: If the configuration, enabled flag or queue class is invalid.

    .. seealso::

       :py:class:`~spdl.pipeline.config.ThreadOutputQueueConfig`
          Selection rules and a configuration example.

    .. versionadded:: 0.9.0
    """
    if not isinstance(config, ThreadOutputQueueConfig):
        raise TypeError("config must be ThreadOutputQueueConfig")
    if not isinstance(config.enabled, bool):
        raise TypeError("enabled must be bool")
    if not isinstance(config.queue_class, type) or not issubclass(
        config.queue_class, ThreadOutputQueue
    ):
        raise TypeError("queue_class must inherit ThreadOutputQueue")
    global _DEFAULT_THREAD_OUTPUT_QUEUE_CONFIG
    _DEFAULT_THREAD_OUTPUT_QUEUE_CONFIG = config


def _resolve_thread_output_queue_selection(
    selection: bool | type[ThreadOutputQueue] | None,
) -> bool | type[ThreadOutputQueue]:
    """Resolve an omitted selector in the calling build/worker environment."""
    if selection is None:
        return get_default_thread_output_queue_config().enabled
    return selection


def _make_thread_output_queue(
    info: StageInfo,
    buffer_size: int,
    selection: bool | type[ThreadOutputQueue],
    interval: float,
) -> ThreadOutputQueue:
    """Instantiate an explicit class or the configured True default."""
    cls = (
        get_default_thread_output_queue_config().queue_class
        if selection is True
        else selection
    )
    if not isinstance(cls, type) or not issubclass(cls, ThreadOutputQueue):
        raise TypeError(
            "use_thread_output_queue must be bool or a ThreadOutputQueue class"
        )
    return cls(info, buffer_size=buffer_size, interval=interval)


class StatsThreadOutputQueue(ThreadOutputQueue):
    """A thread sink with background statistics and overridable reporting hooks.

    Select this class explicitly with ``use_thread_output_queue`` in
    :py:meth:`~spdl.pipeline.PipelineBuilder.build` or
    :py:func:`~spdl.pipeline.build_pipeline`. Foreground operations capture
    numeric observations; background batches update statistics. No storage
    backend is required. The default callbacks use Python logging; subclasses
    can instead keep packets in memory, display them, or send them to an
    application-owned destination. See
    :py:class:`~spdl.pipeline.ThreadOutputQueue` for class selection and the
    subclass constructor contract.

    Args:
        info: Stage identity assigned by the builder.
        buffer_size: Maximum queued items; zero permits unbounded buffering.
        interval: Positive seconds between interval callbacks. Nonpositive values
            disable interval reports, not collection or the final callback.

    Example without logging or a storage backend::

        from collections import deque
        from spdl.pipeline import (
            AsyncQueue,
            PipelineBuilder,
            QueuePerfStats,
            StatsThreadOutputQueue,
        )

        packets = deque(maxlen=100)

        class MyStatsSink(StatsThreadOutputQueue):
            async def interval_stats_callback(self, stats: QueuePerfStats) -> None:
                packets.append(stats)

            async def final_stats_callback(self, stats: QueuePerfStats) -> None:
                packets.append(stats)

        pipeline = (
            PipelineBuilder()
            .add_source(range(100))
            .add_sink(8)
            .build(
                num_threads=2,
                queue_class=AsyncQueue,
                task_hook_factory=lambda _: [],
                use_thread_output_queue=MyStatsSink,
                report_stats_interval=5,
            )
        )
        with pipeline.auto_stop():
            for item in pipeline:
                print(item)

    The example disables statistics on internal queues and task hooks; those
    choices are independent of the final sink's callbacks. A nonpositive
    ``report_stats_interval`` disables interval reports, not collection or the
    final callback. Changing logger levels does not disable measurement. Select
    :py:class:`~spdl.pipeline.ThreadOutputQueue` to avoid sink tracking entirely.

    Callbacks run on the background event loop. Keep their work bounded and avoid
    blocking that loop. They must terminate; finalization waits for the final
    callback. Classes passed through subprocess configuration must be importable
    and picklable, like other pipeline configuration classes.

    Reporting covers the producer-stage window. Items buffered when that stage
    finishes remain readable, but those later reads do not extend the final
    measurement window. ``num_items`` counts queue removals during that window,
    including cleanup drains, not necessarily batches consumed by a training loop.
    Overflow of bounded numeric capture marks statistics unavailable and
    suppresses invalid reports with a diagnostic instead of blocking data or
    silently biasing percentiles. Counter-allocation exhaustion also disables
    reporting. Unexpected aggregation errors propagate through the collector
    and stage finalization rather than silently discarding stage metrics.

    This customization does not change stage execution or serialization.
    Measure the intended workload before choosing an implementation.

    Benchmark comparison
    --------------------

    The complete three-way comparison below measures foreground iterator
    handoff latency with SPDL 0.10.0 on a Linux host with an x86-64 server CPU,
    with CPython 3.14.11 and the free-threaded CPython 3.14.11 (3.14t). Lower is
    better.
    It compares ``use_thread_output_queue=False``, ``ThreadOutputQueue`` and
    ``StatsThreadOutputQueue`` using the same source-to-sink workload: 500
    integer items, buffer capacity 8, two configured executor workers and 20
    warmup items. Timed and untimed reads alternate, giving 240 observations
    per cell. The tables show the mean and the 99th percentile (p99), in
    microseconds. The benchmark also prints p50 and p95.

    .. list-table:: Foreground handoff latency on Python 3.14 (us)
       :header-rows: 1
       :widths: 10 15 15 15 15 15 15

       * - Foreground work (ms)
         - ``False`` mean
         - ``False`` p99
         - ``ThreadOutputQueue`` mean
         - ``ThreadOutputQueue`` p99
         - ``StatsThreadOutputQueue`` mean
         - ``StatsThreadOutputQueue`` p99
       * - 0
         - 75.9
         - 350.6
         - 51.1
         - 222.0
         - 64.7
         - 326.5
       * - 3
         - 148.4
         - 378.5
         - 114.9
         - 311.5
         - 152.6
         - 449.0
       * - 6
         - 119.9
         - 429.4
         - 53.3
         - 382.9
         - 79.0
         - 422.7
       * - 9
         - 136.6
         - 511.2
         - 35.8
         - 307.4
         - 37.4
         - 375.2
       * - 12
         - 30.0
         - 269.5
         - 11.5
         - 17.6
         - 25.6
         - 308.3
       * - 15
         - 34.6
         - 291.4
         - 12.5
         - 21.4
         - 16.5
         - 32.0
       * - 18
         - 18.5
         - 38.5
         - 13.4
         - 33.0
         - 17.3
         - 31.1
       * - 21
         - 24.4
         - 55.7
         - 20.0
         - 55.3
         - 19.4
         - 37.3
       * - 24
         - 24.6
         - 47.8
         - 17.5
         - 31.8
         - 21.7
         - 33.1
       * - 27
         - 26.7
         - 56.3
         - 13.0
         - 25.9
         - 22.1
         - 37.6
       * - 30
         - 26.9
         - 52.2
         - 17.8
         - 25.0
         - 23.5
         - 48.7

    .. list-table:: Foreground handoff latency on Python 3.14t, free-threaded (us)
       :header-rows: 1
       :widths: 10 15 15 15 15 15 15

       * - Foreground work (ms)
         - ``False`` mean
         - ``False`` p99
         - ``ThreadOutputQueue`` mean
         - ``ThreadOutputQueue`` p99
         - ``StatsThreadOutputQueue`` mean
         - ``StatsThreadOutputQueue`` p99
       * - 0
         - 44.3
         - 58.2
         - 27.8
         - 43.2
         - 30.1
         - 39.9
       * - 3
         - 11.5
         - 24.1
         - 8.8
         - 15.2
         - 11.4
         - 15.8
       * - 6
         - 13.9
         - 26.7
         - 10.1
         - 14.3
         - 13.1
         - 22.5
       * - 9
         - 14.7
         - 28.1
         - 10.7
         - 15.7
         - 14.4
         - 24.3
       * - 12
         - 15.5
         - 28.9
         - 13.0
         - 37.4
         - 15.3
         - 20.8
       * - 15
         - 19.6
         - 33.8
         - 13.0
         - 17.6
         - 16.7
         - 23.4
       * - 18
         - 18.5
         - 29.7
         - 13.4
         - 26.2
         - 18.1
         - 26.9
       * - 21
         - 21.6
         - 49.6
         - 15.2
         - 22.4
         - 19.0
         - 26.5
       * - 24
         - 22.0
         - 43.1
         - 15.5
         - 24.7
         - 20.2
         - 31.4
       * - 27
         - 23.1
         - 35.1
         - 16.6
         - 31.0
         - 20.9
         - 34.1
       * - 30
         - 29.0
         - 47.1
         - 17.9
         - 34.1
         - 22.2
         - 33.1

    On Python 3.14, ``ThreadOutputQueue`` has the lowest mean at all work
    settings but one (21 ms). On Python 3.14t, it has the lowest mean at all
    work settings, and the latency of all three variants is lower than on
    Python 3.14 at work settings up to 9 ms.

    Results are one full sweep per Python build, in the listed variant order at
    each work setting, not interleaved repeated trials. The foreground work is a
    CPU busy loop that contends for the GIL on Python 3.14, not GPU work. The
    timed operation is advancing a newly created pipeline iterator, not a bare
    queue call.
    The ``False`` control uses the built-in ``StatsQueue``/sync-mirror sink;
    both thread classes are selected explicitly. Internal queues/task hooks
    use ordinary defaults in all variants. The statistics class retains
    collection and its default final reporting callback; periodic reporting
    is disabled. P99 has few tail samples, and these lightweight results do
    not establish sustained-load, GPU-overlap or training performance.

    Reproduce the sweep with
    :py:mod:`spdl.examples.benchmark_thread_output_queue`::

        python -m spdl.examples.benchmark_thread_output_queue

    .. versionadded:: 0.9.0
    """

    def __init__(
        self, info: StageInfo, *, buffer_size: int = 1, interval: float = -1
    ) -> None:
        super().__init__(info, buffer_size=buffer_size, interval=interval)
        provider = _ThreadQueueWithStats(buffer_size)
        self._queue = provider
        self._stats_provider = provider
        self.interval = interval
        self._stats_logger = StatsQueue(info)

    @asynccontextmanager
    async def stage_hook(self) -> AsyncIterator[None]:
        """Own collection and reporting through stage completion and cancellation."""
        async with _ShieldedHook(self._collect_and_report()):
            yield

    @asynccontextmanager
    async def _collect_and_report(self) -> AsyncIterator[None]:
        provider = self._stats_provider
        await provider.start_stats()
        collector_done = asyncio.Event()
        collector = create_task(
            provider.collect_stats(collector_done),
            name=f"{self.info}_queue_collect_stats",
        )
        report_done = asyncio.Event()
        report = None
        if self.interval > 0:
            report = create_task(
                _periodic_dispatch(self._report_interval, report_done, self.interval),
                name=f"{self.info}_queue_periodic_report",
                log_cancelled=False,
            )
        try:
            yield
        finally:
            try:
                report_done.set()
                if report is not None:
                    await report
            finally:
                collector_done.set()
                await collector
            if provider.available:
                await self.final_stats_callback(provider.get_stats())

    async def _report_interval(self) -> None:
        if not self._stats_provider.available:
            return
        await self._stats_provider.flush_stats()
        if self._stats_provider.available:
            await self.interval_stats_callback(self._stats_provider.get_lap_stats())

    async def interval_stats_callback(self, stats: QueuePerfStats) -> None:
        """Handle one interval packet on the background loop.

        Args:
            stats: Completed interval statistics. The default logs them; override
                this method to choose a different destination without storage
                dependencies in the queue implementation.
        """
        self._stats_logger._log_stats(stats)

    async def final_stats_callback(self, stats: QueuePerfStats) -> None:
        """Handle the final producer-stage packet after pending samples are flushed.

        Args:
            stats: Completed cumulative stage-window statistics. The default
                logs them; override this method to retain or consume them.
        """
        self._stats_logger._log_stats(stats)
