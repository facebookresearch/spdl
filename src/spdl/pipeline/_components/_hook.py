# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, AsyncExitStack
from dataclasses import dataclass
from typing import Any, AsyncContextManager, TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from contextlib import _AsyncGeneratorContextManager

from spdl.pipeline._common._misc import create_task

from ._common import (
    _P2Percentile,
    _periodic_dispatch,
    _ShieldedHook,
    _StatsCounter,
    _time_str,
    StageInfo,
)

__all__ = [
    "_stage_hooks",
    "_task_hooks",
    "_time_str",
    "_StatsCounter",
    "TaskHook",
    "TaskStatsHook",
    "TaskPerfStats",
    "set_default_hook_class",
    "get_default_hook_class",
]

_LG: logging.Logger = logging.getLogger(__name__)


T = TypeVar("T")


class TaskHook(ABC):
    """Base class for hooks to be used in the pipeline.

    ``TaskHook`` can add custom actions when executing pipeline.
    It is useful for logging and profiling the pipeline execution.

    A hook consists of two async context managers. ``stage_hook`` and ``task_hook``.

    ``stage_hook`` is executed once when the pipeline is initialized and finalized.
    ``task_hook`` is executed for each task.

    The following diagram illustrates this.

    .. mermaid::

       flowchart TD
           subgraph TaskGroup[Tasks ]
               subgraph Task1[Task 1]
                   direction TB
                   s1["__aenter__() from task_hook()"] --> task1["task()"]
                   task1 --> e1["__aexit__() from task_hook()"]
                   e1 -.-> |"If task() succeeded, \\nand __aexit__() did not fail"| q1["Result Queued"]
               end
               subgraph ...
                   direction TB
                   foo[...]
               end
               subgraph TaskN[Task N]
                   direction TB
                   sN["__aenter__() from task_hook()"] --> taskN["task()"]
                   taskN --> eN["__aexit__() from task_hook()"]
                   eN -.-> |"If task() succeeded, \\nand __aexit__() did not fail"| qN["Result Queued"]
               end
           end
           StageStart["__aenter__() from stage_hook()"] --> TaskGroup
           TaskGroup --> StageComplete["__aexit__() from stage_hook()"]

    To add custom hook, subclass this class and override ``task_hook`` and
    optionally ``stage_hook`` method, and pass an instance to methods such as
    :py:meth:`spdl.pipeline.Pipeline.pipe`.

    .. tip::

       When implementing a hook, you can decide how to react to task/stage failure, by
       choosing the location of specific logics.

       See :py:obj:`contextlib.contextmanager` for detail, and
       :py:class:`spdl.pipeline.TaskStatsHook` for an example implementation.

       .. code-block:: python

          @asynccontextmanager
          async def stage_hook(self):
              # Add initialization logic here
              ...

              try:
                  yield
                  # Add logic that should be executed only when stage succeeds
                  ...
              except Exception as e:
                  # Add logic to react to specific exceptions
                  ...
              finally:
                  # Add logic that should be executed even if stage fails
                  ...

    .. important::

        When implementing a task hook, make sure that ``StopAsyncIteration``
        exception is not absorbed. Otherwise, if `pipe` is given an async generator
        the pipeline might run forever.

        .. code-block:: python

          @asynccontextmanager
          async def stage_hook(self):
              # Add initialization logic here
              ...

              try:
                  yield
                  # Add logic that should be executed only when stage succeeds
                  ...
              except StopAsyncIteration:
                  # When passing async generator to `pipe`, StopAsyncIteration is raised
                  # from inside and will be caught here.
                  # Do no absort it and propagate it to the other.
                  # Usually, you do not want to do anything here.
                  raise
              except Exception as e:
                  # Add logic to react to specific exceptions
                  ...
              finally:
                  # Add logic that should be executed even if stage fails
                  ...

    Args:
        name: The name of the stage. Assigned by :py:class:`~spdl.pipeline.PipelineBuilder`.

    """

    @asynccontextmanager
    async def stage_hook(self) -> AsyncIterator[None]:
        """Perform custom action when the pipeline stage is initialized and completed.

        .. important::

           This method has to be async context manager. So when overriding the method,
           make sure to use ``async`` keyword and ``@asynccontextmanager`` decorator.

           .. code-block:: python

              @asynccontextmanager
              async def stage_hook(self):
                  # Add custom logic here

        .. caution::

           If this hook raises an exception, the pipeline is aborted.
        """
        yield

    @abstractmethod
    @asynccontextmanager
    async def task_hook(self, input_item: Any = None) -> AsyncIterator[None]:
        """Perform custom action before and after task is executed.

        Args:
            input_item: The input data item being processed by this task.
                This allows hooks to inspect the input on failure.

        .. important::

           This method has to be async context manager. So when overriding the method,
           make sure to use ``async`` keyword and ``@asynccontextmanager`` decorator.

           .. code-block:: python

              @asynccontextmanager
              async def task_hook(self, input_item=None):
                  # Add custom logic here

        .. note::

           This method is called as part of the task.
           Even if this method raises an exception, the pipeline is not aborted.
           However, the data being processed is dropped.
        """
        yield


@asynccontextmanager
async def _enter_hook_contexts(
    hooks: Sequence[AsyncContextManager[None]],
) -> AsyncIterator[None]:
    async with AsyncExitStack() as stack:
        for hook in hooks:
            await stack.enter_async_context(hook)
        yield


def _stage_hooks(hooks: Sequence[TaskHook]) -> "_AsyncGeneratorContextManager[None]":
    raw: list[AsyncContextManager[None]] = [hook.stage_hook() for hook in hooks]

    if not all(hasattr(h, "__aenter__") and hasattr(h, "__aexit__") for h in raw):
        raise ValueError(
            "`stage_hook()` must return an object that has `__aenter__` and"
            " `__aexit__` method. "
            "Make sure that `stage_hook()` is decorated with `asynccontextmanager`."
        )

    # Shield enter/exit so stage finalization (e.g. final stats reporting) is not
    # lost when the pipeline is cancelled during shutdown.
    hs: list[AsyncContextManager[None]] = [_ShieldedHook(h) for h in raw]

    return _enter_hook_contexts(hs)


def _task_hooks(
    hooks: Sequence[TaskHook], input_item: Any = None
) -> "_AsyncGeneratorContextManager[None]":
    hs: list[AsyncContextManager[None]] = [hook.task_hook(input_item) for hook in hooks]

    if not all(hasattr(h, "__aenter__") or hasattr(h, "__aexit__") for h in hs):
        raise ValueError(
            "`task_hook()` must return an object that has `__aenter__` and"
            " `__aexit__` method. "
            "Make sure that `task_hook()` is decorated with `asynccontextmanager`."
        )

    return _enter_hook_contexts(hs)


@dataclass
class TaskPerfStats:
    """Performance statistics of a task measured by :py:class:`TaskStatsHook`.

    .. seealso::

       - :ref:`logging` explains how to export the runtime performance statistics.
       - :ref:`analysis` explains how to use the exported stats.
    """

    num_tasks: int
    """The number of tasks invoked."""

    num_failures: int
    """The number of tasks failed."""

    ave_time: float
    """The average execution time (in second) of successful tasks."""

    p90_time: float
    """The 90th percentile execution time (in second) of successful tasks."""

    p99_time: float
    """The 99th percentile execution time (in second) of successful tasks."""


class TaskStatsHook(TaskHook):
    """Track the task runtimes and success rate.

    .. seealso::

       - :ref:`logging` explains how to export the runtime performance statistics.
       - :ref:`analysis` explains how to use the exported stats.

    Args:
        info: The stage identity.
        interval: The interval (in second) to report the performance stats periodically.
            The default behavior is no periodic reporting.
    """

    def __init__(
        self,
        info: StageInfo,
        interval: float = -1,
    ) -> None:
        self.info = info
        self.interval = interval

        self.num_tasks = 0
        self.num_success = 0
        self.ave_time = 0.0
        self._p90 = _P2Percentile(90)
        self._p99 = _P2Percentile(99)
        # Lap percentiles are only reported, and so only tracked, per interval.
        self._lap: tuple[_P2Percentile, _P2Percentile] | None = (
            (_P2Percentile(90), _P2Percentile(99)) if interval > 0 else None
        )

        # For interval
        self._lap_t0 = 0.0
        self._lap_num_tasks = 0
        self._lap_num_success = 0
        self._lap_ave_time = 0.0

    @asynccontextmanager
    async def stage_hook(self) -> AsyncIterator[None]:
        """Track the stage runtime and log the task stats."""
        if self.interval > 0:
            self._lap_t0 = time.perf_counter()
            done = asyncio.Event()
            report = create_task(
                _periodic_dispatch(self._log_interval_stats, done, self.interval),
                name=f"{self.info}_periodic_report",
                log_cancelled=False,
            )

        try:
            yield
        finally:
            if self.interval > 0:
                # pyrefly: ignore [unbound-name]
                done.set()
                await report  # pyre-ignore: [61]
            self._log_stats(
                TaskPerfStats(
                    num_tasks=self.num_tasks,
                    num_failures=self.num_tasks - self.num_success,
                    ave_time=self.ave_time,
                    p90_time=self._p90.value,
                    p99_time=self._p99.value,
                ),
            )

    @asynccontextmanager
    async def task_hook(self, input_item: Any = None) -> AsyncIterator[None]:
        """Track task runtime and success rate."""
        t0 = time.perf_counter()
        try:
            yield
        except StopAsyncIteration:
            raise
        except Exception:
            self.num_tasks += 1
            raise
        else:
            elapsed = time.perf_counter() - t0
            self.num_tasks += 1
            self.num_success += 1
            self.ave_time += (elapsed - self.ave_time) / self.num_success
            self._p90.update(elapsed)
            self._p99.update(elapsed)
            if self._lap is not None:
                self._lap[0].update(elapsed)
                self._lap[1].update(elapsed)

    def _get_lap_stats(self) -> TaskPerfStats:
        num_success = self.num_success
        num_tasks = self.num_tasks
        ave_time = self.ave_time

        delta_num_tasks = max(0, num_tasks - self._lap_num_tasks)
        delta_num_success = max(0, num_success - self._lap_num_success)
        if delta_num_success <= 0:
            delta_ave_time = 0.0
        else:
            total_time = ave_time * num_success
            lap_total_time = self._lap_ave_time * self._lap_num_success
            delta_ave_time = max(0.0, (total_time - lap_total_time) / delta_num_success)

        if self._lap is None:
            lap_p90, lap_p99 = self._p90.value, self._p99.value
        else:
            lap_p90, lap_p99 = self._lap[0].value, self._lap[1].value
            self._lap[0].reset()
            self._lap[1].reset()

        self._lap_num_tasks = num_tasks
        self._lap_num_success = num_success
        self._lap_ave_time = ave_time

        return TaskPerfStats(
            num_tasks=delta_num_tasks,
            num_failures=delta_num_tasks - delta_num_success,
            ave_time=delta_ave_time,
            p90_time=lap_p90,
            p99_time=lap_p99,
        )

    async def _log_interval_stats(self) -> None:
        await self.interval_stats_callback(self._get_lap_stats())

    async def interval_stats_callback(self, stats: TaskPerfStats) -> None:
        """Callback for processing interval performance statistics.

        When interval reporting is enabled, this method is periodically called
        with the delta metrics.

        The default behavior is to log the metrics to console.

        You can override this method and modify the destination of the log.
        """
        self._log_stats(stats)

    def _log_stats(self, stats: TaskPerfStats) -> None:
        _LG.info(
            "[%s]\tCompleted %5d tasks (%3d failed). "
            "Ave task time: %s. P90: %s. P99: %s.",
            self.info,
            stats.num_tasks,
            stats.num_failures,
            _time_str(stats.ave_time),
            _time_str(stats.p90_time),
            _time_str(stats.p99_time),
            stacklevel=2,
        )


_DEFAULT_HOOK_CLASS: type[TaskHook] | None = TaskStatsHook


def set_default_hook_class(hook_class: type[TaskHook] | None = TaskStatsHook) -> None:
    """Set the default hook class to be used for pipeline stages.

    Args:
        hook_class: The hook class to use as default.
            If ``None``, then it disables hook.
            Default: :py:class:`~spdl.pipeline.TaskStatsHook`.
    """
    global _DEFAULT_HOOK_CLASS
    _DEFAULT_HOOK_CLASS = hook_class


def get_default_hook_class() -> type[TaskHook] | None:
    """Get the currently configured default hook class.

    Returns:
        The default hook class, or ``None`` if it is disabled.
    """
    return _DEFAULT_HOOK_CLASS
