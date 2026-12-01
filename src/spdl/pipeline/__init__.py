# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Implements :py:class:`~spdl.pipeline.Pipeline`, a generic task execution engine."""

from ._arena import (
    ArenaProtocol,
    ArenaReaderProtocol,
    ArenaReservation,
    ArenaWriterProtocol,
    SharedMemoryRingBuffer,
    SharedMemorySegmentPool,
)
from ._bg_task import BackgroundTask, BackgroundTaskFactory
from ._build import (
    build_pipeline,
    run_pipeline_in_subinterpreter,
    run_pipeline_in_subprocess,
)
from ._builder import PipelineBuilder
from ._common._misc import create_task
from ._common._stage_executor import run_in_stage_executor
from ._components import (
    AsyncQueue,
    is_eof,
    is_epoch_end,
    PipelineFailure,
    QueuePerfStats,
    StageInfo,
    StatsQueue,
    StatsThreadOutputQueue,
    TaskHook,
    TaskPerfStats,
    TaskStatsHook,
    ThreadOutputQueue,
)
from ._iter_utils import (
    cache_iterator,
    iterate_in_subinterpreter,
    iterate_in_subprocess,
)
from ._pgrp_stats import (
    ProcessGroupResourceUsage,
    ProcessGroupStatsMonitor,
)
from ._pipeline import Pipeline
from ._priority_executor import (
    PriorityExecutorEntrypoint,
    PriorityProcessPoolExecutor,
    PriorityThreadPoolExecutor,
)
from ._priority_interpreter_executor import PriorityInterpreterPoolExecutor
from ._profile import profile_pipeline, ProfileHook, ProfileResult
from ._sys_monitor import (
    CgroupStats,
    PressureStats,
    ProcessStats,
    SystemMonitor,
    SystemStats,
    ThreadStats,
)

__all__ = [
    "ArenaProtocol",
    "ArenaReaderProtocol",
    "ArenaReservation",
    "ArenaWriterProtocol",
    "BackgroundTask",
    "BackgroundTaskFactory",
    "ProcessGroupResourceUsage",
    "ProcessGroupStatsMonitor",
    "build_pipeline",
    "is_eof",
    "is_epoch_end",
    "profile_pipeline",
    "ProfileResult",
    "ProfileHook",
    "Pipeline",
    "PipelineBuilder",
    "PipelineFailure",
    "cache_iterator",
    "create_task",
    "TaskHook",
    "TaskStatsHook",
    "TaskPerfStats",
    "StatsThreadOutputQueue",
    "ThreadOutputQueue",
    "AsyncQueue",
    "StageInfo",
    "StatsQueue",
    "QueuePerfStats",
    "PriorityExecutorEntrypoint",
    "PriorityInterpreterPoolExecutor",
    "PriorityThreadPoolExecutor",
    "PriorityProcessPoolExecutor",
    "iterate_in_subinterpreter",
    "iterate_in_subprocess",
    "run_in_stage_executor",
    "run_pipeline_in_subprocess",
    "run_pipeline_in_subinterpreter",
    "SharedMemoryRingBuffer",
    "SharedMemorySegmentPool",
    "SystemMonitor",
    "SystemStats",
    "ProcessStats",
    "ThreadStats",
    "CgroupStats",
    "PressureStats",
]


try:
    # Import for registration side effects, not for a referenced symbol.
    from . import fb  # type: ignore[attr-defined]  # noqa: F401
except ImportError:
    pass
