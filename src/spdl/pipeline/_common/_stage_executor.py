# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""The executor of the async stage that is running the current task."""

from __future__ import annotations

__all__ = [
    "_stage_executor",
    "run_in_stage_executor",
]

import asyncio
import functools
from collections.abc import Callable, Iterator
from concurrent.futures import Executor
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

T = TypeVar("T")

_STAGE_EXECUTOR: ContextVar[Executor | None] = ContextVar(
    "spdl_stage_executor", default=None
)


@contextmanager
def _stage_executor(executor: Executor | None) -> Iterator[None]:
    """Make ``executor`` the stage executor of the current context while the block runs.

    A pipeline stage runs as its own asyncio task, and each task works on its own copy of
    the context, so setting the variable in a stage's task makes it visible to the tasks
    that stage creates for its items, and to no other stage.
    """
    token = _STAGE_EXECUTOR.set(executor)
    try:
        yield
    finally:
        _STAGE_EXECUTOR.reset(token)


async def run_in_stage_executor(
    func: Callable[..., T], /, *args: Any, **kwargs: Any
) -> T:
    """Run a synchronous function on the executor of the current async stage.

    An async op given an ``executor`` in :py:meth:`~spdl.pipeline.PipelineBuilder.pipe`
    (or :py:func:`~spdl.pipeline.defs.Pipe`) is still awaited on the pipeline's event loop.
    The executor is where the op offloads its synchronous work: calling this function
    from the op runs ``func(*args, **kwargs)`` on that executor and awaits the result.
    Inside a :py:meth:`~spdl.pipeline.PipelineBuilder.to` worker region, it runs on the
    pool that each worker builds from the stage's executor.

    When the current stage has no executor, or when called outside a pipeline stage,
    ``func`` runs on the running event loop's default executor, as
    ``loop.run_in_executor(None, ...)`` does. In a pipeline, that is the pipeline's
    thread pool (sized by ``num_threads``, or inside a region by the region's synchronous
    stages).

    Example:

        .. code-block:: python

           from concurrent.futures import ThreadPoolExecutor

           from spdl.pipeline import PipelineBuilder, run_in_stage_executor


           async def load(key):
               data = await fetch(key)  # async I/O on the event loop
               return await run_in_stage_executor(decode, data)  # sync work


           pipeline = (
               PipelineBuilder()
               .add_source(keys)
               .pipe(load, concurrency=16, executor=ThreadPoolExecutor(4))
               .add_sink(4)
               .build(num_threads=4)
           )

    Args:
        func: The synchronous function to call.
        args, kwargs: The arguments to pass to ``func``.

    Returns:
        The return value of ``func``.

    Raises:
        Exception: Whatever ``func`` raises.

    .. versionadded:: 0.9.0
    """
    if kwargs:
        func = functools.partial(func, **kwargs)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_STAGE_EXECUTOR.get(), func, *args)
