# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Main-process-owned worker pools that run a fused sub-pipeline inside each worker.

This is the streaming counterpart of
:py:mod:`spdl.pipeline._subprocess_worker_pool`. Where that module runs one
submitted ``fn(*args)`` per task, here each worker process runs a nested
:py:class:`~spdl.pipeline.Pipeline` (built from the fused stages by
:py:func:`~spdl.pipeline._build.build_pipeline`). Items stream in over a queue
and results stream back over a shared queue, so the op→op handoff between fused
stages stays inside one worker process — no inter-stage IPC, and intermediate
values need not be picklable.

Each worker has its own input queue in both layouts (chosen by ``continuous``):

- **Non-continuous:** the bridge round-robins items across the per-worker queues and sends one
  ``_SESSION_END`` to each; each worker runs one session (until its ``_SESSION_END``) and
  reports ``_DONE``. A per-worker queue (rather than one shared queue the workers steal from)
  guarantees every worker receives exactly one end marker, so a fast worker cannot steal a
  slow peer's marker and let the collector finish before the peer flushes its items.
- **Continuous:** the per-worker queue also lets the bridge broadcast epoch boundaries cleanly;
  each worker runs a long-lived *continuous* sub-pipeline, emitting ``_EPOCH_DONE`` at each
  boundary and staying warm across epochs.

Like :py:class:`spdl.pipeline._subprocess_worker_pool._WorkerPool`, the worker processes are
owned by the main process (spawned here, reaped in :py:meth:`_SubprocessPipelinePool.shutdown`).
The submit side is a small picklable :py:class:`_SubprocessPipelineHandle`
carrying only the queues, so the fused stage can drive the pool whether its
node runs in the main process (a normal ``build``) or in a pipeline subprocess
(``run_pipeline_in_subprocess``).

Messages are tagged with small integer kinds rather than sentinel objects: a sentinel pickled
onto a queue is a *different* object on the other side, so identity (``is``) comparison would
break across the process boundary.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing.connection
import os
import queue as _queue
import struct
import threading
import time
import traceback
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from importlib import import_module
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from typing import Any, cast, Protocol

from spdl.pipeline._arena import (
    _ArenaInputQueue,
    _ArenaOutputQueue,
    _ArenaSendingQueue,
    _is_arena_backend,
    _RegionChannel,
    _RegionStopped,
    ArenaProtocol,
)
from spdl.pipeline._components import (
    _DONE,
    _EPOCH,
    _EPOCH_DONE,
    _ERROR,
    _fused_queue_capacity,
    _ITEM,
    _POOL_SHUTDOWN,
    _RESULT,
    _SESSION_END,
)
from spdl.pipeline._executor_proxy import _ExecutorProxy, _rewrite_pipe
from spdl.pipeline._iter_utils import _Queue
from spdl.pipeline.defs import (
    PathVariantsConfig,
    PipeConfig,
    PipelineConfig,
    SourceConfig,
)

from ._pool_cleanup import _release_pool_cleanup, _retain_pool_cleanup
from ._process_start import (
    _pickle_shared_args,
    _start_processes,
    _unpickle_shared_args,
)

__all__ = [
    "_InterpreterBackend",
    "_PoolBackend",
    "_ProcessBackend",
    "_borrow_arena_objects",
    "_arena_resource_names",
    "_ProcessWorker",
    "_SubprocessPipelineHandle",
    "_SubprocessPipelinePool",
    "_shutdown_pipeline_pools",
]

_LG: logging.Logger = logging.getLogger(__name__)


# Poll interval for a worker's blocking queue read, so a thread executing a cancelled async
# source read releases promptly instead of parking forever on an empty queue during teardown.
_DRAIN_POLL_TIMEOUT: float = 0.5

# How long to wait for a subinterpreter worker thread to observe ``_POOL_SHUTDOWN`` and exit.
# Longer than the process backend's join bound because a subinterpreter cannot
# be force-killed -- there is no ``terminate``/``kill`` escalation, so
# cooperative shutdown is the only lever.
_INTERPRETER_JOIN_TIMEOUT: float = 10.0
_QUEUE_FEEDER_JOIN_TIMEOUT: float = 0.2

# Threads that stop a process pool's workers at once. Each stop takes at most 13 s (join 3,
# terminate 5, kill 5), so stopping n workers takes at most ceil(n / 32) x 13 s.
_MAX_CONCURRENT_STOPS: int = 32

# Bounded blocking-put timeout for the shutdown marker on a subinterpreter worker's queue. See
# ``_InterpreterBackend.try_put_shutdown`` -- a subinterpreter worker cannot be
# force-killed, so try a little harder than a non-blocking put to deliver the
# marker, while still capping teardown.
_INTERPRETER_SHUTDOWN_PUT_TIMEOUT: float = 1.0

# How long a shutdown read of a worker queue waits for more bytes before it checks whether to
# stop, and how much it reads at once.
_DISCARD_POLL_INTERVAL: float = 0.05
_DISCARD_READ_SIZE: int = 1 << 20

# How long the shutdown marker waits for the messages queued ahead of it to be discarded.
_INPUT_DISCARD_TIMEOUT: float = 1.0

# How long a stopping read waits for the rest of a message it has started. A writer that sends
# nothing for this long has died partway through the message.
_DISCARD_STALL_TIMEOUT: float = 1.0

# The frame header ``multiprocessing.connection.Connection`` writes before each message: a
# signed size, or -1 followed by an unsigned 64-bit size for a message over 2 GiB.
_FRAME_SIZE = struct.Struct("!i")
# Whether a queue whose pipe this process can read as raw bytes (POSIX) is read that way.
# Otherwise (Windows), or when this is ``False``, whole messages are read through the
# connection of the queue.
_RAW_PIPE_DISCARD: bool = True
# The connections of a ``multiprocessing.Queue``: ``PipeConnection`` exists only on Windows.
_CONNECTION_TYPES: tuple[type, ...] = tuple(
    t
    for t in (Connection, getattr(multiprocessing.connection, "PipeConnection", None))
    if isinstance(t, type)
)
_LONG_FRAME_SIZE = struct.Struct("!Q")

# Keep queue-feeder diagnostics bounded: exception text is user-controlled and
# this error must itself remain cheap to pickle and relay through a bounded queue.
_SERIALIZATION_ERROR_DETAIL_LIMIT: int = 1024


@dataclass(frozen=True)
class _SerializationFailureState:
    """Cross-process state for one asynchronous queue-serialization boundary."""

    failed: Any
    relay_failed: Any
    non_payload_failed: Any


def _serialization_error(boundary: str, err: BaseException) -> RuntimeError:
    """Return a picklable description of a queue-feeder serialization failure."""
    try:
        error_type = type(err).__name__
        if not isinstance(error_type, str):
            error_type = "<exception type unavailable>"
    except BaseException:  # noqa: B036 - a hostile metaclass may intercept __name__
        error_type = "<exception type unavailable>"
    try:
        detail = str(err)
        if len(detail) > _SERIALIZATION_ERROR_DETAIL_LIMIT:
            detail = detail[:_SERIALIZATION_ERROR_DETAIL_LIMIT] + "... <truncated>"
    # User-defined exception formatting can itself raise any BaseException. The
    # queue feeder must still emit a serializable fallback instead of dying.
    except BaseException:  # noqa: B036
        detail = "<error message unavailable>"
    try:
        message = (
            f"Fused subprocess {boundary} could not be serialized: "
            f"{error_type}: {detail}"
        )
    except BaseException:  # noqa: B036 - formatting must not kill the feeder thread
        message = "Fused subprocess serialization failed; error details unavailable."
    return RuntimeError(message)


def _restore_serialized_queue_message(payload: bytes) -> Any:
    """Reconstruct one pre-serialized fallback queue message."""
    return ForkingPickler.loads(payload)


@dataclass(frozen=True)
class _SerializedQueueMessage:
    """Carry pre-serialized bytes through a queue without rerunning reducers."""

    payload: bytes

    def __reduce__(self) -> tuple[Callable[[bytes], Any], tuple[bytes]]:
        return _restore_serialized_queue_message, (self.payload,)


class _SynchronousSerializationQueue:
    """Preflight queue serialization when CPython's feeder hook is unavailable."""

    def __init__(
        self,
        q: Any,
        out_q: Any,
        serialization_failure: _SerializationFailureState,
        boundary: str,
        message_kind: int,
    ) -> None:
        self._q = q
        self._out_q = out_q
        self._serialization_failure = serialization_failure
        self._boundary = boundary
        self._message_kind = message_kind
        self._pending: dict[int, tuple[Any, _SerializedQueueMessage]] = {}

    def _serialize(self, obj: Any) -> _SerializedQueueMessage | None:
        try:
            payload = bytes(ForkingPickler.dumps(obj))
        except Exception as err:
            _handle_queue_feeder_error(
                self._out_q,
                self._serialization_failure,
                self._boundary,
                self._message_kind,
                err,
                obj,
            )
            return None
        return _SerializedQueueMessage(payload)

    def _serialize_once(self, obj: Any) -> _SerializedQueueMessage | None:
        key = id(obj)
        if (pending := self._pending.get(key)) is not None and pending[0] is obj:
            return pending[1]
        if (serialized := self._serialize(obj)) is not None:
            # Keep the original object alive with its envelope until the bounded
            # queue accepts it. ``_put`` retries after ``Full``; serializing on
            # every retry would rerun arbitrary user reducers.
            self._pending[key] = (obj, serialized)
        return serialized

    def _put_serialized(
        self,
        obj: Any,
        serialized: _SerializedQueueMessage,
        block: bool,
        timeout: float | None,
    ) -> None:
        try:
            self._q.put(serialized, block=block, timeout=timeout)
        except _queue.Full:
            raise
        except BaseException:
            self._pending.pop(id(obj), None)
            raise
        else:
            self._pending.pop(id(obj), None)

    def _discard_pending(self, obj: Any) -> None:
        """Release a serialized retry that teardown will not submit again."""
        key = id(obj)
        if (pending := self._pending.get(key)) is not None and pending[0] is obj:
            self._pending.pop(key)

    def put(self, obj: Any, block: bool = True, timeout: float | None = None) -> None:
        if (serialized := self._serialize_once(obj)) is not None:
            self._put_serialized(obj, serialized, block, timeout)

    def put_nowait(self, obj: Any) -> None:
        if (serialized := self._serialize_once(obj)) is not None:
            self._put_serialized(obj, serialized, False, None)

    def cancel_join_thread(self) -> None:
        """Forward to the wrapped queue, which may have no feeder thread to cancel."""
        if callable(cancel := getattr(self._q, "cancel_join_thread", None)):
            cancel()


def _handle_queue_feeder_error(
    out_q: Any,
    serialization_failure: _SerializationFailureState,
    boundary: str,
    message_kind: int,
    err: BaseException,
    obj: Any,
) -> None:
    """Convert an expected boundary-payload pickle failure into the fused protocol.

    ``multiprocessing.Queue`` serializes the entire ``(_ITEM/_RESULT, chunk)``
    message as one object. If any element is unpicklable, the feeder drops that
    whole chunk; relaying ``_ERROR`` makes the loss terminal instead of silently
    continuing. ``message_kind`` is bound to one queue: input controls never use
    ``_ITEM`` and output controls never use ``_RESULT``, even though those payload
    kinds share the same numeric value across the two independent protocols.
    """
    try:
        is_boundary_payload = (
            type(obj) is tuple
            and len(obj) == 2
            and type(obj[0]) is int
            and obj[0] == message_kind
        )
    except BaseException:  # noqa: B036 - hostile protocol objects are terminal
        is_boundary_payload = False
    if is_boundary_payload:
        try:
            # Set the flag before enqueueing the fallback. The producer may already have
            # enqueued its _DONE/_EPOCH_DONE marker behind the bad payload; the collector uses
            # this flag to keep draining until the error arrives rather than returning success.
            serialization_failure.failed.set()
            # This callback can run on ``out_q``'s own feeder thread. Never block that thread
            # waiting for capacity on the queue it is responsible for draining; if the queue
            # is full, the flag above lets the collector synthesize a bounded generic error.
            out_q.put_nowait((_ERROR, _serialization_error(boundary, err)))
        except _queue.Full:
            serialization_failure.relay_failed.set()
            _LG.warning(
                "Fused subprocess %s serialization error could not be relayed "
                "because the output queue is full.",
                boundary,
            )
        # This callback runs on multiprocessing's feeder thread, where allowing
        # any exception to escape would silently strand the corresponding item.
        except BaseException:  # noqa: B036
            serialization_failure.relay_failed.set()
            traceback.print_exc()
        return
    try:
        # A control message or serialized pipe write can fail without matching the
        # user-payload kind above. No safe detailed fallback is guaranteed on that
        # path, but the dropped protocol message must still make collection terminal.
        serialization_failure.non_payload_failed.set()
        serialization_failure.failed.set()
        serialization_failure.relay_failed.set()
    except BaseException:  # noqa: B036 - diagnostics must not kill the feeder thread
        pass
    try:
        traceback.print_exception(type(err), err, err.__traceback__)
    except BaseException:  # noqa: B036 - diagnostics must not kill the feeder thread
        pass


def _install_queue_feeder_error_handler(
    q: Any,
    out_q: Any,
    serialization_failure: _SerializationFailureState,
    boundary: str,
    message_kind: int,
) -> Any:
    """Install a producer-local multiprocessing queue serialization-error hook."""
    # Queue captures this callback when its feeder thread starts on the first put. Installing it
    # before that put preserves Queue's normal one-pass asynchronous serialization and adds no
    # envelope or preliminary pickle on the hot path.
    if isinstance(q, _SynchronousSerializationQueue):
        return q
    if not callable(getattr(q, "_on_queue_feeder_error", None)):
        _LG.warning(
            "Queue does not expose _on_queue_feeder_error; falling back to "
            "synchronous serialization checks for the fused subprocess %s boundary.",
            boundary,
        )
        return _SynchronousSerializationQueue(
            q, out_q, serialization_failure, boundary, message_kind
        )
    try:
        q._on_queue_feeder_error = partial(
            _handle_queue_feeder_error,
            out_q,
            serialization_failure,
            boundary,
            message_kind,
        )
    except (AttributeError, TypeError) as error:
        _LG.warning(
            "Could not install _on_queue_feeder_error; falling back to synchronous "
            "serialization checks for the fused subprocess %s boundary.",
            boundary,
            exc_info=error,
        )
        return _SynchronousSerializationQueue(
            q, out_q, serialization_failure, boundary, message_kind
        )
    return q


def _get_input_message(in_q: Any) -> tuple[int, Any]:
    """Read one worker-input message, with a bound for async-source cancellation."""
    return in_q.get(timeout=_DRAIN_POLL_TIMEOUT)


def _receive_input_message(in_q: Any, inbox: deque[tuple[int, Any]]) -> None:
    """Read one worker-input message into ``inbox``.

    The message waits there until the reading coroutine takes it, so a message read for a
    source that was cancelled meanwhile is not lost.
    """
    inbox.append(_get_input_message(in_q))


def _to_picklable_error(err: BaseException, tb: str) -> RuntimeError:
    """Reduce an arbitrary exception to a plainly-picklable error for the result queue.

    The original exception (e.g. a :py:class:`~spdl.pipeline.PipelineFailure` wrapping several
    sub-exceptions) may not be picklable, and ``mp.Queue.put`` pickles asynchronously — an
    unpicklable payload silently fails to arrive and hangs the consumer. So always relay a fresh
    ``RuntimeError`` carrying the text and the worker-side traceback (otherwise the traceback,
    the most useful part for debugging a fused run, is lost crossing the process boundary).
    """
    return RuntimeError(
        f"Fused subprocess pipeline failed: {type(err).__name__}: {err}\n{tb}"
    )


class _DrainSource:
    """Re-iterable async source that drains one epoch from a worker's input queue.

    Used as a *continuous* source:
    :py:func:`spdl.pipeline._components._source._source_continuous` iterates it once per
    epoch, so ``__aiter__`` returns a fresh async generator each time (a one-shot generator
    object would only ever run one epoch). The queue read runs in the worker pipeline's thread
    pool once per ``_ITEM`` message; the generator then yields every item in that message on
    the event loop. Keeping the payload expansion async is important: adapting a synchronous
    iterator would dispatch ``next()`` to the thread pool once per *item*, undoing the
    process-boundary batching that ``buffer_size`` is meant to provide. Each pass ends at an
    ``_EPOCH`` boundary or ``_POOL_SHUTDOWN`` teardown message.

    ``exiting`` latches once ``_POOL_SHUTDOWN`` is seen; the worker loop reads it to stop after
    the current epoch. The blocking read uses a timeout so the drain thread wakes periodically
    after cancellation rather than parking forever on an empty queue during teardown.
    """

    def __init__(self, in_q: Any) -> None:
        self._in_q = in_q
        self.exiting = False
        self.completed_epoch: int | None = None

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        loop = asyncio.get_running_loop()
        while True:
            try:
                kind, payload = await loop.run_in_executor(
                    None, _get_input_message, self._in_q
                )
            except _queue.Empty:
                continue
            if kind == _ITEM:
                # An ``_ITEM`` payload is always a list (one item when the region is
                # unbuffered), so unpacking it here is what keeps the region's buffering
                # invisible to the sub-pipeline's stages.
                for item in payload:
                    yield item
                    del item
                del payload
            elif kind == _EPOCH:
                if type(payload) is not int:
                    raise RuntimeError(
                        "A fused subprocess worker received an invalid epoch marker."
                    )
                self.completed_epoch = payload
                return
            else:  # _POOL_SHUTDOWN
                self.exiting = True
                return


def _drain_chunk(pipeline: Any, out: list[Any], output_buffer_size: int) -> bool:
    """Append up to ``output_buffer_size`` results to ``out``, blocking only for the first.

    Returns whether the current stream ended — an epoch in continuous mode, the session
    otherwise. ``out`` can be non-empty when that happens, so the caller must flush before
    acting on the end.

    ``out`` is owned by the caller rather than returned so that results already collected are
    still reachable (and flushable) if a read raises something other than ``EOFError``.

    Only the first read blocks; the rest are non-blocking, so the chunk is flushed the moment
    the sub-pipeline's sink runs dry. That is deliberate asymmetry with the input side (which
    blocks to fill a chunk): a region's output cardinality need not match its input's — a region
    ending in ``aggregate`` emits one large batch per many inputs — so blocking to fill an
    output chunk could hold whole batches and multiply latency by that size. Draining only what
    is already there adds no latency at all, at the cost of smaller chunks whenever the worker
    is not saturated. The chunk therefore tracks how far the sub-pipeline is running ahead of
    this drain: a fast region fills toward the bound (the producer keeps refilling the sink
    mid-drain, so ``_FUSED_SINK_BUFFER`` does not cap it), while a slow one degenerates to one
    item -- which is exactly when batching the return trip would not have helped anyway.
    """
    try:
        out.append(pipeline.get_item())
    except EOFError:
        return True
    while len(out) < output_buffer_size:
        try:
            out.append(pipeline._get_item_nowait())
        except _queue.Empty:
            return False
        except EOFError:
            return True
    return False


def _stream_results(
    pipeline: Any,
    out_q: Any,
    output_buffer_size: int,
) -> None:
    """Forward one stream's (epoch's / session's) results to ``out_q`` in chunks.

    Returns when the stream ends. Any results already collected are flushed even if a read
    fails, so a mid-chunk failure relays the same results an unbuffered region would have.
    """
    while True:
        chunk: list[Any] = []
        try:
            ended = _drain_chunk(pipeline, chunk, output_buffer_size)
        finally:
            if chunk:
                out_q.put((_RESULT, chunk))
        if ended:
            return


def _run_sessions(
    in_q: Any,
    out_q: Any,
    sub_config: PipelineConfig[Any],
    build_kwargs: dict[str, Any],
    output_buffer_size: int,
) -> None:
    """Non-continuous worker body: one rebuilt sub-pipeline per input stream."""
    from spdl.pipeline._build import build_pipeline

    exiting = False
    session_ended = False
    # Input messages read but not yet taken by the session's source.
    inbox: deque[tuple[int, Any]] = deque()

    async def _drain() -> AsyncIterator[Any]:
        nonlocal exiting, session_ended
        loop = asyncio.get_running_loop()
        while True:
            try:
                await loop.run_in_executor(None, _receive_input_message, in_q, inbox)
            except _queue.Empty:
                if exiting or session_ended:
                    return
                continue
            kind, payload = inbox.popleft()
            if kind == _ITEM:
                for item in payload:
                    yield item
                    del item
                del payload
            elif kind == _SESSION_END:
                session_ended = True
                return
            else:  # _POOL_SHUTDOWN
                exiting = True
                return

    while not exiting:
        session_ended = False
        cfg = replace(sub_config, src=SourceConfig(_drain()))
        try:
            pipeline = build_pipeline(cfg, **build_kwargs)
            with pipeline.auto_stop():
                _stream_results(pipeline, out_q, output_buffer_size)
        except _RegionStopped:
            # The region stops while this worker waits for arena space. Its output
            # is not needed, so it exits without reporting an error.
            exiting = True
        except Exception as err:  # relayed to the submitter below
            out_q.put((_ERROR, _to_picklable_error(err, traceback.format_exc())))
            # A pipeline failure abandons the source generator mid-session, so this session's
            # remaining input (up to its ``_SESSION_END``) is still queued. Consume it here so
            # the session emits exactly one ``_DONE`` and stays aligned with the one-per-worker
            # ``_SESSION_END`` accounting on the feeder side — otherwise a retry session would
            # consume that marker and emit a second, stray ``_DONE``. ``KeyboardInterrupt`` /
            # ``SystemExit`` are not caught, so they tear the worker down as expected.
            # The source's last read can finish after the pipeline stopped it: account for
            # that message, which may be this session's ``_SESSION_END``, before reading on.
            while inbox:
                kind, _ = inbox.popleft()
                if kind == _SESSION_END:
                    session_ended = True
                elif kind == _POOL_SHUTDOWN:
                    exiting = True
            while not session_ended and not exiting:
                get_discarded = getattr(in_q, "get_discarded", in_q.get)
                try:
                    kind, _ = get_discarded()
                except Exception:
                    # The session error is already relayed. A corrupt reader cannot
                    # account for later spans safely, so stop reading this channel;
                    # completion still balances and teardown retires the worker.
                    _LG.warning(
                        "Abandoning a corrupt region input channel after a session error.",
                        exc_info=True,
                    )
                    exiting = True
                    break
                if kind == _SESSION_END:
                    session_ended = True
                elif kind == _POOL_SHUTDOWN:
                    exiting = True
        out_q.put((_DONE, None))


def _run_continuous(
    in_q: Any,
    out_q: Any,
    worker_id: int,
    sub_config: PipelineConfig[Any],
    build_kwargs: dict[str, Any],
    output_buffer_size: int,
) -> None:
    """Continuous worker body: one warm sub-pipeline, one ``_EPOCH_DONE`` per epoch.

    The sub-pipeline is built once with a continuous source draining ``in_q``; each
    :py:func:`_stream_results` pass forwards exactly one epoch's results (the continuous
    pipeline turns each ``_EPOCH_END`` into an end-of-stream), after which the worker reports
    ``_EPOCH_DONE`` and loops for the next epoch — keeping the pipeline's prefetch buffers warm.

    Unlike :py:func:`_run_sessions`, a fatal sub-pipeline error is terminal here: the worker
    relays ``_ERROR`` + ``_DONE`` and exits rather than rebuilding for a retry. A continuous
    pipeline has no session boundary to recover at, and the bridge collector fails the whole
    pipeline (and tears the pool down) on the first ``_ERROR`` anyway, so there is no warm pool
    worth preserving.
    """
    from spdl.pipeline._build import build_pipeline

    source = _DrainSource(in_q)
    cfg = replace(sub_config, src=SourceConfig(source, continuous=True))
    try:
        pipeline = build_pipeline(cfg, **build_kwargs)
        with pipeline.auto_stop():
            while not source.exiting:
                _stream_results(pipeline, out_q, output_buffer_size)
                if source.exiting:
                    break
                if source.completed_epoch is None:
                    raise RuntimeError(
                        "A fused subprocess worker ended an unnumbered epoch."
                    )
                completed_epoch = source.completed_epoch
                source.completed_epoch = None
                out_q.put((_EPOCH_DONE, (completed_epoch, worker_id)))
    except _RegionStopped:
        # The region stops while this worker waits for arena space. Its output is
        # not needed, so it exits without reporting an error.
        pass
    except Exception as err:
        # Catch ``Exception`` (not ``BaseException``) so ``KeyboardInterrupt`` / ``SystemExit``
        # propagate and actually tear the worker down, rather than being relayed as a
        # ``RuntimeError``. Matches :py:func:`_run_sessions` and the worker-loop
        # initializer path.
        out_q.put((_ERROR, _to_picklable_error(err, traceback.format_exc())))
    out_q.put((_DONE, None))


def _stage_executor_proxies(stages: Sequence[Any]) -> list[_ExecutorProxy]:
    """The distinct stage-executor proxies of region stages, path-variant branches included."""
    found: dict[int, _ExecutorProxy] = {}
    pending = list(stages)
    while pending:
        stage = pending.pop()
        if isinstance(stage, PipeConfig):
            executor = stage._args.executor
            if isinstance(executor, _ExecutorProxy):
                found[id(executor)] = executor
        elif isinstance(stage, PathVariantsConfig):
            pending.extend(s for path in stage.paths for s in path)
    return list(found.values())


def _resolve_executor(executor: Any) -> Any:
    return executor.resolve() if isinstance(executor, _ExecutorProxy) else executor


def _resolve_stage_executors(sub_config: PipelineConfig[Any]) -> PipelineConfig[Any]:
    """Replace each stage-executor proxy with the executor it builds in this worker.

    Stages then hold this worker's dedicated pool itself: a sync stage submits to it, and an
    async stage makes it its stage executor. ``sub_config`` keeps the proxies, which own the
    pools and shut them down when the worker exits.
    """
    pipes = [_rewrite_pipe(p, _resolve_executor) for p in sub_config.pipes]
    return replace(sub_config, pipes=pipes)


def _shutdown_stage_executors(sub_config: PipelineConfig[Any]) -> None:
    """Shut down the dedicated stage pools this worker built.

    The pools outlive each nested pipeline (a non-continuous worker rebuilds its pipeline per
    session from the same config), so they are released once, when the worker loop returns.
    Waiting here retires the threads before the worker loop returns, so the backend's bounded
    join of the worker covers them, rather than interpreter finalization.
    """
    for proxy in _stage_executor_proxies(sub_config.pipes):
        try:
            proxy.shutdown(wait=True, cancel_futures=True)
        except Exception:
            _LG.warning("Failed to shut down a region stage executor.", exc_info=True)


def _pipeline_worker_loop(
    in_q: Any,
    out_q: Any,
    worker_id: int,
    shared_args: tuple[Any, ...] | bytes,
    output_serialization_failed: Any,
    output_buffer_size: int,
    input_arena: ArenaProtocol | None = None,
    output_arena: ArenaProtocol | None = None,
) -> None:
    """Worker entry point: run the initializer, then dispatch to the matching body.

    ``shared_args`` holds the arguments that are the same for every worker of the pool,
    ``(sub_config, build_kwargs, continuous, initializer, initargs)``, possibly pickled
    by :py:meth:`_PoolBackend.pack_shared_args`.
    """
    if output_serialization_failed is not None:
        out_q = _install_queue_feeder_error_handler(
            out_q, out_q, output_serialization_failed, "output", _RESULT
        )
    sub_config: PipelineConfig[Any] | None = None
    try:
        sub_config, build_kwargs, continuous, initializer, initargs = (
            _unpickle_shared_args(shared_args)
        )
        if initializer is not None:
            initializer(*initargs)
        if input_arena is not None:
            in_q = _ArenaInputQueue(in_q, _ITEM, _RegionChannel(worker_id, input_arena))
        if output_arena is not None:
            out_q = _ArenaSendingQueue(
                out_q, _RESULT, _RegionChannel(worker_id, output_arena)
            )
        build_config = _resolve_stage_executors(sub_config)
        if continuous:
            _run_continuous(
                in_q,
                out_q,
                worker_id,
                build_config,
                build_kwargs,
                output_buffer_size,
            )
        else:
            _run_sessions(
                in_q,
                out_q,
                build_config,
                build_kwargs,
                output_buffer_size,
            )
    except Exception as error:
        out_q.put((_ERROR, _to_picklable_error(error, traceback.format_exc())))
        out_q.put((_DONE, None))
    finally:
        if sub_config is not None:
            _shutdown_stage_executors(sub_config)


class _SubprocessPipelineHandle:
    """Picklable submit side of a :py:class:`_SubprocessPipelinePool`.

    Holds only the queues, worker count, mode, and transfer sizes, so it is cheap to carry in a
    :py:class:`~spdl.pipeline.defs.PipelineConfig` — including across the pickle boundary into a
    pipeline subprocess (the queues travel as ``Process`` spawn arguments, the only context in
    which an ``mp.Queue`` may be pickled). ``in_qs`` holds one input queue per worker in both
    modes. The worker processes themselves are owned by the main process, so this handle
    holds no process references.
    """

    def __init__(
        self,
        in_qs: list[Any],
        out_q: Any,
        max_workers: int,
        continuous: bool,
        input_serialization_failed: Any,
        output_serialization_failed: Any,
        input_buffer_size: int = 1,
        output_buffer_size: int = 1,
        input_arenas: list[ArenaProtocol] | None = None,
        output_arenas: list[ArenaProtocol] | None = None,
    ) -> None:
        self.in_qs = in_qs
        self.out_q = out_q
        self.max_workers = max_workers
        self.continuous = continuous
        self.input_serialization_failed = input_serialization_failed
        self.output_serialization_failed = output_serialization_failed
        # Sized separately: the two directions rarely carry comparable items (a region ending
        # in ``aggregate`` takes rows in and returns whole batches).
        self.input_buffer_size = input_buffer_size
        self.output_buffer_size = output_buffer_size
        self.input_arenas = input_arenas or []
        self.output_arenas = output_arenas or []
        self._prepared = False
        self._raw_in_qs = in_qs
        self._raw_out_q = out_q

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.update(in_qs=self._raw_in_qs, out_q=self._raw_out_q, _prepared=False)
        return state

    def stop_arenas(self) -> None:
        for arena in (*self.input_arenas, *self.output_arenas):
            shutdown = getattr(arena, "_interrupt_region", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    _LG.warning(
                        "Failed to signal bridge arena shutdown.", exc_info=True
                    )

    def prepare_bridge(self) -> None:
        """Install feeder-error hooks on the bridge's multiprocessing input queues."""
        if self._prepared:
            return
        self._prepared = True
        if self.input_serialization_failed is not None:
            self.in_qs = [
                _install_queue_feeder_error_handler(
                    q,
                    self.out_q,
                    self.input_serialization_failed,
                    "input",
                    _ITEM,
                )
                for q in self.in_qs
            ]
        if self.input_arenas:
            self.in_qs = [
                _ArenaSendingQueue(q, _ITEM, _RegionChannel(i, arena))
                for i, (q, arena) in enumerate(
                    zip(self.in_qs, self.input_arenas, strict=True)
                )
            ]
        if self.output_arenas:
            self.out_q = _ArenaOutputQueue(
                self.out_q,
                [
                    _RegionChannel(i, arena)
                    for i, arena in enumerate(self.output_arenas)
                ],
            )


class _Worker:
    """A spawned worker (process or subinterpreter thread) running the sub-pipeline loop."""

    def stop(self) -> None:
        """Join/retire the worker, raising if any retirement step is incomplete.

        Called after a ``_POOL_SHUTDOWN`` marker has been broadcast. A normal
        return is positive proof that the backend has retired the worker, not
        merely that a shutdown request was issued. Once a call has returned
        normally, later calls return at once: a retry can reach a worker whose
        earlier stop succeeded but was never reported.
        """
        raise NotImplementedError


class _PoolBackend:
    """Process- vs subinterpreter-specific operations for :py:class:`_SubprocessPipelinePool`.

    The streaming protocol, message kinds, and worker body (:py:func:`_pipeline_worker_loop`)
    are identical across backends; only queue creation, worker spawning, and teardown differ.
    """

    _input_arena: object | None = None
    _output_arena: object | None = None
    _background_tasks: tuple[Any, ...] = ()

    def make_queue(self, maxsize: int) -> Any:
        raise NotImplementedError

    def _pickles_worker_args(self) -> bool:
        """Whether the worker arguments are pickled to reach the worker."""
        return True

    def make_serialization_failure_flag(self) -> Any:
        """Return async failure state, or ``None`` when queue puts fail synchronously."""
        raise NotImplementedError

    def pack_shared_args(self, args: tuple[Any, ...]) -> tuple[Any, ...] | bytes:
        """Prepare the arguments that every worker receives, once for all workers."""
        return args

    def spawn(
        self,
        target: Callable[..., object],
        args: tuple[Any, ...],
        register: Callable[[_Worker], None],
    ) -> _Worker:
        """Create and register the cleanup owner before physically starting it.

        A backend may defer the physical start to :py:meth:`start_spawned`.
        """
        raise NotImplementedError

    def start_spawned(self) -> None:
        """Start the workers whose start :py:meth:`spawn` deferred."""

    def stop_workers(
        self, workers: Sequence[_Worker]
    ) -> Iterator[tuple[_Worker, Exception | None]]:
        """Stop each worker independently, one after another.

        Yields each worker with the ``Exception`` its ``stop`` raised, or ``None`` once
        the worker is retired. Any other ``BaseException`` propagates at once.
        """
        for worker in workers:
            try:
                worker.stop()
            except Exception as error:
                yield worker, error
            else:
                yield worker, None

    def discard_output(self, q: Any) -> contextlib.AbstractContextManager[None]:
        """Drop the results workers write to ``q`` while they are being stopped."""
        return contextlib.nullcontext()

    def try_put_shutdown(self, q: Any) -> None:
        """Best-effort put of a ``_POOL_SHUTDOWN`` marker onto ``q``.

        Must not block indefinitely: an implementation either puts without blocking or uses a
        bounded timeout, so teardown cannot wedge on a worker that has stopped consuming ``q``.
        """
        raise NotImplementedError

    def close_queue(self, q: Any) -> None:
        """Release this process's handle to ``q`` (a no-op where not applicable)."""
        raise NotImplementedError


class _QueueDiscard:
    """Reads and drops whole messages from a ``multiprocessing.Queue`` at shutdown.

    It reads the queue's pipe as raw bytes and follows the message frames in them, rather
    than calling ``get``. That way the owner never unpickles worker results, and a read
    never blocks on a message whose writer was terminated before it finished writing.
    Each message dropped frees one place in the queue, as ``get`` does, so a worker
    blocked putting onto the full queue goes on.
    """

    # How long the owner waits for the thread that reads the queue to end, once it has
    # asked it to stop. ``None``: until it ends, which a raw read always does.
    join_timeout: float | None = None

    def __init__(self, q: Any, reader: Any) -> None:
        self._q = q
        self._reader = reader
        self._header = bytearray()
        self._remaining = 0

    @classmethod
    def of(cls, q: Any) -> _QueueDiscard | None:
        """Return a discard for ``q``, or ``None`` when ``q`` is not a pipe-based queue."""
        reader = getattr(q, "_reader", None)
        if not isinstance(reader, _CONNECTION_TYPES) or not all(
            hasattr(q, name) for name in ("_rlock", "_sem")
        ):
            return None
        if _RAW_PIPE_DISCARD and isinstance(reader, Connection):
            return _QueueDiscard(q, reader)
        return _MessageDiscard(q, reader)

    @property
    def at_message_boundary(self) -> bool:
        return not self._header and not self._remaining

    def run(
        self, should_stop: Callable[[], bool], lock_timeout: float, until_idle: bool
    ) -> bool:
        """Drop messages until ``should_stop()``, or with ``until_idle`` until none arrive.

        It stops only between messages and never reads past the message it is in, so
        the queue stays usable by its other readers. The one exception is a message
        whose writer sends nothing more for ``_DISCARD_STALL_TIMEOUT`` once stopping is
        requested: that writer died partway through it, so no reader can parse the
        queue any more. Returns whether reading ended at a message boundary. Returns
        ``False`` at once if the read lock stays held for ``lock_timeout``.
        """
        if not self._q._rlock.acquire(timeout=lock_timeout):
            return False
        try:
            stalled_since: float | None = None
            while not (self.at_message_boundary and should_stop()):
                if not self._reader.poll(_DISCARD_POLL_INTERVAL):
                    if self.at_message_boundary:
                        if until_idle:
                            break
                        continue
                    now = time.monotonic()
                    if stalled_since is None:
                        stalled_since = now
                    if should_stop() and now - stalled_since >= _DISCARD_STALL_TIMEOUT:
                        break
                    continue
                stalled_since = None
                data = os.read(self._reader.fileno(), self._next_read_size())
                if not data:
                    break
                self._skip(memoryview(data))
        except (EOFError, OSError, ValueError):
            return False
        finally:
            self._q._rlock.release()
        return self.at_message_boundary

    def _next_read_size(self) -> int:
        """The bytes left in the current header or payload, so a read ends on a boundary."""
        if self._remaining:
            return min(self._remaining, _DISCARD_READ_SIZE)
        header = self._header
        needed = _FRAME_SIZE.size
        if len(header) >= needed and _FRAME_SIZE.unpack_from(header)[0] == -1:
            needed += _LONG_FRAME_SIZE.size
        return needed - len(header)

    def _skip(self, data: memoryview) -> None:
        while data:
            if self._remaining:
                n = min(self._remaining, len(data))
                self._remaining -= n
                data = data[n:]
                continue
            header = self._header
            take = self._next_read_size()
            header += data[:take]
            data = data[take:]
            if self._next_read_size():
                continue
            (size,) = _FRAME_SIZE.unpack_from(header)
            if size == -1:
                (size,) = _LONG_FRAME_SIZE.unpack_from(header, _FRAME_SIZE.size)
            header.clear()
            self._remaining = size
            try:
                self._q._sem.release()
            except ValueError:
                pass


class _MessageDiscard(_QueueDiscard):
    """Reads and drops whole messages of a ``multiprocessing.Queue`` through its connection.

    For a queue whose pipe this process cannot read as raw bytes: on Windows, the pipe is a
    named pipe in message mode. ``recv_bytes`` returns the bytes of one message, so the
    owner does not unpickle worker results here either, and the reads always stop between
    messages. A read waits until its message is complete, so a writer that was terminated
    partway through a message can block it. The owner then stops waiting for the reading
    thread after ``join_timeout``.
    """

    join_timeout: float | None = _DISCARD_STALL_TIMEOUT + 2 * _DISCARD_POLL_INTERVAL

    @property
    def at_message_boundary(self) -> bool:
        return True

    def run(
        self, should_stop: Callable[[], bool], lock_timeout: float, until_idle: bool
    ) -> bool:
        """Drop messages until ``should_stop()``, or with ``until_idle`` until none arrive.

        Returns whether reading ended normally, and ``False`` at once if the read lock
        stays held for ``lock_timeout``.
        """
        if not self._q._rlock.acquire(timeout=lock_timeout):
            return False
        try:
            while not should_stop():
                if not self._reader.poll(_DISCARD_POLL_INTERVAL):
                    if until_idle:
                        break
                    continue
                self._reader.recv_bytes()
                try:
                    self._q._sem.release()
                except ValueError:
                    pass
        except (EOFError, OSError, ValueError):
            return False
        finally:
            self._q._rlock.release()
        return True


@contextlib.contextmanager
def _discarding(q: Any) -> Iterator[None]:
    """Drop every message written to ``q`` while the ``with`` block runs."""
    discard = _QueueDiscard.of(q)
    if discard is None:
        yield
        return
    stop = threading.Event()

    def run() -> None:
        while not stop.is_set():
            discard.run(stop.is_set, _DISCARD_POLL_INTERVAL, until_idle=False)
            # Returned before ``stop``: the lock was held, or the pipe closed or failed.
            stop.wait(_DISCARD_POLL_INTERVAL)

    thread = threading.Thread(
        target=run, name="spdl_region_output_discard", daemon=True
    )
    try:
        thread.start()
    except RuntimeError:
        # Interpreter exit: no thread can start, so the workers are stopped as before.
        yield
        return
    try:
        yield
    finally:
        stop.set()
        thread.join(discard.join_timeout)
        if thread.is_alive():
            # A daemon thread, which does not keep the process from exiting.
            _LG.warning(
                "A read of the output queue of an execution region did not end: a "
                "worker was probably terminated while it wrote a result."
            )


class _ProcessWorker(_Worker):
    def __init__(self, proc: Any) -> None:
        self._proc = proc
        # Stops run on other threads; one an interrupt left running must finish before a
        # retry joins or signals the same process.
        self._stop_lock = threading.Lock()
        # Set once a stop succeeds. A stop can finish after an interrupt hid its outcome
        # from the pool, which then stops the worker again; that stop returns at once.
        self._stopped = False

    def stop(self) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            p = self._proc
            if p.pid is None:
                p.close()
                self._stopped = True
                return
            p.join(3)
            if p.exitcode is None:
                p.terminate()
                p.join(5)
            if p.exitcode is None:
                p.kill()
                p.join(5)
            if p.exitcode is None:
                raise TimeoutError("Execution-region process survived kill/join")
            # Named spawn synchronization stays owned until the child is reaped.
            p._spdl_spawn_args = None
            self._stopped = True


class _ProcessBackend(_PoolBackend):
    """Runs each worker in a separate OS process via a ``multiprocessing`` context."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._unstarted: list[Any] = []

    def make_queue(self, maxsize: int) -> Any:
        return self._ctx.Queue(maxsize=maxsize)

    def _pickles_worker_args(self) -> bool:
        return self._ctx.get_start_method() != "fork"

    def pack_shared_args(self, args: tuple[Any, ...]) -> tuple[Any, ...] | bytes:
        return _pickle_shared_args(args, self._ctx.get_start_method())

    def make_serialization_failure_flag(self) -> _SerializationFailureState:
        return _SerializationFailureState(
            self._ctx.Event(), self._ctx.Event(), self._ctx.Event()
        )

    def spawn(
        self,
        target: Callable[..., object],
        args: tuple[Any, ...],
        register: Callable[[_Worker], None],
    ) -> _Worker:
        proc = self._ctx.Process(target=target, args=args, daemon=True)
        # Named spawn synchronization stays owned until the active child is reaped.
        proc._spdl_spawn_args = args
        worker = _ProcessWorker(proc)
        register(worker)
        # Started together by start_spawned: see _process_start.
        self._unstarted.append(proc)
        return worker

    def start_spawned(self) -> None:
        procs, self._unstarted = self._unstarted, []
        _start_processes(procs, self._ctx.get_start_method())

    def stop_workers(
        self, workers: Sequence[_Worker]
    ) -> Iterator[tuple[_Worker, Exception | None]]:
        """Stop the workers concurrently, each as :py:meth:`_ProcessWorker.stop` does.

        A process's stop first waits for it to exit, and a worker blocked on a queue
        never does, so one after another these waits add up across the pool. Every
        worker still gets the same wait before it is terminated. Every stop the pool
        tracks returns before anything is yielded, even when this thread is
        interrupted; one whose thread an interrupt left untracked can still be running,
        and the worker's stop lock orders a retry after it, which then returns at once
        if that stop succeeded. A ``BaseException`` that is not an ``Exception``
        propagates once every outcome has been yielded. At interpreter exit, when no
        thread can be started, the workers are stopped one after another.
        """
        if len(workers) <= 1:
            yield from super().stop_workers(workers)
            return
        outcomes: dict[int, BaseException | None] = {}

        def stop(i: int) -> None:
            try:
                workers[i].stop()
            except BaseException as error:  # noqa: B036 - Raised in the calling thread.
                outcomes[i] = error
            else:
                outcomes[i] = None

        pool = ThreadPoolExecutor(
            min(len(workers), _MAX_CONCURRENT_STOPS),
            thread_name_prefix="spdl_process_stop",
        )
        interrupt: BaseException | None = None
        try:
            try:
                for i in range(len(workers)):
                    pool.submit(stop, i)
            except RuntimeError:
                pass  # Interpreter exit: the rest are stopped one after another below.
            pool.shutdown(wait=True)
        except BaseException as error:  # noqa: B036 - Re-raised below.
            # A KeyboardInterrupt in this thread, say. Every started stop ends within its
            # join, terminate and kill timeouts.
            interrupt = error
            pool.shutdown(wait=True)
        for i, worker in enumerate(workers):
            if i not in outcomes:
                continue
            error = outcomes[i]
            if error is None or isinstance(error, Exception):
                yield worker, error
            elif interrupt is None:
                interrupt = error
        if interrupt is not None:
            raise interrupt
        yield from super().stop_workers(
            [worker for i, worker in enumerate(workers) if i not in outcomes]
        )

    def try_put_shutdown(self, q: Any) -> None:
        # Non-blocking: the queues are bounded and on the error path workers may have stalled
        # on a full ``_out_q`` (the bridge stops draining after relaying an ``_ERROR``) and
        # stopped consuming, so a blocking ``put`` would wedge here forever and never reach the
        # terminate/kill escalation. A dropped marker is fine — the worker is reaped anyway.
        if q._thread is None and (lock := q._wlock) is not None:
            # The retired remote bridge may have stranded its write lock.
            # Region workers only read this queue; dropping the marker is safe.
            if not lock.acquire(False):
                return
            lock.release()
        try:
            q.put_nowait((_POOL_SHUTDOWN, None))
            return
        except _queue.Full:
            pass
        except Exception:
            # The queue is otherwise unavailable; the worker that misses the marker is
            # reaped by ``stop`` regardless.
            return
        # The input the worker has not read yet will never be needed. Drop it so the marker
        # fits and the worker reads it next, instead of being terminated after its join.
        discard = _QueueDiscard.of(q)
        if discard is None:
            return
        deadline = time.monotonic() + _INPUT_DISCARD_TIMEOUT
        if not discard.run(
            lambda: time.monotonic() >= deadline,
            _INPUT_DISCARD_TIMEOUT,
            until_idle=True,
        ):
            return
        try:
            q.put_nowait((_POOL_SHUTDOWN, None))
        except Exception:
            pass

    def discard_output(self, q: Any) -> contextlib.AbstractContextManager[None]:
        # A worker blocked putting a result onto the full output queue never reads its
        # shutdown marker. Dropping the results lets it finish the items it already
        # holds, read the marker and exit.
        return _discarding(q)

    def close_queue(self, q: Any) -> None:
        # Workers are already reaped, so items still buffered in this process's feeder threads
        # can never be delivered — ``cancel_join_thread`` first so ``join_thread`` does not
        # block forever flushing into a pipe no worker drains.
        q.cancel_join_thread()
        # Close before enqueueing the feeder sentinel: its reader_close callback
        # must not race this close on the same Connection handle.
        q._reader.close()
        q.close()
        feeder = q._thread
        if feeder is not None:
            feeder.join(timeout=_QUEUE_FEEDER_JOIN_TIMEOUT)
            if feeder.is_alive():
                raise TimeoutError("Execution-region queue feeder is still alive")
        q._writer.close()
        q.join_thread()


class _InterpreterWorker(_Worker):
    def __init__(self, interp: Any, thread: Any) -> None:
        self._interp = interp
        self._thread = thread
        self._closed = False

    def stop(self) -> None:
        # A subinterpreter thread cannot be force-killed; it exits when it observes the
        # ``_POOL_SHUTDOWN`` marker broadcast before ``stop``. Join with a bound so a wedged
        # worker cannot hang teardown forever.
        if self._closed:
            return
        if self._thread is not None:
            self._thread.join(timeout=_INTERPRETER_JOIN_TIMEOUT)
            if self._thread.is_alive():
                raise TimeoutError(
                    "Execution-region subinterpreter thread is still alive"
                )
        try:
            self._interp.close()
        except Exception:
            _LG.warning(
                "Failed to close subinterpreter worker; cleanup remains pending.",
                exc_info=True,
            )
            raise
        self._closed = True


class _InterpreterHandle(Protocol):
    @property
    def id(self) -> int: ...

    def is_running(self) -> bool: ...

    def close(self) -> None: ...

    def call_in_thread(
        self, target: Callable[..., object], /, *args: object
    ) -> threading.Thread: ...


class _InterpretersModule(Protocol):
    InterpreterError: type[Exception]

    def create(self) -> _InterpreterHandle: ...

    def list_all(self) -> list[_InterpreterHandle]: ...

    def create_queue(self, *, maxsize: int = 0) -> _Queue[object]: ...


class _InterpreterBackend(_PoolBackend):
    """Runs each worker in a Python subinterpreter via :py:mod:`concurrent.interpreters`.

    Requires Python 3.14+. Subinterpreters share the process (no ``mp_context``); an
    ``interpreters.Queue`` transports items by pickling, like an ``mp.Queue``.
    """

    def __init__(self) -> None:
        self._interpreters: _InterpretersModule = import_module(  # type: ignore[assignment]
            "concurrent.interpreters"
        )

    def make_queue(self, maxsize: int) -> _Queue[object]:
        return self._interpreters.create_queue(maxsize=maxsize)

    def make_serialization_failure_flag(self) -> None:
        # ``interpreters.Queue.put`` serializes synchronously and raises in its caller, so its
        # original exception already reaches the pipeline directly. The process backend needs
        # the state + feeder hook only because ``mp.Queue`` serializes later on a background
        # thread, where an error would otherwise be dropped. This intentional difference keeps
        # the subinterpreter path synchronous instead of translating it through ``_ERROR``.
        return None

    def spawn(
        self,
        target: Callable[..., object],
        args: tuple[Any, ...],
        register: Callable[[_Worker], None],
    ) -> _Worker:
        interp = self._interpreters.create()
        worker = _InterpreterWorker(interp, None)
        register(worker)
        worker._thread = interp.call_in_thread(target, *args)
        return worker

    def try_put_shutdown(self, q: Any) -> None:
        # Best-effort but *bounded*: unlike the process backend, a subinterpreter worker that
        # misses this marker cannot be force-killed -- it would block on join and leak the
        # interpreter (its ``close()`` is skipped while still running). So try a little harder
        # than a non-blocking put: a short blocking put lets a briefly-full queue drain a slot.
        # The timeout still caps teardown latency and avoids wedging on a worker that has
        # stopped consuming (e.g. stalled on a full output queue after an error).
        try:
            q.put((_POOL_SHUTDOWN, None), timeout=_INTERPRETER_SHUTDOWN_PUT_TIMEOUT)
        except Exception:
            pass

    def close_queue(self, q: Any) -> None:
        # ``interpreters.Queue`` has no close(); nothing to release on this side.
        pass


def _arena_resource_names(arena: object) -> tuple[str, ...]:
    """Recognize existing pool/ring allocation names without a new backend protocol."""
    control = getattr(arena, "_ctrl_name", None)
    segments = getattr(arena, "_seg_names", ())
    if isinstance(control, str) and isinstance(segments, (list, tuple)):
        if all(isinstance(name, str) for name in segments):
            return (control, *segments)
    ring = getattr(arena, "_shm_name", None)
    return (ring,) if isinstance(ring, str) else ()


def _borrow_arena_objects(value: object | None, workers: int) -> list[ArenaProtocol]:
    if value is None:
        return []
    objects = list(value) if type(value) is tuple else [value]
    if len(objects) != workers:
        raise ValueError(
            f"Arena transport needs {workers} independent objects; got {len(objects)}"
        )
    identities: set[int] = set()
    names: set[str] = set()
    for arena in objects:
        if not _is_arena_backend(arena):
            raise TypeError("Arena object must provide storage endpoint hooks")
        resources = _arena_resource_names(arena)
        if id(arena) in identities or names.intersection(resources):
            raise ValueError("Arena transport requires independent SPSC allocations")
        identities.add(id(arena))
        names.update(resources)
    return cast(list[ArenaProtocol], objects)


class _SubprocessPipelinePool:
    """Main-process handle to a set of workers running a fused sub-pipeline.

    ``backend`` selects the worker kind (process or subinterpreter); everything else — the
    per-worker input queues, the shared output queue, and the shutdown/reap protocol — is
    identical across backends.
    """

    def __init__(
        self,
        backend: _PoolBackend,
        max_workers: int,
        sub_config: PipelineConfig[Any],
        build_kwargs: dict[str, Any],
        initializer: Callable[..., object] | None,
        initargs: tuple[Any, ...],
        continuous: bool = False,
        input_buffer_size: int = 1,
        output_buffer_size: int = 1,
        input_arena: object | None = None,
        output_arena: object | None = None,
    ) -> None:
        # Bound the queues so a slow consumer/producer applies backpressure rather than
        # buffering without limit. Sized to keep every worker fed, plus in-flight slack.
        # The bound counts *messages*, so with a buffer size above 1 the in-flight item
        # bound is this times that. Left as-is deliberately: the depth is what keeps workers
        # pipelined, and shrinking it in proportion would stall the pool at large sizes.
        size = _fused_queue_capacity(max_workers)
        self._backend = backend
        self._initializer = initializer
        self._initargs = initargs
        self._continuous = continuous
        self._input_buffer_size = input_buffer_size
        self._output_buffer_size = output_buffer_size
        self._closed = False
        self._retired = False
        self._owner_pid = os.getpid()
        self._shutdown_lock = threading.Lock()
        self._workers: list[_Worker] = []
        self._in_qs: list[Any] = []
        self._out_q: Any = None
        self._max_workers = max_workers
        self._input_serialization_failed = backend.make_serialization_failure_flag()
        self._output_serialization_failed = backend.make_serialization_failure_flag()
        self._input_arenas = _borrow_arena_objects(input_arena, max_workers)
        self._output_arenas = _borrow_arena_objects(output_arena, max_workers)
        self._borrowed_arenas = (*self._input_arenas, *self._output_arenas)
        identities: set[int] = set()
        names: set[str] = set()
        for arena in self._borrowed_arenas:
            resources = _arena_resource_names(arena)
            if id(arena) in identities or names.intersection(resources):
                raise ValueError("Ingress and egress need independent arena objects")
            identities.add(id(arena))
            names.update(resources)
        for arena in self._borrowed_arenas:
            # A previous region that stopped early left its stop flag set.
            resume = getattr(arena, "_resume_region", None)
            if callable(resume):
                resume()
        try:
            self._out_q = backend.make_queue(size)
            # One queue per worker ensures a fast peer cannot steal another's
            # _SESSION_END, report duplicate _DONE and drop the slow peer's tail.
            # Continuous mode also needs one queue per worker to broadcast epochs.
            for _ in range(max_workers):
                self._in_qs.append(backend.make_queue(size))
            shared_args = backend.pack_shared_args(
                (sub_config, build_kwargs, continuous, initializer, initargs)
            )
            for i in range(max_workers):
                worker = backend.spawn(
                    _pipeline_worker_loop,
                    (
                        self._in_qs[i],
                        self._out_q,
                        i,
                        shared_args,
                        self._output_serialization_failed,
                        output_buffer_size,
                        self._input_arenas[i] if self._input_arenas else None,
                        self._output_arenas[i] if self._output_arenas else None,
                    ),
                    self._workers.append,
                )
                assert worker is self._workers[-1]
            backend.start_spawned()
        except BaseException:
            try:
                self.shutdown()
            except BaseException:  # noqa: B036 - retain roots and preserve construction failure
                _LG.exception("Execution-region construction cleanup is still pending")
            raise

    def _reap(self) -> list[Exception]:
        """Attempt every worker independently, retaining only unfinished retirements."""
        errors: list[Exception] = []
        for worker, error in self._backend.stop_workers(self._workers[:]):
            if error is None:
                self._workers.remove(worker)
            else:
                errors.append(error)
        return errors

    def make_handle(self) -> _SubprocessPipelineHandle:
        """Create the picklable submit-side handle that rides in the pipeline config."""
        if self._closed:
            raise RuntimeError("Execution-region pool shutdown has started")
        return _SubprocessPipelineHandle(
            self._in_qs,
            self._out_q,
            self._max_workers,
            self._continuous,
            self._input_serialization_failed,
            self._output_serialization_failed,
            self._input_buffer_size,
            self._output_buffer_size,
            self._input_arenas,
            self._output_arenas,
        )

    def _interrupt_arenas(self) -> None:
        """Wake the workers that wait for arena space, so that they can exit.

        The interrupt is not terminal. The arenas stay usable by a later region.
        """
        for arena in self._borrowed_arenas:
            interrupt = getattr(arena, "_interrupt_region", None)
            if callable(interrupt):
                try:
                    interrupt()
                except Exception:
                    _LG.warning("Failed to interrupt a region arena.", exc_info=True)

    def _broadcast_shutdown(self) -> list[Exception]:
        """Attempt bounded shutdown delivery independently for every input queue."""
        errors: list[Exception] = []
        for q in self._in_qs:
            try:
                self._backend.try_put_shutdown(q)
            except Exception as error:
                errors.append(error)
        return errors

    def _close_queues(self) -> list[Exception]:
        """Release successful queue owners and keep failed closes available for retry."""
        errors: list[Exception] = []
        for q in self._in_qs[:]:
            try:
                self._backend.close_queue(q)
            except Exception as error:
                errors.append(error)
            else:
                self._in_qs.remove(q)
        if self._out_q is not None:
            try:
                self._backend.close_queue(self._out_q)
            except Exception as error:
                errors.append(error)
            else:
                self._out_q = None
        return errors

    def shutdown(self) -> None:
        """Retire workers before closing queues; failed steps remain retryable.

        A shutdown request prevents new handles, but it does not prove physical
        retirement. Successful steps are not repeated. Failed cleanup remains
        strongly rooted for an explicit retry even when the caller drops this pool.
        """
        if os.getpid() != self._owner_pid:
            raise RuntimeError("Execution-region pool belongs to another process")
        if not self._shutdown_lock.acquire(blocking=False):
            raise RuntimeError("Execution-region pool cleanup is already in progress")
        try:
            if self._retired:
                return
            _retain_pool_cleanup(self)
            self._closed = True
            if self._workers:
                self._interrupt_arenas()
            errors = self._broadcast_shutdown() if self._workers else []
            if self._workers and self._out_q is not None:
                with self._backend.discard_output(self._out_q):
                    errors.extend(self._reap())
            else:
                errors.extend(self._reap())
            if not self._workers:
                errors.extend(self._close_queues())
            if errors:
                raise ExceptionGroup("Execution-region pool cleanup failed", errors)
            # Caller-owned arenas and initializer state stay rooted until every
            # worker and queue has retired; they are never closed or unlinked here.
            self._borrowed_arenas = ()
            self._input_arenas = []
            self._output_arenas = []
            self._initializer = None
            self._initargs = ()
            self._retired = True
            _release_pool_cleanup(self)
        finally:
            self._shutdown_lock.release()


def _shutdown_pipeline_pools(pools: Sequence[_SubprocessPipelinePool]) -> None:
    errors: list[BaseException] = []
    owned: list[_SubprocessPipelinePool] = []
    for pool in pools:
        try:
            _retain_pool_cleanup(pool)
        except RuntimeError as error:
            errors.append(error)
        else:
            owned.append(pool)
    for pool in owned:
        try:
            pool.shutdown()
        except BaseException as error:  # noqa: B036 - attempt all acquired cleanup owners
            errors.append(error)
        else:
            _release_pool_cleanup(pool)
    if errors:
        raise BaseExceptionGroup("Execution-region pools failed to shut down", errors)
