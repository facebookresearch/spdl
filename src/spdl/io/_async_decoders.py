# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Event-loop support shared by the asynchronous hardware video decoders.

The decoders (e.g. :py:class:`CudaVideoDecoders`) complete each clip's native
future on their own threads, without the GIL. For ``decode_async``, the
native future also pushes its ID to a completion queue of the caller's event
loop. :py:class:`_EventLoops` keeps one such queue per event loop and
completes the asyncio futures from the native futures on the loop thread.
It depends only on the native future and the completion queue of
``libspdl_core``, not on the decoder backend.
"""

from __future__ import annotations

import asyncio
import socket
import sys
import threading
from collections.abc import Callable
from typing import Any, Generic, Protocol, TypeVar

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


class _NativeFuture(Protocol[T_co]):
    """The part of :py:class:`concurrent.futures.Future` that the native
    future of a clip implements."""

    def result(self, timeout: float | None = None) -> T_co: ...
    def exception(self, timeout: float | None = None) -> BaseException | None: ...
    def done(self) -> bool: ...
    @property
    def id(self) -> int: ...


class _LoopState(Generic[T]):
    """Completion queue and pending futures of one event loop.

    The decoding threads signal completions without the GIL: through a file
    descriptor (``"fd"``, the default on POSIX), or by sending one byte on one
    end of a socket pair (``"socket"``, the default on Windows). The loop
    watches the descriptor or the other socket with ``add_reader``, or, if
    the loop has no ``add_reader`` (the proactor loop of Windows), with one
    reader task. Either way, the loop does not use a thread per clip.

    The queue reports the IDs of the completed clips; ``pending`` maps each ID
    to the asyncio future to complete and the native future that holds the
    result.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        transport: str,
        make_queue: Callable[..., Any],
    ) -> None:
        self.loop = loop
        self.pending: dict[int, tuple[asyncio.Future[T], _NativeFuture[T]]] = {}
        self._fd = -1
        self._sock: socket.socket | None = None
        self._task: asyncio.Task[None] | None = None
        # Set by `detach_when_idle`: detach once the pending clips are done.
        self._closing = False
        self._detached = False
        if transport == "fd":
            self.queue: Any = make_queue()
            self._fd = self.queue.fileno()
            loop.add_reader(self._fd, self.on_ready)
            return
        rsock, wsock = socket.socketpair()
        rsock.setblocking(False)
        wsock.setblocking(False)
        # The native queue owns the sending end, so that the decoding threads
        # never send on a closed (or reused) socket.
        self.queue = make_queue(wsock.detach())
        self._sock = rsock
        try:
            loop.add_reader(rsock, self._on_readable)
        except NotImplementedError:
            self._task = loop.create_task(self._read())

    def _on_readable(self) -> None:
        sock = self._sock
        assert sock is not None
        try:
            while sock.recv(4096):
                pass
        except BlockingIOError:
            pass
        self.on_ready()

    async def _read(self) -> None:
        sock = self._sock
        assert sock is not None
        while await self.loop.sock_recv(sock, 4096):
            self.on_ready()

    def on_ready(self) -> None:
        for clip_id in self.queue.drain():
            entry = self.pending.pop(clip_id, None)
            if entry is None:
                continue
            fut, native = entry
            if fut.done():
                continue
            try:
                fut.set_result(native.result(0))
            except Exception as e:
                fut.set_exception(e)
        if self._closing and not self.pending:
            self.detach()

    def detach_when_idle(self) -> None:
        """Detach once the pending clips are done. Called after a shutdown,
        when no clip can be added."""
        self._closing = True
        self.on_ready()

    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        self.on_ready()
        if self._task is not None:
            self._task.cancel()
        elif self._fd >= 0:
            self.loop.remove_reader(self._fd)
        elif self._sock is not None:
            self.loop.remove_reader(self._sock)
        self.close()

    def close(self) -> None:
        # Drops the completions not drained yet and the pending results.
        self.queue.close()
        self.pending.clear()
        if self._sock is not None:
            self._sock.close()


class _EventLoops(Generic[T]):
    """The completion queues of the event loops that use one decoder object.

    Args:
        make_queue: The completion queue type of the backend's extension
            module: ``make_queue()`` signals through a file descriptor and
            ``make_queue(socket)`` through a socket whose ownership it takes.
    """

    def __init__(self, make_queue: Callable[..., Any]) -> None:
        self._make_queue = make_queue
        self._states: dict[asyncio.AbstractEventLoop, _LoopState[T]] = {}
        self._lock = threading.Lock()
        # Set by `close`. No loop state is created afterwards.
        self._closed = False
        self.transport: str = "socket" if sys.platform == "win32" else "fd"

    def __contains__(self, loop: asyncio.AbstractEventLoop) -> bool:
        return loop in self._states

    def __len__(self) -> int:
        return len(self._states)

    def submit(
        self, decode_future: Callable[[Any], _NativeFuture[T]]
    ) -> asyncio.Future[T]:
        """Queue a clip for the running event loop.

        Args:
            decode_future: Queues the clip with the given completion queue and
                returns its native future.

        Returns:
            The asyncio future, completed on the running loop.
        """
        loop = asyncio.get_running_loop()
        state = self.get(loop)
        fut = loop.create_future()
        native = decode_future(state.queue)
        state.pending[native.id] = (fut, native)
        return fut

    def get(self, loop: asyncio.AbstractEventLoop) -> _LoopState[T]:
        """Return the state of ``loop``, creating it if needed.

        Raises:
            RuntimeError: The decoders have been shut down.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("The decoders have been shut down.")
            # Forget the loops that were closed (e.g. by earlier `asyncio.run`
            # calls), so that their queues and file descriptors are released.
            for closed in [lp for lp in self._states if lp.is_closed()]:
                self._states.pop(closed).close()
            if (state := self._states.get(loop)) is None:
                state = self._states[loop] = _LoopState(
                    loop, self.transport, self._make_queue
                )
            return state

    def close(self, wait: bool = True) -> None:
        """Release every loop's queue, after the shutdown of the decoders.

        A loop that is still open detaches on its own thread. With
        ``wait=True`` (the decoders finished every clip), it completes the
        drained clips and detaches right away; otherwise it detaches once its
        pending clips are done.
        """
        with self._lock:
            self._closed = True
            states, self._states = list(self._states.values()), {}
        for state in states:
            try:
                state.loop.call_soon_threadsafe(
                    state.detach if wait else state.detach_when_idle
                )
            except RuntimeError:
                # The loop is closed (possibly by another thread just now), so
                # it runs no callback: release its queue here.
                state.close()
