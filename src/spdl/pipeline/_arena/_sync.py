# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Conservative process liveness and non-acknowledging capacity wakes."""

from __future__ import annotations

import os
import sys
from multiprocessing.synchronize import Semaphore

__all__ = ["_process_exists", "_RegionStopped", "_signal_space"]


def _process_exists(pid: int) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        import _winapi

        if not 0 < pid <= 0xFFFFFFFF:
            return True
        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
        except OSError as error:
            return error.winerror != 87  # ERROR_INVALID_PARAMETER: no such PID.
        try:
            try:
                return _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0
            finally:
                _winapi.CloseHandle(handle)
        except OSError:
            return True
    if os.name != "posix":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _signal_space(signal: Semaphore) -> None:
    """Coalesce one pending wake while the caller owns the allocator lock.

    The semaphore starts empty. Borrowing and restoring an available token, or
    queuing one when empty, never waits for a receiver acknowledgement. Consumers
    take tokens outside the allocator lock and recheck the real capacity/state;
    successful admission or cancellation hands off another wake when required.
    No CPython Condition waiter counters are read, reset or repaired.
    """
    signal.acquire(False)
    signal.release()


class _RegionStopped(BufferError):
    """A producer of a stopping execution region was woken while it waited for space.

    The region does not need the output any more, so the worker stops without
    reporting an error.
    """
