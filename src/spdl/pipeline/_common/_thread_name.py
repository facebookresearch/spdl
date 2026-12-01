# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Give threads OS-level names, so per-thread tools can attribute work to them.

Python 3.14+ sets the OS thread name (``/proc/<pid>/task/<tid>/comm``) from the Python
thread name, truncated to the kernel's 15-byte limit. Earlier versions leave every thread
named after the executable (e.g. ``python3.12``), so per-thread CPU time and page faults
cannot be attributed. The helpers here set it explicitly on every supported version, and
keep a trailing index when shortening, so ``spdl_worker_thread_12`` becomes
``spdl_worker_t12`` rather than ``spdl_worker_thr``.
"""

from __future__ import annotations

import ctypes
import re
import sys
import threading
from collections.abc import Callable
from typing import Any

__all__ = [
    "_named_initializer",
    "_os_thread_name",
    "_set_os_thread_name",
]

# The kernel's TASK_COMM_LEN is 16 bytes including the terminating NUL.
_MAX_LEN = 15
_PR_SET_NAME = 15
_SUFFIX = re.compile(r"_?(\d+)$")

_prctl: Callable[..., int] | None = None
_prctl_loaded = False


def _os_thread_name(name: str) -> str:
    """Shorten ``name`` to the OS limit, keeping a trailing index if there is one."""
    data = name.encode("utf-8", errors="replace")
    if len(data) <= _MAX_LEN:
        return name
    if (m := _SUFFIX.search(name)) is not None:
        suffix = m.group(1)
        head = name[: m.start()].encode("utf-8", errors="replace")
        head = head[: _MAX_LEN - len(suffix)]
        return head.decode("utf-8", errors="ignore") + suffix
    return data[:_MAX_LEN].decode("utf-8", errors="ignore")


def _get_prctl() -> Callable[..., int] | None:
    global _prctl, _prctl_loaded
    if not _prctl_loaded:
        _prctl_loaded = True
        if sys.platform.startswith("linux"):
            try:
                _prctl = ctypes.CDLL(None, use_errno=True).prctl
            except (OSError, AttributeError):
                _prctl = None
    return _prctl


def _set_os_thread_name(name: str | None = None) -> None:
    """Set the calling thread's OS name (Linux only; a no-op elsewhere).

    Args:
        name: The name to set. Defaults to the Python name of the calling thread.
    """
    if (prctl := _get_prctl()) is None:
        return
    if name is None:
        name = threading.current_thread().name
    buf = ctypes.create_string_buffer(
        _os_thread_name(name).encode("utf-8", errors="replace")
    )
    prctl(_PR_SET_NAME, buf, 0, 0, 0)


def _named_initializer(
    initializer: Callable[..., object] | None = None, *initargs: Any
) -> None:
    """Thread-pool initializer that names the thread, then runs ``initializer``."""
    _set_os_thread_name()
    if initializer is not None:
        initializer(*initargs)
