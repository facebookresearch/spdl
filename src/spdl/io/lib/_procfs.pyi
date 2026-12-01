# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

PROC_FIELDS: tuple[str, ...]
THREAD_FIELDS: tuple[str, ...]

def _sample(
    pids: Sequence[int],
    threads: bool = True,
    smaps_rollup: bool = False,
    proc_root: str = "/proc",
    files: Sequence[str] = (),
) -> tuple[bytes, bytes, bytes, tuple[bytes | None, ...]]: ...
def _list_pids(proc_root: str = "/proc") -> bytes: ...
def _read_parents(pids: Sequence[int], proc_root: str = "/proc") -> bytes: ...
def _walk_children(root_pid: int, proc_root: str = "/proc") -> bytes | None: ...
