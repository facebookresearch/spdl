# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterator
from typing import overload, Protocol

# Importing `spdl.io.lib` instead of `spdl.io.lilb._archive`
# so as to delay the import of C++ extension module
from . import lib as _libspdl

__all__ = ["iter_tarfile"]


class SupportsRead(Protocol):
    def read(self, n: int = -1) -> bytes: ...


@overload
def iter_tarfile(src: SupportsRead) -> Iterator[tuple[str, bytes]]: ...


@overload
def iter_tarfile(
    src: bytes | memoryview,
) -> Iterator[tuple[str, memoryview]]: ...


def iter_tarfile(
    src: bytes | memoryview | SupportsRead,
) -> Iterator[tuple[str, memoryview]] | Iterator[tuple[str, bytes]]:
    """**[Experimental]** Parse a TAR file and yields file path and its contents.

    .. versionchanged:: 0.10.0
       For ``bytes`` input, the memoryviews of different files no longer share
       one buffer export.

    .. seealso::

       :ref:`example-benchmark-tarfile`
          A benchmark script that compares the performance of ``iter_tarfile`` function with
          Python's built-in ``tarfile`` module.

    Args:
        src: Source data.
            A ``bytes`` object containing all the data or a file-like object
            (only a read method i.e. ``read(n: int) -> bytes`` is required).

    Yields
        If the source is ``bytes``, then it yields a series of tuples
        consist of the file name and a memoryview of the contents.
        The memoryview of each file is independent from the others,
        so different threads can use them at the same time,
        also in the free-threaded build of Python.
        (If the source is a ``memoryview``, the memoryviews share the buffer
        of the source.)

        If the source is a file-like object, then it yields a series of
        tuples consist of the file name and its contents (in ``bytes``).

    .. admonition:: Example - Parsing an in-memory TAR file.

       .. code-block::

          with open(path, "rb") as f:
              data = f.read()

          for filepath, contents_view in iter_tarfile(tar_data):
              print(f"File: {filepath}, ({len(contents_view)} bytes)")
              print(f"Preview: {contents_view[:30]}")

    .. admonition:: Example - Parsing a TAR file from a file-like object.

       .. code-block::

          with open(path, "rb") as f:
              for filepath, contents in iter_tarfile(f):
                  print(f"File: {filepath}, ({len(contents)} bytes)")
                  print(f"Preview: {contents[:30]}")
    """
    match src:
        case bytes():
            # Each yielded view is the only export of its own managed buffer.
            for name, offset, size in _libspdl._archive.parse_tar(memoryview(src)):
                yield name, memoryview(src)[offset : offset + size]
        case memoryview():
            mv = memoryview(src)
            for name, offset, size in _libspdl._archive.parse_tar(mv):
                yield name, mv[offset : offset + size]
        case _:
            yield from _libspdl._archive.parse_tar(src)
