# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`ChainedBuffer` and `FileWriter` keep the written bytes exactly, without
moving them, and release the GIL for large writes."""

import os
import sys
import tempfile
import threading
import time
import unittest

import numpy as np
import spdl.io


def _bytes(n: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, n).astype(np.uint8).tobytes()


class _Counter:
    """Counts in a Python thread, to see whether another thread holds the GIL."""

    def __init__(self) -> None:
        self.n = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        while not self.stop.is_set():
            self.n += 1

    def __enter__(self) -> "_Counter":
        self.thread.start()
        time.sleep(0.05)
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()


class WriterTest(unittest.TestCase):
    def test_base_has_no_constructor(self) -> None:
        with self.assertRaises(TypeError):
            spdl.io.Writer()
        self.assertTrue(issubclass(spdl.io.ChainedBuffer, spdl.io.Writer))
        self.assertTrue(issubclass(spdl.io.FileWriter, spdl.io.Writer))


class ChainedBufferTest(unittest.TestCase):
    def test_write_and_getvalue(self) -> None:
        """Bytes-like objects of all kinds are written in order."""
        buf = spdl.io.ChainedBuffer()
        parts = [
            b"abc",
            bytearray(b"de"),
            memoryview(b"fgh"),
            np.arange(3, dtype=np.uint8),
        ]

        sizes = [buf.write(p) for p in parts]

        self.assertEqual(sizes, [3, 2, 3, 3])
        self.assertEqual(buf.getvalue(), b"abcdefgh\x00\x01\x02")
        self.assertEqual(len(buf), 11)
        self.assertEqual(buf.tell(), 11)
        # `getvalue` does not change the buffer.
        self.assertEqual(buf.getvalue(), b"abcdefgh\x00\x01\x02")

    def test_blocks_do_not_move(self) -> None:
        """Earlier blocks keep their address and content after more writes,
        and the block sizes grow up to the maximum."""
        buf = spdl.io.ChainedBuffer()
        data = _bytes(30 << 20)
        buf.write(data[:1000])
        first = buf._blocks()  # type: ignore[attr-defined]

        offset = 1000
        for size in (20000, 50000, 1 << 20, 9 << 20, 19 << 20):
            buf.write(data[offset : offset + size])
            offset += size
            blocks = buf._blocks()  # type: ignore[attr-defined]
            self.assertEqual(blocks[0][:2], first[0][:2])

        blocks = buf._blocks()  # type: ignore[attr-defined]
        capacities = [c for _, c, _ in blocks]
        self.assertEqual(capacities[0], 16 * 1024)
        for a, b in zip(capacities, capacities[1:], strict=False):
            self.assertTrue(b >= a or b >= 4 << 20)
        self.assertTrue(all(c <= 4 << 20 or c == u for _, c, u in blocks))
        self.assertEqual(sum(u for _, _, u in blocks), offset)
        self.assertEqual(buf.getvalue(), data[:offset])

    def test_large_write_is_one_block(self) -> None:
        """A write larger than the next block gets one block of its size."""
        buf = spdl.io.ChainedBuffer()
        data = _bytes(10 << 20)

        buf.write(data)

        self.assertEqual([(c, u) for _, c, u in buf._blocks()], [(10 << 20, 10 << 20)])  # type: ignore[attr-defined]
        self.assertEqual(buf.getvalue(), data)

    def test_read_consumes_from_front(self) -> None:
        buf = spdl.io.ChainedBuffer()
        data = _bytes(100000)
        buf.write(data[:40000])
        buf.write(data[40000:])

        self.assertEqual(buf.read(10), data[:10])
        self.assertEqual(len(buf), 100000 - 10)
        self.assertEqual(buf.read(50000), data[10:50010])
        self.assertEqual(buf.getvalue(), data[50010:])
        self.assertEqual(buf.read(), data[50010:])
        self.assertEqual(len(buf), 0)
        self.assertEqual(buf.read(), b"")
        self.assertEqual(buf.tell(), 100000)

        buf.write(b"xyz")
        self.assertEqual(buf.read(-1), b"xyz")

    def test_memoryview(self) -> None:
        """The first export joins the blocks; later exports reuse the block."""
        buf = spdl.io.ChainedBuffer()
        data = _bytes(200000)
        for i in range(0, len(data), 30000):
            buf.write(data[i : i + 30000])
        buf.read(5)
        self.assertGreater(len(buf._blocks()), 1)  # type: ignore[attr-defined]

        with memoryview(buf) as view:
            self.assertTrue(view.readonly)
            self.assertEqual(view.format, "B")
            self.assertEqual(bytes(view), data[5:])
            blocks = buf._blocks()  # type: ignore[attr-defined]
            self.assertEqual(len(blocks), 1)
            with memoryview(buf) as view2:
                self.assertEqual(buf._blocks(), blocks)  # type: ignore[attr-defined]
                self.assertEqual(bytes(view2), data[5:])
        np.testing.assert_array_equal(
            np.frombuffer(buf, dtype=np.uint8),
            np.frombuffer(data[5:], dtype=np.uint8),
        )

    def test_empty_memoryview(self) -> None:
        buf = spdl.io.ChainedBuffer()
        with memoryview(buf) as view:
            self.assertEqual(len(view), 0)
            self.assertEqual(bytes(view), b"")

    def test_buffer_error_while_exported(self) -> None:
        """`write` and `read` raise `BufferError` while a view is exported."""
        buf = spdl.io.ChainedBuffer()
        buf.write(b"abc")
        view = memoryview(buf)
        with self.assertRaises(BufferError):
            buf.write(b"d")
        with self.assertRaises(BufferError):
            buf.read(1)
        with self.assertRaises(BufferError):
            buf.write(b"")
        self.assertEqual(buf.getvalue(), b"abc")
        self.assertEqual(len(buf), 3)
        view.release()
        buf.write(b"d")
        self.assertEqual(buf.read(), b"abcd")

    def test_writable_export_is_refused(self) -> None:
        """The views are read only, and a refused export leaves no view."""
        buf = spdl.io.ChainedBuffer()
        buf.write(b"abc")
        arr = np.frombuffer(buf, dtype=np.uint8)
        self.assertFalse(arr.flags.writeable)
        with self.assertRaises(ValueError):
            arr.setflags(write=True)
        del arr
        buf.write(b"d")
        self.assertEqual(buf.getvalue(), b"abcd")

    def test_write_errors(self) -> None:
        buf = spdl.io.ChainedBuffer()
        with self.assertRaises(TypeError):
            buf.write("abc")  # type: ignore[arg-type]
        with self.assertRaises((BufferError, ValueError)):
            buf.write(np.arange(6, dtype=np.uint8).reshape(2, 3)[:, ::2])

    def test_threads(self) -> None:
        """Writes from many threads: every byte is kept, chunks are not mixed."""
        buf = spdl.io.ChainedBuffer()
        chunk = 1000

        def run(i: int) -> None:
            data = bytes([i]) * chunk
            for _ in range(200):
                buf.write(data)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        value = buf.getvalue()
        self.assertEqual(len(value), 16 * 200 * chunk)
        for k in range(0, len(value), chunk):
            self.assertEqual(len(set(value[k : k + chunk])), 1)
        for i in range(16):
            self.assertEqual(value.count(bytes([i])), 200 * chunk)

    def test_gil_released_for_large_writes(self) -> None:
        """Another Python thread runs while a large write copies the bytes."""
        data = np.zeros(1 << 30, dtype=np.uint8)
        buf = spdl.io.ChainedBuffer()
        with _Counter() as counter:
            before = counter.n
            buf.write(data)
            after = counter.n
        self.assertEqual(len(buf), 1 << 30)
        self.assertGreater(after, before)


class FileWriterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "out.bin")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Uses /dev/full.")
    def test_failed_write(self) -> None:
        """After a failed write, the writer refuses more writes, `tell` counts
        only the accepted bytes, and `close` works."""
        writer = spdl.io.FileWriter("/dev/full")
        with self.assertRaises(OSError):
            writer.write(b"x" * (4 << 20))
        self.assertLess(writer.tell(), 4 << 20)
        with self.assertRaises(RuntimeError):
            writer.write(b"x")
        writer.close()
        self.assertTrue(writer.closed)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Byte paths.")
    def test_error_with_non_utf8_path(self) -> None:
        """A path that is not valid UTF-8 still gives `OSError`."""
        name = os.fsdecode(b"missing\xff")
        with self.assertRaises(FileNotFoundError):
            spdl.io.FileWriter(os.path.join(self.dir.name, name, "out.bin"))

    def tearDown(self) -> None:
        self.dir.cleanup()

    def test_round_trip(self) -> None:
        data = _bytes(3 << 20)
        with spdl.io.FileWriter(self.path) as writer:
            for i in range(0, len(data), 100000):
                self.assertEqual(
                    writer.write(data[i : i + 100000]), len(data[i : i + 100000])
                )
            writer.flush()
            self.assertEqual(writer.tell(), len(data))
        self.assertTrue(writer.closed)
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), data)

    def test_truncate_and_append(self) -> None:
        with spdl.io.FileWriter(self.path) as writer:
            writer.write(b"abcdef")
        with spdl.io.FileWriter(self.path) as writer:
            writer.write(b"xy")
        with spdl.io.FileWriter(self.path, append=True) as writer:
            writer.write(b"z")
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), b"xyz")

    def test_pathlike_and_close(self) -> None:
        import pathlib

        writer = spdl.io.FileWriter(pathlib.Path(self.path))
        writer.write(memoryview(b"abc"))
        writer.close()
        writer.close()
        with self.assertRaises(ValueError):
            writer.write(b"d")
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), b"abc")

    def test_errors(self) -> None:
        with self.assertRaises(OSError):
            spdl.io.FileWriter(os.path.join(self.dir.name, "missing", "out.bin"))

    def test_threads(self) -> None:
        chunk = 4096
        with spdl.io.FileWriter(self.path) as writer:

            def run(i: int) -> None:
                data = bytes([i]) * chunk
                for _ in range(100):
                    writer.write(data)

            threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        with open(self.path, "rb") as f:
            value = f.read()
        self.assertEqual(len(value), 8 * 100 * chunk)
        for k in range(0, len(value), chunk):
            self.assertEqual(len(set(value[k : k + chunk])), 1)

    def test_gil_released(self) -> None:
        """A write of a large array does not hold the GIL."""
        data = np.zeros(256 << 20, dtype=np.uint8)
        with spdl.io.FileWriter(self.path) as writer, _Counter() as counter:
            before = counter.n
            writer.write(data)
            after = counter.n
        self.assertGreater(after, before)
        self.assertEqual(os.path.getsize(self.path), 256 << 20)


@unittest.skipUnless(sys.platform.startswith("linux"), "O_DIRECT is for Linux.")
class FileWriterDirectTest(unittest.TestCase):
    def setUp(self) -> None:
        # Not /tmp if possible, which can be a tmpfs without O_DIRECT. Then the
        # direct writer uses its fallback, which the tests accept too.
        try:
            self.dir = tempfile.TemporaryDirectory(dir=os.getcwd())
        except OSError:
            self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "out.bin")

    def tearDown(self) -> None:
        self.dir.cleanup()

    def _modes(self) -> list[dict[str, bool]]:
        return [
            {"direct": False},
            {"direct": True},
            {"direct": True, "_force_fallback": True},
        ]

    def test_mode(self) -> None:
        with spdl.io.FileWriter(self.path, direct=False) as w:
            self.assertEqual(w.mode, "buffered")
        with spdl.io.FileWriter(self.path) as w:
            # The default.
            self.assertIn(w.mode, ("direct", "dontneed"))
        with spdl.io.FileWriter(self.path, direct=True) as w:
            self.assertIn(w.mode, ("direct", "dontneed"))
            self.assertGreaterEqual(w._alignment, 4096)  # type: ignore[attr-defined]
            self.assertEqual(w._buffer_size % w._alignment, 0)  # type: ignore[attr-defined]
        with spdl.io.FileWriter(self.path, direct=True, _force_fallback=True) as w:
            self.assertEqual(w.mode, "dontneed")
        with spdl.io.FileWriter(self.path, direct=True, append=True) as w:
            self.assertEqual(w.mode, "dontneed")

    def test_sizes_around_the_alignment(self) -> None:
        """The files are the same in all modes, also when the size is not a
        multiple of the alignment or of the buffer."""
        with spdl.io.FileWriter(self.path, direct=True) as w:
            align, bufsize = w._alignment, w._buffer_size  # type: ignore[attr-defined]
        sizes = [
            0,
            1,
            align - 1,
            align,
            align + 1,
            3 * align + 17,
            bufsize - 1,
            bufsize,
            bufsize + 1,
            2 * bufsize + align + 5,
        ]
        for size in sizes:
            data = _bytes(size, seed=size)
            for kwargs in self._modes():
                with self.subTest(size=size, **kwargs):
                    with spdl.io.FileWriter(self.path, **kwargs) as w:
                        # Writes of uneven sizes.
                        for i in range(0, size, 3001):
                            w.write(data[i : i + 3001])
                    with open(self.path, "rb") as f:
                        self.assertEqual(f.read(), data)

    def test_flush_then_more_writes(self) -> None:
        """After a flush, the file has the bytes so far (padding removed), and
        later writes continue it."""
        data = _bytes(3 * 4096 + 123)
        for kwargs in self._modes():
            with self.subTest(**kwargs):
                with spdl.io.FileWriter(self.path, **kwargs) as w:
                    w.write(data[:5000])
                    w.flush()
                    self.assertEqual(os.path.getsize(self.path), 5000)
                    with open(self.path, "rb") as f:
                        self.assertEqual(f.read(), data[:5000])
                    w.write(data[5000:])
                with open(self.path, "rb") as f:
                    self.assertEqual(f.read(), data)

    def test_append(self) -> None:
        with spdl.io.FileWriter(self.path, direct=True) as w:
            w.write(b"abc")
        with spdl.io.FileWriter(self.path, direct=True, append=True) as w:
            w.write(b"def")
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), b"abcdef")

    def test_threads(self) -> None:
        chunk = 4096 + 7
        for kwargs in self._modes():
            with self.subTest(**kwargs):
                with spdl.io.FileWriter(self.path, **kwargs) as writer:

                    def run(i: int, writer: spdl.io.FileWriter = writer) -> None:
                        data = bytes([i]) * chunk
                        for _ in range(50):
                            writer.write(data)

                    threads = [
                        threading.Thread(target=run, args=(i,)) for i in range(8)
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                with open(self.path, "rb") as f:
                    value = f.read()
                self.assertEqual(len(value), 8 * 50 * chunk)
                for k in range(0, len(value), chunk):
                    self.assertEqual(len(set(value[k : k + chunk])), 1)

    def test_gil_released(self) -> None:
        data = np.zeros(64 << 20, dtype=np.uint8)
        for kwargs in self._modes()[1:]:
            with self.subTest(**kwargs):
                with (
                    spdl.io.FileWriter(self.path, **kwargs) as w,
                    _Counter() as counter,
                ):
                    before = counter.n
                    w.write(data)
                    w.close()
                    after = counter.n
                self.assertGreater(after, before)
                self.assertEqual(os.path.getsize(self.path), 64 << 20)
