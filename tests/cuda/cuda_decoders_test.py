# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import multiprocessing
import sys
import threading
import time
import unittest
from typing import Any, Literal

import spdl.io
import spdl.io.utils
import torch

from ..fixture import FFMPEG_CLI, get_sample, load_ref_video, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

DEFAULT_CUDA = 0

# (encoder, size, extension, bsf)
_CLIPS = [
    ("libx264", "320x240", "mp4", "h264_mp4toannexb"),
    ("libx265", "320x240", "mp4", "hevc_mp4toannexb"),
    ("libx264", "640x480", "mp4", "h264_mp4toannexb"),
    ("libvpx-vp9", "480x272", "webm", None),
    ("libx264", "240x320", "mp4", "h264_mp4toannexb"),
]


def _make_clip(encoder: str, size: str, ext: str) -> SrcInfo:
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size={size},format=yuv420p "
        f"-c:v {encoder} -t 1 sample.{ext}"
    )


def _num_frames(buffer: spdl.io.CUDABuffer) -> int:
    return buffer.__cuda_array_interface__["shape"][0]


def _cuda_config() -> spdl.io.CUDAConfig:
    return spdl.io.cuda_config(device_index=DEFAULT_CUDA)


def _torch_config() -> spdl.io.CUDAConfig:
    """Outputs allocated by PyTorch, whose deleter takes the GIL."""
    return spdl.io.cuda_config(
        device_index=DEFAULT_CUDA,
        allocator=(
            torch.cuda.caching_allocator_alloc,
            torch.cuda.caching_allocator_delete,
        ),
    )


# Decoders the child process keeps alive until modules are cleared at exit.
_KEPT: list[spdl.io.CudaDecoders] = []


def _exit_with_clips_in_flight(path: str, shutdown: bool) -> None:
    decoders = spdl.io.cuda_decoders(_torch_config(), num_lanes=2)
    packets = [spdl.io.demux_video(path, bsf="h264_mp4toannexb") for _ in range(16)]
    for p in packets:
        decoders.decode_future(p)
    if shutdown:
        decoders.shutdown(wait=False)
    else:
        _KEPT.append(decoders)


def _exit_code(path: str, shutdown: bool) -> int | None:
    """The exit code of a process running `_exit_with_clips_in_flight`, or
    `None` if it does not exit within two minutes."""
    proc = multiprocessing.get_context("spawn").Process(
        target=_exit_with_clips_in_flight, args=(path, shutdown)
    )
    proc.start()
    proc.join(timeout=120)
    if proc.is_alive():
        proc.kill()
        return None
    return proc.exitcode


def _reference_nv12(packets: spdl.io.VideoPackets) -> torch.Tensor:
    """NV12 frames decoded by a fresh `NvDecDecoder`."""
    assert packets.codec is not None
    decoder = spdl.io.nvdec_decoder(_cuda_config(), packets.codec, use_cache=False)
    return spdl.io.to_torch(decoder.decode_packets(packets)).cpu()


async def submit_one(
    decoders: spdl.io.CudaDecoders, packets: spdl.io.VideoPackets
) -> None:
    await decoders.decode_async(packets)


class _LoopWithoutAddReader(asyncio.SelectorEventLoop):
    """Like the proactor loop of Windows, which has no add_reader."""

    def add_reader(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError


class TestCudaDecoders(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.srcs = [_make_clip(enc, size, ext) for enc, size, ext, _ in _CLIPS]

    def _demux(self, i: int) -> spdl.io.VideoPackets:
        return spdl.io.demux_video(self.srcs[i].path, bsf=_CLIPS[i][3])

    def test_nv12_matches_nvdec_decoder(self) -> None:
        """Mixed codecs and sizes, on shared decoders, match fresh decoders bit for bit."""
        order = [0, 1, 2, 3, 4, 0, 2, 1, 3, 4]
        refs = [_reference_nv12(self._demux(i)) for i in order]

        with spdl.io.cuda_decoders(_cuda_config(), num_lanes=2) as decoders:
            futures = [decoders.decode_future(self._demux(i)) for i in order]
            hyps = [spdl.io.to_torch(f.result()).cpu() for f in futures]
            stats = decoders.stats()

        for hyp, ref in zip(hyps, refs, strict=True):
            torch.testing.assert_close(hyp, ref, rtol=0, atol=0)
        self.assertEqual(stats.clips, len(order))
        self.assertEqual(stats.failed, 0)
        # Each lane creates at most one decoder per codec.
        self.assertLessEqual(stats.misses, 2 * 3)
        self.assertGreater(stats.hits, 0)

    def test_rgb_matches_decode_packets_nvdec(self) -> None:
        """RGB and BGR are chosen per clip and match `decode_packets_nvdec`."""
        cfg = _cuda_config()
        with spdl.io.cuda_decoders(cfg) as decoders:
            pix_fmts: list[Literal["nv12", "rgb", "bgr"]] = [
                "rgb",
                "bgr",
                "nv12",
                "rgb",
            ]
            for pix_fmt in pix_fmts:
                for i in range(len(_CLIPS)):
                    hyp = spdl.io.to_torch(
                        decoders.decode_future(self._demux(i), pix_fmt=pix_fmt).result()
                    ).cpu()
                    if pix_fmt == "nv12":
                        ref = _reference_nv12(self._demux(i))
                    else:
                        ref = spdl.io.to_torch(
                            spdl.io.decode_packets_nvdec(
                                spdl.io.demux_video(self.srcs[i].path),
                                device_config=cfg,
                                pix_fmt=pix_fmt,
                            )
                        ).cpu()
                    torch.testing.assert_close(hyp, ref, rtol=0, atol=0)

    def test_matches_software_decode(self) -> None:
        """NV12 output matches FFmpeg's software decoder."""
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            hyp = spdl.io.to_torch(
                decoders.decode_future(self._demux(0)).result()
            ).cpu()
        ref = load_ref_video(
            self.srcs[0].path, (-1, 360, 320), filter_desc="format=pix_fmts=nv12"
        )
        torch.testing.assert_close(hyp, torch.from_numpy(ref), rtol=0, atol=0)

    def test_time_window(self) -> None:
        """Only the frames in the time window are returned."""
        packets = spdl.io.demux_video(
            self.srcs[0].path, timestamp=(0.4, 0.8), bsf="h264_mp4toannexb"
        )
        ref = _reference_nv12(packets.clone())
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            hyp = spdl.io.to_torch(decoders.decode_future(packets).result()).cpu()
        torch.testing.assert_close(hyp, ref, rtol=0, atol=0)

    def test_frame_indices(self) -> None:
        """Only the selected frames of the time window are output, in any format,
        through each decoding method."""
        packets = spdl.io.demux_video(
            self.srcs[0].path, timestamp=(0.4, 1.2), bsf="h264_mp4toannexb"
        )
        ref_nv12 = _reference_nv12(packets.clone())
        ref_rgb = spdl.io.to_torch(
            spdl.io.decode_packets_nvdec(
                packets.clone(), device_config=_cuda_config(), pix_fmt="rgb"
            )
        ).cpu()
        indices = [0, 3, 4, ref_nv12.shape[0] - 1]

        async def decode_async(
            decoders: spdl.io.CudaDecoders,
        ) -> spdl.io.CUDABuffer:
            return await decoders.decode_async(packets.clone(), frame_indices=indices)

        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            nv12 = decoders.decode(packets.clone(), frame_indices=indices)
            rgb = decoders.decode_future(
                packets.clone(), pix_fmt="rgb", frame_indices=indices
            ).result()
            nv12_async = asyncio.run(decode_async(decoders))
            stats = decoders.stats()

        torch.testing.assert_close(
            spdl.io.to_torch(nv12).cpu(), ref_nv12[indices], rtol=0, atol=0
        )
        torch.testing.assert_close(
            spdl.io.to_torch(nv12_async).cpu(), ref_nv12[indices], rtol=0, atol=0
        )
        torch.testing.assert_close(
            spdl.io.to_torch(rgb).cpu(), ref_rgb[indices], rtol=0, atol=0
        )
        self.assertEqual(stats.frames, 3 * len(indices))

    def test_frame_indices_errors(self) -> None:
        """Invalid frame indices fail the clip, and only that clip."""
        packets = spdl.io.demux_video(
            self.srcs[0].path, timestamp=(0.4, 1.2), bsf="h264_mp4toannexb"
        )
        num_frames = _reference_nv12(packets.clone()).shape[0]
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            for indices in ([], [2, 1], [1, 1], [-1, 2]):
                with self.subTest(indices=indices), self.assertRaises(ValueError):
                    decoders.decode(packets.clone(), frame_indices=indices)
            with self.assertRaisesRegex(RuntimeError, "out of range"):
                decoders.decode(packets.clone(), frame_indices=[0, num_frames])
            buffer = decoders.decode(packets.clone(), frame_indices=[num_frames - 1])
        self.assertEqual(_num_frames(buffer), 1)

    def test_crop_and_scale(self) -> None:
        """Crop and scale, chosen per clip, match `NvDecDecoder`."""
        cfg = _cuda_config()
        # (pix_fmt, (left, top, right, bottom), (width, height))
        cases: list[
            tuple[
                Literal["nv12", "rgb", "bgr"],
                tuple[int, int, int, int],
                tuple[int, int],
            ]
        ] = [
            ("nv12", (16, 8, 32, 24), (-1, -1)),
            ("rgb", (0, 0, 0, 0), (320, 240)),
            ("rgb", (64, 0, 64, 0), (224, 224)),
            ("nv12", (0, 0, 0, 0), (1280, 720)),
            ("bgr", (0, 0, 0, 0), (-1, -1)),
        ]
        with spdl.io.cuda_decoders(cfg, num_lanes=1) as decoders:
            for pix_fmt, (left, top, right, bottom), (width, height) in cases:
                kwargs = {
                    "crop_left": left,
                    "crop_top": top,
                    "crop_right": right,
                    "crop_bottom": bottom,
                    "scale_width": width,
                    "scale_height": height,
                }
                with self.subTest(pix_fmt=pix_fmt, **kwargs):
                    hyp = spdl.io.to_torch(
                        decoders.decode(
                            self._demux(2),
                            pix_fmt=pix_fmt,
                            crop_left=left,
                            crop_top=top,
                            crop_right=right,
                            crop_bottom=bottom,
                            scale_width=width,
                            scale_height=height,
                        )
                    ).cpu()
                    packets = self._demux(2)
                    if pix_fmt == "nv12":
                        assert packets.codec is not None
                        ref_buffer = spdl.io.nvdec_decoder(
                            cfg,
                            packets.codec,
                            use_cache=False,
                            crop_left=left,
                            crop_top=top,
                            crop_right=right,
                            crop_bottom=bottom,
                            scale_width=width,
                            scale_height=height,
                        ).decode_packets(packets)
                    else:
                        ref_buffer = spdl.io.decode_packets_nvdec(
                            packets,
                            device_config=cfg,
                            pix_fmt=pix_fmt,
                            crop_left=left,
                            crop_top=top,
                            crop_right=right,
                            crop_bottom=bottom,
                            scale_width=width,
                            scale_height=height,
                        )
                    ref = spdl.io.to_torch(ref_buffer).cpu()
                    torch.testing.assert_close(hyp, ref, rtol=0, atol=0)

    def test_crop_and_scale_errors(self) -> None:
        """Invalid crop or scale fails the clip with ValueError, and only that clip."""
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            with self.assertRaises(ValueError):
                decoders.decode(self._demux(2), crop_left=-1)
            with self.assertRaises(ValueError):
                decoders.decode(self._demux(2), crop_left=320, crop_right=320)
            with self.assertRaises(ValueError):
                decoders.decode(self._demux(2), scale_width=321)
            with self.assertRaises(ValueError):
                decoders.decode(self._demux(2), scale_height=0)
            buffer = decoders.decode(self._demux(2), scale_width=320, scale_height=240)
        self.assertEqual(buffer.__cuda_array_interface__["shape"], (25, 360, 320))

    def test_dlpack(self) -> None:
        """The result is exported through DLPack, ordered by its ready event."""
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            buffer = decoders.decode_future(self._demux(2), pix_fmt="rgb").result()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                tensor = torch.from_dlpack(buffer)
                total = tensor.sum(dtype=torch.int64)
            ref = spdl.io.to_torch(buffer)
            torch.cuda.synchronize()
        self.assertEqual(tensor.shape, (25, 3, 480, 640))
        self.assertEqual(tensor.device, torch.device(f"cuda:{DEFAULT_CUDA}"))
        self.assertEqual(total.item(), ref.sum(dtype=torch.int64).item())

    def test_failure_fails_only_its_future(self) -> None:
        """A clip that cannot be decoded fails its own future; the others decode."""
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            good1 = decoders.decode_future(self._demux(0))
            # H.264 packets without Annex B conversion.
            bad = decoders.decode_future(spdl.io.demux_video(self.srcs[0].path))
            good2 = decoders.decode_future(self._demux(1))

            self.assertEqual(_num_frames(good1.result()), 25)
            with self.assertRaisesRegex(ValueError, "h264_mp4toannexb"):
                bad.result()
            self.assertIsInstance(bad.exception(), ValueError)
            self.assertEqual(_num_frames(good2.result()), 25)

    def test_unsupported_codec(self) -> None:
        """Codecs NVDEC cannot decode raise NvDecUnsupportedStreamError."""
        src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -c:v mpeg4 -t 1 sample.mp4"
        )
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            packets = spdl.io.demux_video(src.path)
            assert packets.codec is not None
            self.assertFalse(decoders.supports(packets.codec))
            future = decoders.decode_future(packets)
            with self.assertRaises(spdl.io.NvDecUnsupportedStreamError):
                future.result()
            stats = decoders.stats()
        self.assertEqual((stats.failed, stats.unsupported), (1, 1))

    def test_stats(self) -> None:
        """stats() reports the counters used for performance analysis."""
        with spdl.io.cuda_decoders(_cuda_config(), num_lanes=2) as decoders:
            for i in range(len(_CLIPS)):
                decoders.decode(self._demux(i))
            # H.264 packets without Annex B conversion.
            bad = decoders.decode_future(spdl.io.demux_video(self.srcs[0].path))
            self.assertIsNotNone(bad.exception())
            time.sleep(0.05)
            stats = decoders.stats()

        expected_keys = {
            *("num_lanes", "engines", "queued", "running"),
            *("clips", "frames", "failed", "unsupported", "skipped_pictures"),
            *("idle_ns", "queue_wait_ns", "busy_ns", "sync_ns", "copy_wait_ns"),
            *("setup_ns", "alloc_ns", "hits", "misses", "evictions"),
            *("decoders", "idle_decoders", "memory_bytes"),
            *("pending_destroys", "destroy_ns"),
        }
        fields = {k for k in dir(stats) if not k.startswith("_")}
        self.assertEqual(fields, expected_keys)
        self.assertEqual(stats.num_lanes, 2)
        self.assertEqual((stats.queued, stats.running), (0, 0))
        self.assertEqual(stats.clips, len(_CLIPS))
        self.assertEqual(stats.frames, 25 * len(_CLIPS))
        self.assertEqual((stats.failed, stats.unsupported), (1, 0))
        self.assertEqual(stats.hits + stats.misses, len(_CLIPS))
        # The parts of the lanes' time are bounded by it.
        self.assertGreater(stats.busy_ns, 0)
        self.assertGreater(stats.sync_ns, 0)
        self.assertLessEqual(
            stats.sync_ns + stats.setup_ns + stats.copy_wait_ns,
            stats.busy_ns,
        )
        self.assertLessEqual(stats.alloc_ns, stats.setup_ns)
        # Two lanes, one clip at a time: one lane waits while the other works.
        self.assertGreater(stats.idle_ns, 0)

    def test_supports(self) -> None:
        """H.264 4:2:0 is supported."""
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            packets = self._demux(0)
            assert packets.codec is not None
            self.assertTrue(decoders.supports(packets.codec))

    def test_decode_waits_with_gil_released(self) -> None:
        """decode() returns the frames (or raises the clip's error) and lets other
        Python threads run while it waits."""
        ref = _reference_nv12(self._demux(2))
        progress = 0
        stop = threading.Event()

        def spin() -> None:
            nonlocal progress
            while not stop.is_set():
                progress += 1

        with spdl.io.cuda_decoders(_cuda_config(), num_lanes=1) as decoders:
            packets = self._demux(2)
            # With a long switch interval, the spinner can run only while this
            # thread releases the GIL.
            interval = sys.getswitchinterval()
            sys.setswitchinterval(0.1)
            spinner = threading.Thread(target=spin)
            try:
                spinner.start()
                before = progress
                buffer = decoders.decode(packets)
                during = progress - before
            finally:
                stop.set()
                spinner.join()
                sys.setswitchinterval(interval)
            hyp = spdl.io.to_torch(buffer).cpu()
            with self.assertRaisesRegex(ValueError, "h264_mp4toannexb"):
                # H.264 packets without Annex B conversion.
                decoders.decode(spdl.io.demux_video(self.srcs[0].path))

        torch.testing.assert_close(hyp, ref, rtol=0, atol=0)
        self.assertGreater(during, 0)

    def test_decode_async(self) -> None:
        """Async futures are completed on the event loop, with each transport.

        "fd" is the default on Linux. "socket" (the default on Windows) is read
        with add_reader, or with a reader task on loops without add_reader,
        like the proactor loop of Windows.
        """
        refs = [_reference_nv12(self._demux(i)) for i in range(len(_CLIPS))]
        for transport, loop_cls in [
            ("fd", asyncio.SelectorEventLoop),
            ("socket", asyncio.SelectorEventLoop),
            ("socket", _LoopWithoutAddReader),
        ]:
            with self.subTest(transport=transport, loop=loop_cls.__name__):
                decoders = spdl.io.cuda_decoders(_cuda_config())
                decoders._loops.transport = transport

                async def run(
                    decoders: spdl.io.CudaDecoders,
                ) -> list[torch.Tensor | BaseException]:
                    futures = [
                        decoders.decode_async(self._demux(i))
                        for i in range(len(_CLIPS))
                    ]
                    # H.264 packets without Annex B conversion.
                    futures.append(
                        decoders.decode_async(spdl.io.demux_video(self.srcs[0].path))
                    )
                    results = await asyncio.gather(*futures, return_exceptions=True)
                    return [
                        r if isinstance(r, BaseException) else spdl.io.to_torch(r).cpu()
                        for r in results
                    ]

                loop = loop_cls()
                try:
                    *hyps, bad = loop.run_until_complete(run(decoders))
                finally:
                    loop.close()
                decoders.shutdown()
                self.assertIsInstance(bad, ValueError)
                for hyp, ref in zip(hyps, refs, strict=True):
                    assert isinstance(hyp, torch.Tensor)
                    torch.testing.assert_close(hyp, ref, rtol=0, atol=0)

    def test_decode_async_on_many_loops(self) -> None:
        """Closed event loops (and their sockets) do not accumulate."""
        for transport in ("fd", "socket"):
            with self.subTest(transport=transport):
                decoders = spdl.io.cuda_decoders(_cuda_config(), num_lanes=1)
                decoders._loops.transport = transport

                async def run(decoders: spdl.io.CudaDecoders) -> int:
                    buffer = await decoders.decode_async(self._demux(0))
                    return _num_frames(buffer)

                frames = [asyncio.run(run(decoders)) for _ in range(3)]
                num_loops = len(decoders._loops)
                decoders.shutdown()
                self.assertEqual(frames, [25, 25, 25])
                self.assertEqual(num_loops, 1)

    def test_closed_loop_releases_undrained_completions(self) -> None:
        """A loop closed with completions it never read closes its completion
        queue, and the outputs of those clips are released."""
        cfg = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA,
            allocator=(
                torch.cuda.caching_allocator_alloc,
                torch.cuda.caching_allocator_delete,
            ),
        )
        for transport in ("fd", "socket"):
            with self.subTest(transport=transport):
                decoders = spdl.io.cuda_decoders(cfg, num_lanes=1)
                decoders._loops.transport = transport
                # Measured before any clip: a finished clip's frames stay
                # with its job until a later call releases the job.
                torch.cuda.synchronize()
                mem = torch.cuda.memory_allocated(DEFAULT_CUDA)
                decoders.decode(self._demux(0))  # Start the lane.

                async def submit(decoders: spdl.io.CudaDecoders) -> None:
                    for _ in range(4):
                        decoders.decode_async(self._demux(0))

                loop = asyncio.SelectorEventLoop()
                loop.run_until_complete(submit(decoders))
                state = decoders._loops.get(loop)
                # One lane decodes in order, so the async clips are done
                # (and their completions queued, unread) after this one.
                decoders.decode(self._demux(0))
                mem_held = torch.cuda.memory_allocated(DEFAULT_CUDA)
                loop.close()
                # The next decode_async forgets the closed loop.
                asyncio.run(submit_one(decoders, self._demux(0)))
                forgotten = loop not in decoders._loops
                decoders.shutdown()
                torch.cuda.synchronize()

                self.assertGreater(mem_held, mem)
                self.assertTrue(forgotten)
                # The native queue closed its descriptor (or its socket end).
                self.assertEqual(state.queue.fileno(), -1)
                if state._sock is not None:
                    self.assertEqual(state._sock.fileno(), -1)
                self.assertEqual(state.queue.drain(), [])
                self.assertEqual(torch.cuda.memory_allocated(DEFAULT_CUDA), mem)

    def test_background_shutdown_releases_loop_queues(self) -> None:
        """After shutdown(wait=False), a running loop's clips still complete, then
        its completion queue is released."""
        decoders = spdl.io.cuda_decoders(_cuda_config(), num_lanes=1)

        async def run() -> tuple[list[int], Any]:
            futures = [decoders.decode_async(self._demux(0)) for _ in range(3)]
            state = decoders._loops.get(asyncio.get_running_loop())
            decoders.shutdown(wait=False)
            buffers = await asyncio.gather(*futures)
            # Let the loop run the detach scheduled by the last completion.
            await asyncio.sleep(0)
            return [_num_frames(b) for b in buffers], state

        num_frames, state = asyncio.run(run())

        self.assertEqual(num_frames, [25, 25, 25])
        self.assertEqual(state.queue.fileno(), -1)

    def test_decode_async_after_shutdown(self) -> None:
        """decode_async after shutdown raises, without creating a loop state."""
        decoders = spdl.io.cuda_decoders(_cuda_config(), num_lanes=1)
        decoders.shutdown()

        async def run() -> None:
            decoders.decode_async(self._demux(0))

        with self.assertRaises(RuntimeError):
            asyncio.run(run())
        self.assertEqual(len(decoders._loops), 0)

    def test_result_timeout_while_another_thread_waits(self) -> None:
        """Each caller of result() honors its own timeout."""
        decoders = spdl.io.cuda_decoders(_cuda_config(), num_lanes=1)
        # Occupy the only lane, so that the last clip stays queued.
        blockers = [decoders.decode_future(self._demux(2)) for _ in range(8)]
        future = decoders.decode_future(self._demux(0))
        waiter = threading.Thread(target=future.result)
        waiter.start()
        t0 = time.monotonic()
        with self.assertRaises(TimeoutError):
            future.result(timeout=0.001)
        elapsed = time.monotonic() - t0
        waiter.join()
        for f in blockers:
            f.result()
        decoders.shutdown()
        self.assertLess(elapsed, 0.5)

    def test_lazy_start_and_shutdown(self) -> None:
        """Without a context manager, the first decoding call starts it; shutdown stops it."""
        decoders = spdl.io.cuda_decoders(_cuda_config(), num_lanes=1)
        future = decoders.decode_future(self._demux(0))
        self.assertEqual(_num_frames(future.result(timeout=60)), 25)
        self.assertTrue(future.done())
        # Like `concurrent.futures.Future`, the result can be read again.
        self.assertEqual(_num_frames(future.result()), 25)
        self.assertIsNone(future.exception())
        self.assertEqual(decoders.stats().num_lanes, 1)
        decoders.shutdown()
        with self.assertRaises(RuntimeError):
            decoders.decode_future(self._demux(0))

    def test_completion_queue_reports_the_clip_id(self) -> None:
        """A completed clip reports its ID to the completion queue, and its
        result can be read any number of times."""
        loop = asyncio.new_event_loop()
        with spdl.io.cuda_decoders(_cuda_config(), num_lanes=1) as decoders:
            # The completion queue of an event loop that does not run, so that
            # the test drains it.
            queue = decoders._loops.get(loop).queue
            options = spdl.io._cuda_decoders._options(
                "nv12", None, (0, 0, 0, 0), -1, -1
            )
            future = decoders._native.decode_future(self._demux(0), options, queue)
            first = future.result()
            drained = []
            deadline = time.monotonic() + 60
            while not drained and time.monotonic() < deadline:
                drained = queue.drain()
                time.sleep(0.01)
            second = future.result()
        loop.close()
        self.assertEqual(drained, [future.id])
        self.assertEqual([_num_frames(first), _num_frames(second)], [25, 25])

    def test_waiting_shutdown_after_background_shutdown(self) -> None:
        """shutdown(wait=True) after shutdown(wait=False) waits for the teardown."""
        decoders = spdl.io.cuda_decoders(_cuda_config(), num_lanes=1)
        futures = [decoders.decode_future(self._demux(2)) for _ in range(4)]
        decoders.shutdown(wait=False)
        decoders.shutdown(wait=True)
        stats = decoders.stats()

        self.assertTrue(all(f.done() for f in futures))
        self.assertEqual(stats.num_lanes, 0)
        self.assertEqual(stats.decoders, 0)

    def test_wait_background_shutdowns(self) -> None:
        """The exit hook waits for the teardown of shutdown(wait=False)."""
        decoders = spdl.io.cuda_decoders(_torch_config(), num_lanes=1)
        futures = [decoders.decode_future(self._demux(2)) for _ in range(4)]
        decoders.shutdown(wait=False)
        spdl.io._cuda_decoders._wait_background_shutdowns()
        stats = decoders.stats()

        self.assertTrue(all(f.done() for f in futures))
        self.assertEqual(stats.num_lanes, 0)
        self.assertEqual(stats.decoders, 0)

    def test_process_exits_after_background_shutdown(self) -> None:
        """A process that exits right after shutdown(wait=False), with clips in
        flight and outputs from a Python allocator, exits promptly."""
        self.assertEqual(_exit_code(self.srcs[2].path, shutdown=True), 0)

    def test_process_exits_with_live_decoders(self) -> None:
        """A process that exits with decoders still alive (never shut down,
        destroyed only when modules are cleared), clips in flight and outputs
        from a Python allocator, exits promptly."""
        self.assertEqual(_exit_code(self.srcs[2].path, shutdown=False), 0)

    def test_one_frame_after_a_size_change(self) -> None:
        """A clip that outputs one frame after a size change does not break the next.

        After a reconfiguration, the driver resizes an output surface only
        when a frame is mapped into it, so a clip that maps a single frame
        leaves the other output surface at the old size.
        """
        refs = {i: _reference_nv12(self._demux(i)) for i in (2, 4)}
        with spdl.io.cuda_decoders(_cuda_config(), num_lanes=1) as decoders:
            for i in (4, 2):
                decoders.decode(self._demux(0))
                one = decoders.decode(self._demux(i), frame_indices=[3])
                hyp = decoders.decode(self._demux(i))
                torch.testing.assert_close(
                    spdl.io.to_torch(one).cpu(), refs[i][3:4], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    spdl.io.to_torch(hyp).cpu(), refs[i], rtol=0, atol=0
                )

    def test_eviction(self) -> None:
        """With no memory budget for idle decoders, they are evicted but one stays."""
        with spdl.io.cuda_decoders(
            _cuda_config(), num_lanes=1, max_memory_bytes=0
        ) as decoders:
            for i in [0, 1, 3, 0]:
                decoders.decode_future(self._demux(i)).result()
            stats = decoders.stats()
        self.assertGreater(stats.evictions, 0)
        self.assertEqual(stats.decoders, 1)


class TestCudaDecodersSkip(unittest.TestCase):
    """Pictures that no output frame needs are not decoded."""

    def _decode(
        self,
        decoders: spdl.io.CudaDecoders,
        src: str,
        timestamp: tuple[float, float] | None = None,
        frame_indices: list[int] | None = None,
    ) -> tuple[torch.Tensor, list[float]]:
        """The frames and their timestamps."""
        packets = spdl.io.demux_video(src, timestamp=timestamp)
        if packets.codec is not None and packets.codec.name in ("h264", "hevc"):
            filtered = spdl.io.apply_bsf(packets, f"{packets.codec.name}_mp4toannexb")
            assert filtered is not None
            packets = filtered
        seconds = packets.get_timestamps()
        if frame_indices is not None:
            seconds = [seconds[i] for i in frame_indices]
        buffer = decoders.decode(packets, frame_indices=frame_indices)
        return spdl.io.to_torch(buffer).cpu(), seconds

    def test_skip_non_reference(self) -> None:
        """Windows and selected frames late in a GOP match the whole clip."""
        # 4 s at 30 fps, one key frame (120-frame GOP), with B-frames.
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i "
            "testsrc=size=320x240:rate=30,format=yuv420p -t 4 "
            "-c:v libx264 -g 120 -bf 3 sample.mp4"
        )
        src = sample.path
        with spdl.io.cuda_decoders(_cuda_config(), num_lanes=1) as decoders:
            full, full_ts = self._decode(decoders, src)
            index = {round(t, 6): i for i, t in enumerate(full_ts)}
            self.assertEqual(decoders.stats().skipped_pictures, 0)

            def check(frames: torch.Tensor, seconds: list[float]) -> None:
                expected = full[[index[round(t, 6)] for t in seconds]]
                torch.testing.assert_close(frames, expected, rtol=0, atol=0)

            window = (2.5, 3.5)
            frames, seconds = self._decode(decoders, src, window)
            self.assertEqual(len(seconds), 30)
            check(frames, seconds)
            after_window = decoders.stats().skipped_pictures
            self.assertGreater(after_window, 0)

            check(*self._decode(decoders, src, window, frame_indices=[0, 7, 29]))
            check(*self._decode(decoders, src, frame_indices=[100, 110]))
            self.assertGreater(decoders.stats().skipped_pictures, after_window)

    def test_other_codecs_decode_every_picture(self) -> None:
        for codec, args in (
            ("hevc", "-c:v libx265 -x265-params bframes=4 sample.mp4"),
            ("vp9", "-c:v libvpx-vp9 sample.webm"),
        ):
            sample = get_sample(
                f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i "
                f"testsrc=size=320x240:rate=30,format=yuv420p -t 2 {args}"
            )
            with (
                self.subTest(codec=codec),
                spdl.io.cuda_decoders(_cuda_config()) as decoders,
            ):
                self._decode(decoders, sample.path, (1.0, 1.5), frame_indices=[0])
                self.assertEqual(decoders.stats().skipped_pictures, 0)


class TestCudaDecodersMetadata(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 3 s with B-frames, so decoding and presentation orders differ.
        cls.src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i "
            "testsrc=size=320x240,format=yuv420p -c:v libx264 -t 3 sample.mp4"
        )

    def _packets(self) -> spdl.io.VideoPackets:
        return spdl.io.demux_video(self.src.path, bsf="h264_mp4toannexb")

    def test_clip_timestamps(self) -> None:
        """A clip carries the presentation timestamp of each frame."""
        packets = self._packets()
        seconds = packets.get_timestamps()
        with spdl.io.cuda_decoders(_cuda_config()) as decoders:
            buffer = decoders.decode(packets)
            selected = decoders.decode(self._packets(), frame_indices=[0, 5, 40])
        meta = buffer.metadata
        assert meta is not None
        self.assertEqual(len(meta.pts), _num_frames(buffer))
        self.assertEqual(meta.pts, sorted(meta.pts))
        torch.testing.assert_close(meta.timestamps, seconds)
        num, den = meta.time_base
        torch.testing.assert_close([p * num / den for p in meta.pts], seconds)
        sel = selected.metadata
        assert sel is not None
        self.assertEqual(sel.pts, [meta.pts[i] for i in (0, 5, 40)])
        self.assertEqual(sel.time_base, meta.time_base)

    def test_nvdec_decoder_timestamps(self) -> None:
        """`NvDecDecoder` and `decode_packets_nvdec` buffers carry the same timestamps."""
        packets = self._packets()
        seconds = packets.get_timestamps()
        assert packets.codec is not None
        decoder = spdl.io.nvdec_decoder(_cuda_config(), packets.codec)
        for buffer in (
            decoder.decode_packets(packets),
            spdl.io.decode_packets_nvdec(self._packets(), device_config=_cuda_config()),
        ):
            meta = buffer.metadata
            assert meta is not None
            self.assertEqual(len(meta.pts), _num_frames(buffer))
            torch.testing.assert_close(meta.timestamps, seconds)
            self.assertEqual(meta.tags, {})
