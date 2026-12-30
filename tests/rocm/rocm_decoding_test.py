# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the AMD GPU video decoder (:py:func:`spdl.io.rocm_video_decoders`).

The decoding tests need an AMD GPU with libva and Mesa's VA-API driver, and a
ROCm build of PyTorch; they are skipped elsewhere.
"""

import asyncio
import os
import subprocess
import threading
import time
import unittest
from typing import Any, Literal

import numpy as np
import spdl.io
import spdl.io._sampling
import spdl.io.utils
import torch
from numpy.typing import NDArray
from parameterized import parameterized

from ..fixture import bilinear_rgb, FFMPEG_CLI, get_sample

# Inherited by the subclasses.
_requires_rocm = unittest.skipUnless(
    spdl.io.utils.built_with_rocm(), "SPDL is not compiled with ROCm support"
)

_ENCODERS = {
    "h264": "-c:v libx264 -bf 3 -g {gop}",
    "hevc": "-c:v libx265 -x265-params log-level=error:keyint={gop}{x265}",
    "av1": "-c:v libsvtav1 -g {gop}",
    "vp9": "-c:v libvpx-vp9 -deadline realtime -cpu-used 8 -g {gop}",
}

_EXT = {"h264": "mp4", "hevc": "mp4", "av1": "ivf", "vp9": "webm"}


def _encode(
    codec: str,
    width: int,
    height: int,
    pix_fmt: str = "yuv420p",
    seconds: float = 1,
    gop: int = 15,
    x265_params: str = "",
    tags: str = "",
) -> str:
    # testsrc2 rounds odd sizes down; odd sizes are scaled from the next even
    # size.
    cmd = (
        f"{FFMPEG_CLI} -hide_banner -loglevel error -y -f lavfi "
        f"-i testsrc2=size={width + width % 2}x{height + height % 2}:rate=30:"
        f"duration={seconds},noise=alls=12:allf=t,scale={width}:{height},"
        f"format={pix_fmt} "
        f"{_ENCODERS[codec].format(gop=gop, x265=x265_params and ':' + x265_params)} "
        f"{tags} sample.{_EXT[codec]}"
    )
    try:
        sample = get_sample(cmd)
    except subprocess.CalledProcessError as e:
        raise unittest.SkipTest(f"FFmpeg cannot encode {codec}: {e}") from e
    # Keep the temporary directory alive with the path.
    _SAMPLES.append(sample)
    return sample.path


_SAMPLES: list[object] = []


def _reference(path: str, pix_fmt: str) -> bytes:
    # fmt: off
    cmd = [
        FFMPEG_CLI, "-hide_banner", "-loglevel", "error",
        "-i", path, "-pix_fmt", pix_fmt, "-f", "rawvideo", "pipe:",
    ]
    # fmt: on
    return subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout


def _demux(
    path: str, codec: str, timestamp: tuple[float, float] | None = None
) -> "spdl.io.VideoPackets":
    bsf = {"h264": "h264_mp4toannexb", "hevc": "hevc_mp4toannexb"}.get(codec)
    return spdl.io.demux_video(path, bsf=bsf, timestamp=timestamp)


def _to_planes(
    frames: NDArray[np.integer], width: int, height: int, high_bit_depth: bool
) -> NDArray[np.integer]:
    """NV12/P016 frames ``[T, H*3/2, W]`` to planar 4:2:0 ``[T, W*H*3/2]``,
    10-bit samples in the low bits (FFmpeg's yuv420p / yuv420p10le)."""
    if high_bit_depth:
        frames = frames >> 6
    y = frames[:, :height, :width]
    uv = frames[:, height : height * 3 // 2, : width // 2 * 2]
    u, v = uv[:, :, 0::2], uv[:, :, 1::2]
    t = frames.shape[0]
    return np.concatenate(
        [y.reshape(t, -1), u.reshape(t, -1), v.reshape(t, -1)], axis=1
    )


# libspdl_cuda's NV12 -> RGB matrix (BT.709, limited range).
# The luma weights of red and blue.
_LUMA_WEIGHTS = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722)}


def _bilinear_reference(
    frames: NDArray[np.integer], high_bit_depth: bool, matrix: str
) -> NDArray[np.uint8]:
    """The NV12 (P016) frames converted to limited-range planar RGB with
    bilinear chroma at the chroma location of H.264 and HEVC streams without
    one (the columns cosited, the rows centered), in floating point. The
    decoders are within 1 of it."""
    if high_bit_depth:
        frames = frames >> 6
    t, rows, w = frames.shape
    h = rows * 2 // 3
    kr, kb = _LUMA_WEIGHTS[matrix]
    out = []
    for f in frames:
        uv = f[h:].reshape(h // 2, w // 2, 2)
        planes = [f[:h], uv[..., 0], uv[..., 1]]
        rgb = bilinear_rgb(
            planes, 1, True, False, kr, kb, False, 10 if high_bit_depth else 8
        )
        out.append(rgb.transpose(2, 0, 1))
    return np.stack(out)


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@_requires_rocm
class RocmConfigTest(unittest.TestCase):
    def test_construction_is_cheap(self) -> None:
        """Creating the object initializes no device, so it works without one."""
        cfg = spdl.io.rocm_config(device_index=0)
        self.assertEqual(cfg.device_index, 0)
        self.assertEqual(cfg.stream, 0x2)
        decoders = spdl.io.rocm_video_decoders(
            cfg, num_lanes=2, max_memory_bytes=1 << 30
        )
        decoders.shutdown()

    def test_shutdown_before_start(self) -> None:
        """An object shut down before its first use cannot be started later."""
        decoders = spdl.io.rocm_video_decoders(spdl.io.rocm_config(device_index=0))
        decoders.shutdown()
        with self.assertRaisesRegex(RuntimeError, "shut down"):
            decoders.__enter__()
        decoders.shutdown()

    def test_invalid_options(self) -> None:
        """Invalid options are rejected when the object is created."""
        cfg = spdl.io.rocm_config(device_index=0)
        with self.assertRaises(ValueError):
            spdl.io.rocm_video_decoders(cfg, frames_in_flight=0)
        with self.assertRaises(ValueError):
            spdl.io.rocm_video_decoders(cfg, num_lanes=0)
        with self.assertRaises(ValueError):
            spdl.io.rocm_video_decoders(cfg, size_buckets=[(0, 720)])


@_requires_rocm
class _GpuTestCase(unittest.TestCase):
    decoders: "spdl.io.RocmVideoDecoders"

    @classmethod
    def setUpClass(cls) -> None:
        if getattr(torch.version, "hip", None) is None:
            raise unittest.SkipTest("Requires a ROCm build of PyTorch.")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("Requires an AMD GPU.")
        cls.decoders = spdl.io.rocm_video_decoders(spdl.io.rocm_config(device_index=0))
        try:
            cls.decoders.__enter__()
        except RuntimeError as e:
            if os.environ.get("SPDL_TEST_REQUIRE_ROCM"):
                raise
            raise unittest.SkipTest(f"The AMD GPU video decoder is unavailable: {e}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.decoders.shutdown()

    def assert_bit_exact(
        self, path: str, codec: str, width: int, height: int, ten_bit: bool
    ) -> None:
        buffer = self.decoders.decode(_demux(path, codec))
        frames = torch.from_dlpack(buffer).cpu().numpy()
        self.assertEqual(frames.dtype, np.uint16 if ten_bit else np.uint8)
        self.assertEqual(frames.shape[1:], (height * 3 // 2, width))
        ref = np.frombuffer(
            _reference(path, "yuv420p10le" if ten_bit else "yuv420p"),
            np.uint16 if ten_bit else np.uint8,
        ).reshape(-1, width * height * 3 // 2)
        self.assertEqual(frames.shape[0], ref.shape[0], "number of frames")
        np.testing.assert_array_equal(_to_planes(frames, width, height, ten_bit), ref)


class RocmRgbTest(_GpuTestCase):
    @parameterized.expand(
        [
            ("h264", 320, 240, False),
            ("h264", 1280, 720, False),
            ("hevc", 642, 362, False),
            ("hevc", 320, 240, True),
            ("vp9", 854, 480, False),
            ("av1", 320, 240, True),
        ]
    )
    def test_rgb(self, codec: str, width: int, height: int, ten_bit: bool) -> None:
        """RGB and BGR frames are the NV12 frames converted with the given
        matrix, and with BT.601 limited range for these untagged streams by
        default."""
        path = _encode(codec, width, height, "yuv420p10le" if ten_bit else "yuv420p")

        def decode(
            pix_fmt: Literal["nv12", "rgb", "bgr"], **kwargs: Any
        ) -> NDArray[np.integer]:
            buffer = self.decoders.decode(
                _demux(path, codec), pix_fmt=pix_fmt, **kwargs
            )
            return torch.from_dlpack(buffer).cpu().numpy()

        nv12 = decode("nv12")
        bt709 = {"color_matrix": "bt709", "color_range": "limited"}
        rgb, bgr = decode("rgb", **bt709), decode("bgr", **bt709)
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(rgb.shape, (nv12.shape[0], 3, height, width))
        np.testing.assert_array_equal(bgr, rgb[:, ::-1])
        # The default of these untagged streams.
        bt601 = {"color_matrix": "bt601", "color_range": "limited"}
        np.testing.assert_array_equal(decode("rgb"), decode("rgb", **bt601))
        if codec in ("h264", "hevc"):
            for matrix, hyp in (("bt709", rgb), ("bt601", decode("rgb"))):
                diff = np.abs(
                    hyp.astype(np.int16)
                    - _bilinear_reference(nv12, ten_bit, matrix).astype(np.int16)
                )
                self.assertLessEqual(int(diff.max()), 1)

    @parameterized.expand(
        [
            ("h264", "h264", 320, 240, "yuv420p", ""),
            (
                "h264_full_bt601",
                "h264",
                320,
                240,
                "yuvj420p",
                "-colorspace smpte170m -color_range pc",
            ),
            (
                "h264_center",
                "h264",
                320,
                240,
                "yuv420p",
                "-chroma_sample_location center",
            ),
            ("hevc_10bit", "hevc", 320, 240, "yuv420p10le", ""),
            ("vp9", "vp9", 854, 480, "yuv420p", ""),
            ("av1_10bit", "av1", 320, 240, "yuv420p10le", ""),
            ("av1_odd", "av1", 321, 239, "yuv420p", ""),
            ("vp9_odd", "vp9", 323, 241, "yuv420p", ""),
        ]
    )
    def test_rgb_equals_cpu_decoding(
        self, _: str, codec: str, width: int, height: int, pix_fmt: str, tags: str
    ) -> None:
        """RGB is the same as SPDL's default CPU decoding, which interpolates
        the chroma at the same chroma location with the same arithmetic (the
        reference JPEG decoder's for full-range BT.601), for 8-bit and 10-bit
        streams. With an odd size, the visible area is the same."""
        path = _encode(codec, width, height, pix_fmt, tags=tags)
        gpu = (
            torch.from_dlpack(self.decoders.decode(_demux(path, codec), pix_fmt="rgb"))
            .cpu()
            .numpy()
        )
        cpu = spdl.io.to_numpy(spdl.io.load_video(path)).transpose(0, 3, 1, 2)
        np.testing.assert_array_equal(gpu[:, :, :height, :width], cpu)

    def test_rgb_async(self) -> None:
        """The pixel format applies to clips awaited on an event loop."""
        path = _encode("h264", 320, 240)

        async def decode() -> tuple[int, ...]:
            buffer = await self.decoders.decode_async(
                _demux(path, "h264"), pix_fmt="rgb"
            )
            return tuple(buffer.shape)

        self.assertEqual(asyncio.run(decode())[1:], (3, 240, 320))


class RocmDecodingTest(_GpuTestCase):
    @parameterized.expand(
        [
            ("h264", 320, 240, False),
            # Same width or same height as the 1280x720 surfaces.
            ("h264", 1264, 720, False),
            ("h264", 1280, 704, False),
            ("h264", 720, 1280, False),
            ("hevc", 320, 240, False),
            ("hevc", 1216, 720, False),
            ("hevc", 320, 240, True),
            ("av1", 320, 240, False),
            ("av1", 320, 240, True),
            ("vp9", 320, 240, False),
            ("vp9", 854, 480, False),
            ("vp9", 320, 240, True),
        ]
    )
    def test_bit_exact(
        self, codec: str, width: int, height: int, ten_bit: bool
    ) -> None:
        """Every frame's Y, U and V planes equal FFmpeg's software decode."""
        path = _encode(codec, width, height, "yuv420p10le" if ten_bit else "yuv420p")
        self.assert_bit_exact(path, codec, width, height, ten_bit)

    def test_odd_size(self) -> None:
        """Odd sizes are rounded up to even; the visible area is bit-exact."""
        path = _encode("av1", 321, 239)
        frames = (
            torch.from_dlpack(self.decoders.decode(_demux(path, "av1"))).cpu().numpy()
        )
        self.assertEqual(frames.shape[1:], (240 * 3 // 2, 322))
        ref = np.frombuffer(_reference(path, "yuv420p"), np.uint8)
        y = ref.reshape(frames.shape[0], -1)[:, : 321 * 239].reshape(-1, 239, 321)
        np.testing.assert_array_equal(frames[:, :239, :321], y)

    def test_time_window(self) -> None:
        """Only the frames inside the time window are returned."""
        path = _encode("h264", 320, 240, seconds=2)
        packets = _demux(path, "h264", timestamp=(0.5, 1.0))
        frames = torch.from_dlpack(self.decoders.decode(packets))
        cpu = spdl.io.decode_packets(_demux(path, "h264", timestamp=(0.5, 1.0)))
        self.assertEqual(frames.shape[0], len(cpu))

    def test_metadata(self) -> None:
        """A clip's buffer carries the presentation timestamp of each frame: of
        the whole clip, of a time window, and of the selected frames."""
        path = _encode("h264", 320, 240, seconds=2)
        window = (0.5, 1.5)
        full = self.decoders.decode(_demux(path, "h264"))
        packets = _demux(path, "h264", window)
        # `decode` consumes the packets.
        window_timestamps = packets.get_timestamps()
        part = self.decoders.decode(packets)
        indices = [0, 3, 4, part.shape[0] - 1]
        selected = self.decoders.sample_decode(
            _demux(path, "h264", window), sampling_config=indices
        )
        meta, part_meta, selected_meta = full.metadata, part.metadata, selected.metadata
        assert meta is not None and part_meta is not None and selected_meta is not None
        self.assertEqual(len(meta.pts), full.shape[0])
        self.assertEqual(meta.pts, sorted(meta.pts))
        torch.testing.assert_close(
            meta.timestamps, _demux(path, "h264").get_timestamps()
        )
        num, den = meta.time_base
        torch.testing.assert_close([p * num / den for p in meta.pts], meta.timestamps)
        self.assertEqual(len(part_meta.pts), part.shape[0])
        torch.testing.assert_close(part_meta.timestamps, window_timestamps)
        self.assertEqual(selected_meta.pts, [part_meta.pts[i] for i in indices])
        self.assertEqual(selected_meta.time_base, meta.time_base)

    def test_metadata_matches_cpu_decode(self) -> None:
        """The timestamps and time base of a time window decoded on the GPU are
        those of the same window decoded on the CPU."""
        path = _encode("h264", 320, 240, seconds=2)
        window = (0.5, 1.5)
        meta = self.decoders.decode(_demux(path, "h264", window)).metadata
        assert meta is not None
        cpu = spdl.io.decode_packets(_demux(path, "h264", window)).metadata
        self.assertEqual(meta.time_base, cpu.time_base)
        self.assertEqual(meta.pts, cpu.pts)
        torch.testing.assert_close(meta.timestamps, cpu.timestamps)

    def test_sample_decode(self) -> None:
        """Only the selected frames of the time window are returned, through
        each sample decoding method, in the requested order; a repeated index
        repeats its frame."""
        path = _encode("h264", 320, 240, seconds=2)
        window = (0.5, 1.5)
        ref = torch.from_dlpack(
            self.decoders.decode(_demux(path, "h264", window))
        ).cpu()
        indices = [0, 3, 3, 4, ref.shape[0] - 1]

        async def decode_async() -> Any:
            return await self.decoders.sample_decode_async(
                _demux(path, "h264", window), sampling_config=indices
            )

        for buffer in (
            self.decoders.sample_decode(
                _demux(path, "h264", window), sampling_config=indices
            ),
            self.decoders.sample_decode_future(
                _demux(path, "h264", window), sampling_config=indices
            ).result(),
            asyncio.run(decode_async()),
        ):
            hyp = torch.from_dlpack(buffer).cpu()
            torch.testing.assert_close(hyp, ref[indices], rtol=0, atol=0)
        # Unsorted indices are output in the requested order.
        hyp = torch.from_dlpack(
            self.decoders.sample_decode(
                _demux(path, "h264", window), sampling_config=[2, 1]
            )
        ).cpu()
        torch.testing.assert_close(hyp, ref[[2, 1]], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.decoders.sample_decode(
                _demux(path, "h264", window), sampling_config=[]
            )
        # An index beyond the frames is rejected before decoding.
        with self.assertRaises(IndexError):
            self.decoders.sample_decode(
                _demux(path, "h264", window), sampling_config=[0, 999]
            )

    @parameterized.expand(["h264", "hevc"])
    def test_skip_non_reference(self, codec: str) -> None:
        """Pictures that are neither output nor referenced are not decoded: a
        time window late in a long GOP, and frames selected from it or from
        the whole clip, are the same frames as in the whole clip."""
        self.assert_same_frames(_encode(codec, 320, 240, seconds=4, gop=120), codec)

    def test_skip_with_temporal_layers(self) -> None:
        """With HEVC temporal sub-layers, a picture flagged non-reference can be
        referenced from a higher sub-layer; such streams decode every picture,
        and give the same frames as the whole clip."""
        path = _encode(
            "hevc", 320, 240, seconds=4, gop=120, x265_params="temporal-layers=3"
        )
        self.assert_same_frames(path, "hevc")

    def test_skip_from_cra(self) -> None:
        """A time window that starts at an HEVC CRA picture (x265's open GOP,
        a key frame every second), with frames selected from it, gives the
        same frames as the whole clip."""
        self.assert_same_frames(_encode("hevc", 320, 240, seconds=4, gop=30), "hevc")

    def assert_same_frames(self, path: str, codec: str) -> None:
        """Skipping changes neither the frames returned nor their timestamps:
        a time window and a selection match the whole clip's frames and pts."""

        def decode(
            window: tuple[float, float] | None = None,
            frame_indices: list[int] | None = None,
        ) -> tuple[torch.Tensor, list[int]]:
            packets = _demux(path, codec, window)
            buffer = (
                self.decoders.decode(packets)
                if frame_indices is None
                else self.decoders.sample_decode(packets, sampling_config=frame_indices)
            )
            meta = buffer.metadata
            assert meta is not None
            frames = torch.from_dlpack(buffer).cpu()
            self.assertEqual(len(meta.pts), frames.shape[0])
            return frames, meta.pts

        full, full_pts = decode()
        window, window_pts = decode((2.0, 3.0))
        n = window.shape[0]
        starts = [
            k
            for k in range(full.shape[0] - n + 1)
            if torch.equal(full[k : k + n], window)
        ]
        self.assertEqual(len(starts), 1)
        self.assertEqual(window_pts, full_pts[starts[0] : starts[0] + n])
        indices = [1, 2, 7, n - 1]
        selected, selected_pts = decode((2.0, 3.0), indices)
        torch.testing.assert_close(selected, window[indices], rtol=0, atol=0)
        self.assertEqual(selected_pts, [window_pts[i] for i in indices])
        indices = [3, 50, full.shape[0] - 2]
        selected, selected_pts = decode(frame_indices=indices)
        torch.testing.assert_close(selected, full[indices], rtol=0, atol=0)
        self.assertEqual(selected_pts, [full_pts[i] for i in indices])

    def test_decode_async(self) -> None:
        """Clips awaited on an event loop decode to the expected shape."""
        path = _encode("hevc", 320, 240)

        async def decode() -> list[tuple[int, ...]]:
            tasks = [self.decoders.decode_async(_demux(path, "hevc")) for _ in range(4)]
            return [tuple(b.shape) for b in await asyncio.gather(*tasks)]

        shapes = asyncio.run(decode())
        self.assertEqual(len(set(shapes)), 1)
        self.assertEqual(shapes[0][1:], (360, 320))

    def test_decode_releases_the_gil(self) -> None:
        """Other Python threads keep running while `decode` waits for the clip:
        the main thread is never stalled for long during the decode."""
        path = _encode("hevc", 1920, 1080, seconds=4)
        packets = _demux(path, "hevc")
        span: list[float] = []

        def work() -> None:
            t0 = time.monotonic()
            self.decoders.decode(packets)
            span.extend([t0, time.monotonic()])

        worker = threading.Thread(target=work)
        ticks: list[float] = []
        worker.start()
        while worker.is_alive():
            ticks.append(time.monotonic())
        worker.join()
        start, end = span
        during = [t for t in ticks if start <= t <= end]
        gaps = [b - a for a, b in zip([start, *during], [*during, end], strict=True)]
        self.assertGreater(end - start, 0.05)
        self.assertLess(max(gaps), (end - start) / 4)

    def test_stats(self) -> None:
        """The counters account for the clips, and the lane times add up."""
        decoders = spdl.io.rocm_video_decoders(
            spdl.io.rocm_config(device_index=0), num_lanes=2
        )
        good = _encode("h264", 640, 360)
        bad = _encode("h264", 320, 240, "yuv422p")
        with decoders:
            futures = [decoders.decode_future(_demux(good, "h264")) for _ in range(8)]
            futures.append(decoders.decode_future(_demux(bad, "h264")))
            for f in futures:
                f.exception()
            stats = decoders.stats()
        self.assertEqual(stats.clips, 8)
        self.assertEqual(stats.frames, 8 * 30)
        self.assertEqual(stats.failed, 1)
        self.assertEqual(stats.unsupported, 1)
        self.assertEqual(stats.running, 0)
        self.assertEqual(stats.queued, 0)
        self.assertEqual(stats.num_lanes, 2)
        self.assertGreater(stats.engines, 0)
        self.assertGreater(stats.misses, 0)
        self.assertGreaterEqual(stats.setup_ns, stats.alloc_ns)
        self.assertGreater(stats.alloc_ns, 0)
        self.assertGreater(stats.sync_ns, 0)
        self.assertGreater(stats.queue_wait_ns, 0)
        parts = stats.setup_ns + stats.sync_ns + stats.copy_wait_ns
        self.assertLessEqual(parts, stats.busy_ns)

    def test_decode_errors(self) -> None:
        """`decode` raises the clip's error."""
        path = _encode("h264", 320, 240, "yuv422p")
        with self.assertRaises(spdl.io.RocDecUnsupportedStreamError):
            self.decoders.decode(_demux(path, "h264"))
        with self.assertRaisesRegex(RuntimeError, "h264_mp4toannexb"):
            self.decoders.decode(spdl.io.demux_video(_encode("h264", 320, 240)))

    def test_dlpack(self) -> None:
        """The frames are passed to PyTorch on another stream through DLPack."""
        path = _encode("h264", 320, 240)
        buffer = self.decoders.decode(_demux(path, "h264"))
        self.assertEqual(buffer.__dlpack_device__(), (10, 0))
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            frames = torch.from_dlpack(buffer)
        self.assertEqual(frames.device, torch.device("cuda", 0))
        self.assertEqual(frames.shape[1:], (360, 320))

    def test_future(self) -> None:
        """The future implements result, exception and done; result repeats."""
        path = _encode("h264", 320, 240)
        future = self.decoders.decode_future(_demux(path, "h264"))
        first = future.result(timeout=60)
        self.assertTrue(future.done())
        self.assertIsNone(future.exception())
        second = future.result()
        self.assertEqual(first.shape, second.shape)
        np.testing.assert_array_equal(
            torch.from_dlpack(first).cpu().numpy(),
            torch.from_dlpack(second).cpu().numpy(),
        )

    def test_invalid_pix_fmt(self) -> None:
        """An unknown pixel format is rejected when the clip is submitted."""
        path = _encode("h264", 320, 240)
        with self.assertRaises(ValueError):
            invalid: Any = "yuv"
            self.decoders.decode(_demux(path, "h264"), pix_fmt=invalid)

    def test_not_annex_b(self) -> None:
        """H.264 demuxed from MP4 without the bitstream filter is rejected."""
        path = _encode("h264", 320, 240)
        future = self.decoders.decode_future(spdl.io.demux_video(path))
        with self.assertRaisesRegex(RuntimeError, "h264_mp4toannexb"):
            future.result()

    def test_built_with_rocm(self) -> None:
        """`built_with_rocm` reports the ROCm extension where it decodes."""
        self.assertTrue(spdl.io.utils.built_with_rocm())

    def test_supports(self) -> None:
        """`supports` tells the streams the hardware can decode."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 5 "
            "-c:v mpeg4 sample.mp4"
        )
        for packets, expected in [
            (_demux(_encode("h264", 320, 240), "h264"), True),
            (_demux(_encode("h264", 320, 240, "yuv422p"), "h264"), False),
            (_demux(_encode("hevc", 320, 240, "yuv422p10le"), "hevc"), False),
            (spdl.io.demux_video(sample.path), False),
        ]:
            codec = packets.codec
            assert codec is not None
            self.assertEqual(self.decoders.supports(codec), expected)

    def test_unsupported(self) -> None:
        """Streams the hardware cannot decode fail their own future."""
        for pix_fmt in ("yuv422p", "yuv444p"):
            path = _encode("h264", 320, 240, pix_fmt)
            future = self.decoders.decode_future(_demux(path, "h264"))
            self.assertIsInstance(
                future.exception(), spdl.io.RocDecUnsupportedStreamError
            )
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 5 "
            "-c:v mpeg4 sample.mp4"
        )
        with self.assertRaises(spdl.io.RocDecUnsupportedStreamError):
            self.decoders.decode(spdl.io.demux_video(sample.path))


class RocmAsyncTest(_GpuTestCase):
    """`decode_async`: one completion queue (and file descriptor) per loop."""

    def test_many_clips_in_flight(self) -> None:
        """More clips than the default open-file limit (1,024) in flight on
        one loop use one file descriptor."""
        path = _encode("h264", 320, 240, seconds=0.2)
        packets = _demux(path, "h264")
        num_clips = 1100

        async def run() -> tuple[int, list[int], int]:
            before = _open_fds()
            futures = [
                self.decoders.decode_async(packets.clone()) for _ in range(num_clips)
            ]
            in_flight = _open_fds() - before
            frames = [b.shape[0] for b in await asyncio.gather(*futures)]
            loop = asyncio.get_running_loop()
            return in_flight, frames, len(self.decoders._loops.get(loop).pending)

        in_flight, frames, pending = asyncio.run(run())
        self.assertLessEqual(in_flight, 1)
        self.assertEqual(len(frames), num_clips)
        self.assertEqual(set(frames), {6})
        self.assertEqual(pending, 0)

    def test_failure_on_loop(self) -> None:
        """A clip that cannot be decoded fails only its own asyncio future."""
        good = _encode("hevc", 320, 240)
        bad = _encode("h264", 320, 240, "yuv422p")

        async def run() -> "list[spdl.io.ROCmBuffer | BaseException]":
            futures = [
                self.decoders.decode_async(_demux(good, "hevc")),
                self.decoders.decode_async(_demux(bad, "h264")),
                self.decoders.decode_async(_demux(good, "hevc")),
            ]
            return await asyncio.gather(*futures, return_exceptions=True)

        first, failed, last = asyncio.run(run())
        assert not isinstance(first, BaseException)
        assert not isinstance(last, BaseException)
        self.assertEqual(tuple(first.shape[1:]), (360, 320))
        self.assertIsInstance(failed, spdl.io.RocDecUnsupportedStreamError)
        self.assertEqual(tuple(last.shape[1:]), (360, 320))

    def test_multiple_loops(self) -> None:
        """Event loops running in several threads at once each get their own
        completions."""
        path = _encode("vp9", 320, 240)
        results: dict[int, list[int]] = {}

        def run(i: int) -> None:
            async def decode() -> list[int]:
                futures = [
                    self.decoders.decode_async(_demux(path, "vp9")) for _ in range(20)
                ]
                return [b.shape[0] for b in await asyncio.gather(*futures)]

            results[i] = asyncio.run(decode())

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(results), [0, 1, 2, 3])
        for frames in results.values():
            self.assertEqual(frames, [30] * 20)

    def test_closed_loops_are_released(self) -> None:
        """Closed event loops (e.g. of earlier `asyncio.run` calls) are
        forgotten with their file descriptors."""
        path = _encode("h264", 320, 240, seconds=0.2)

        async def decode() -> int:
            return (await self.decoders.decode_async(_demux(path, "h264"))).shape[0]

        asyncio.run(decode())
        before = _open_fds()
        frames = [asyncio.run(decode()) for _ in range(5)]
        self.assertEqual(frames, [6] * 5)
        self.assertEqual(len(self.decoders._loops), 1)
        self.assertLessEqual(_open_fds(), before)

    def test_loop_closed_with_clips_in_flight(self) -> None:
        """Clips still decoding when their event loop closes complete without
        harm, and later loops work."""
        path = _encode("hevc", 1280, 720)

        async def abandon() -> None:
            for _ in range(16):
                self.decoders.decode_async(_demux(path, "hevc"))

        async def decode() -> int:
            return (await self.decoders.decode_async(_demux(path, "hevc"))).shape[0]

        asyncio.run(abandon())
        # Forgets the closed loop (and its queue) while those clips decode.
        frames = [asyncio.run(decode()) for _ in range(3)]
        self.assertEqual(frames, [30] * 3)


class RocmAsyncShutdownTest(_GpuTestCase):
    """`shutdown` settles the pending futures of `decode_async`."""

    def _run(self, wait: bool) -> "list[spdl.io.ROCmBuffer | BaseException]":
        path = _encode("hevc", 640, 360)
        decoders = spdl.io.rocm_video_decoders(
            spdl.io.rocm_config(device_index=0), num_lanes=1
        )

        async def run() -> "list[spdl.io.ROCmBuffer | BaseException]":
            futures = [decoders.decode_async(_demux(path, "hevc")) for _ in range(32)]
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, decoders.shutdown, wait)
            return await asyncio.wait_for(
                asyncio.gather(*futures, return_exceptions=True), timeout=60
            )

        return asyncio.run(run())

    def test_shutdown_waits(self) -> None:
        """With `wait=True`, the pending clips are decoded."""
        shapes = [
            r if isinstance(r, BaseException) else tuple(r.shape[1:])
            for r in self._run(wait=True)
        ]
        self.assertEqual(shapes, [(540, 640)] * 32)

    def test_shutdown_without_waiting(self) -> None:
        """With `wait=False`, the queued clips fail; none is left pending."""
        results = self._run(wait=False)
        self.assertEqual(len(results), 32)
        failed = [r for r in results if isinstance(r, BaseException)]
        for r in failed:
            self.assertIsInstance(r, RuntimeError)
            self.assertIn("shut down", str(r))
        self.assertGreater(len(failed), 0)


class RocmEvictionTest(_GpuTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.decoders.shutdown()
        # Smaller than two surface sets.
        cls.decoders = spdl.io.rocm_video_decoders(
            spdl.io.rocm_config(device_index=0),
            num_lanes=1,
            max_memory_bytes=8 << 20,
        )

    def test_eviction(self) -> None:
        """Surface sets beyond the memory cap are released; decoding stays
        correct."""
        small = _encode("h264", 320, 240)
        large = _encode("h264", 1280, 720)
        for path, w, h in [(small, 320, 240), (large, 1280, 720), (small, 320, 240)]:
            self.assert_bit_exact(path, "h264", w, h, False)
        stats = self.decoders.stats()
        self.assertGreater(stats.evictions, 0)
        self.assertLessEqual(stats.decoders, 1)


class RocmOwnSizeTest(_GpuTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.decoders.shutdown()
        # Every clip below is larger than the only bucket; no memory cap.
        cls.decoders = spdl.io.rocm_video_decoders(
            spdl.io.rocm_config(device_index=0), num_lanes=1, size_buckets=[(64, 64)]
        )

    def test_own_size_sets_are_bounded(self) -> None:
        """A lane keeps at most one surface set of a size outside the buckets,
        so that distinct large sizes do not grow the cache; decoding stays
        correct."""
        for w, h in [(320, 240), (352, 288), (400, 304), (320, 240)]:
            self.assert_bit_exact(_encode("h264", w, h), "h264", w, h, False)
        stats = self.decoders.stats()
        self.assertEqual(stats.decoders, 1)
        self.assertEqual(stats.evictions, 3)


# 300 frames at 30 fps, keyframes every 60 frames.
_GROUP_CLIPS: dict[str, tuple[str, str]] = {
    "h264": ("h264", ""),
    "hevc": ("hevc", "open-gop=0"),
    # Open GOPs (the x265 default): CRA keyframes followed by RASL pictures,
    # which are presented before the CRA and reference the previous group.
    "hevc_open_gop": ("hevc", ""),
    "vp9": ("vp9", ""),
    "av1": ("av1", ""),
}


@_requires_rocm
class TestSampleDecodeGroups(_GpuTestCase):
    """``sample_decode`` decodes only the keyframe groups of the selected
    frames, and outputs the same frames and timestamps as a full decoding;
    ``timestamps`` selects the frame displayed at each time."""

    def _full(self, path: str, codec: str) -> tuple[torch.Tensor, list[float]]:
        buffer = self.decoders.decode(_demux(path, codec))
        meta = buffer.metadata
        assert meta is not None
        return torch.from_dlpack(buffer).cpu(), list(meta.timestamps)

    @parameterized.expand(list(_GROUP_CLIPS))
    def test_same_frames_as_full_decoding(self, name: str) -> None:
        codec, x265 = _GROUP_CLIPS[name]
        path = _encode(codec, 320, 240, seconds=10, gop=60, x265_params=x265)
        full, seconds = self._full(path, codec)
        for case, indices in (
            ("sparse", [7, 100, 298]),
            ("around_keyframes", [57, 58, 59, 60, 61, 177, 178, 179, 180, 181]),
            ("after_keyframes", [120, 121, 240, 241]),
            ("repeated", [5, 5, 130, 130, 130]),
            ("first", [0, 1]),
            ("unsorted", [130, 5, 298, 5, 0]),
        ):
            with self.subTest(case=case):
                buffer = self.decoders.sample_decode(
                    _demux(path, codec), sampling_config=indices
                )
                meta = buffer.metadata
                assert meta is not None
                hyp = torch.from_dlpack(buffer).cpu()
                torch.testing.assert_close(hyp, full[indices], rtol=0, atol=0)
                self.assertEqual(list(meta.timestamps), [seconds[i] for i in indices])

    def test_timestamps(self) -> None:
        path = _encode("h264", 320, 240, seconds=10, gop=60)
        full, seconds = self._full(path, "h264")
        times = [0.0, seconds[10], seconds[10] + 0.01, 4.0, 4.0, 9.99]
        indices = [
            max(i for i, s in enumerate(seconds) if s <= t + 1e-9) for t in times
        ]
        buffer = self.decoders.sample_decode(
            _demux(path, "h264"), sampling_config=spdl.io.TimestampSampling(times)
        )
        torch.testing.assert_close(
            torch.from_dlpack(buffer).cpu(), full[indices], rtol=0, atol=0
        )
        cpu = spdl.io.sample_decode_video(
            _demux(path, "h264"),
            sampling_config=spdl.io.TimestampSampling(times),
            filter_desc=None,
        )
        self.assertEqual(len(cpu), len(times))
        cases: list[tuple[type[Exception], list[float]]] = [
            (IndexError, [-0.1]),
            (IndexError, [10.0]),
        ]
        for error, times in cases:
            with self.subTest(times=times), self.assertRaises(error):
                self.decoders.sample_decode(
                    _demux(path, "h264"),
                    sampling_config=spdl.io.TimestampSampling(times),
                )

    def test_sampling_configs(self) -> None:
        """Each sampling config selects the same frames as the CPU decoding,
        including overlapping clips (each frame decoded once, output clip by
        clip); the selection is keyword-only."""
        path = _encode("h264", 320, 240, seconds=10, gop=60)
        full, seconds = self._full(path, "h264")
        configs: list[Any] = [
            [3, 3, 70, 299],
            spdl.io.ClipSampling(3, 4, step=3, seed=7),
            spdl.io.ClipSampling(2, 3, policy="regular", frame_rate=2),
            spdl.io.AllFrames(frame_rate=7, start=1.0, end=6.0),
            spdl.io.IndexSampling([1, 1, 9], frame_rate=12),
        ]
        for config in configs:
            with self.subTest(config=config):
                indices = spdl.io._sampling._resolve_sampling(
                    _demux(path, "h264"), config
                )
                buffer = self.decoders.sample_decode(
                    _demux(path, "h264"), sampling_config=config
                )
                meta = buffer.metadata
                assert meta is not None
                torch.testing.assert_close(
                    torch.from_dlpack(buffer).cpu(), full[indices], rtol=0, atol=0
                )
                self.assertEqual(list(meta.timestamps), [seconds[i] for i in indices])
        # Clips spanning 119 frames, evenly spaced: they overlap.
        config = spdl.io.ClipSampling(5, 60, step=2, policy="regular")
        last = len(seconds) - 119
        indices = [k * last // 4 + 2 * j for k in range(5) for j in range(60)]
        self.assertEqual(
            spdl.io._sampling._resolve_sampling(_demux(path, "h264"), config), indices
        )
        buffer = self.decoders.sample_decode(
            _demux(path, "h264"), sampling_config=config
        )
        torch.testing.assert_close(
            torch.from_dlpack(buffer).cpu(), full[indices], rtol=0, atol=0
        )
        with self.assertRaises(TypeError):
            self.decoders.sample_decode(_demux(path, "h264"), [0])  # pyre-ignore[19]
