# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import spdl.io
import spdl.io.utils
import torch
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

_SRC = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=320x240:rate=10"
_X264 = "-c:v libx264 -pix_fmt yuv420p -bf 3"
_X265 = "-c:v libx265 -pix_fmt yuv420p -x265-params log-level=error:keyint=60"

# name -> (ffmpeg command, bitstream filter). 300 frames with keyframes
# every 60 frames, except the last clip.
CLIPS: dict[str, tuple[str, str | None]] = {
    # Closed GOPs: every keyframe is an IDR.
    "h264": (
        f"{_SRC} -frames:v 300 {_X264} -g 60 -sc_threshold 0 sample.mp4",
        "h264_mp4toannexb",
    ),
    # Open GOPs: the keyframes after the first are non-IDR I frames, which
    # the following B-frames reference across.
    "h264_open_gop": (
        f"{_SRC} -frames:v 300 {_X264} -g 60 -sc_threshold 0 "
        "-x264-params open_gop=1 sample.mp4",
        "h264_mp4toannexb",
    ),
    # Open GOPs (the libx265 default): CRA keyframes followed by RASL
    # pictures, which are presented before the CRA and reference the previous
    # GOP.
    "hevc_open_gop": (
        f"{_SRC} -frames:v 300 {_X265}:min-keyint=60:scenecut=0 sample.mp4",
        "hevc_mp4toannexb",
    ),
    "hevc": (
        f"{_SRC} -frames:v 300 {_X265}:min-keyint=60:scenecut=0:open-gop=0 sample.mp4",
        "hevc_mp4toannexb",
    ),
    "vp9": (
        f"{_SRC} -frames:v 300 -c:v libvpx-vp9 -deadline realtime -g 60 sample.webm",
        None,
    ),
    # The open-GOP HEVC clip cut at a CRA keyframe (MPEG-TS keeps the RASL
    # packets after it, which the decoder drops): the frames of the clip are
    # not those of its packets.
    "hevc_starts_at_cra": (
        f"{_SRC} -frames:v 300 {_X265}:min-keyint=60:scenecut=0 a.mp4 && "
        f"{FFMPEG_CLI} -hide_banner -y -ss 12 -i a.mp4 -c copy "
        "-bsf:v hevc_mp4toannexb sample.ts && rm a.mp4",
        None,
    ),
    # Two H.264 streams (keyframes every 30 frames) joined in MPEG-TS, which
    # keeps the parameter sets in band: the second one changes the picture
    # parameter set.
    "h264_parameter_change": (
        f"{_SRC} -frames:v 90 {_X264} -g 30 -crf 18 "
        "-x264-params repeat-headers=1 a.ts && "
        f"{_SRC} -frames:v 90 {_X264} -g 30 -crf 35 "
        "-x264-params repeat-headers=1:weightp=0 b.ts && "
        "printf 'file a.ts\\nfile b.ts\\n' > list.txt && "
        f"{FFMPEG_CLI} -hide_banner -y -f concat -i list.txt -c copy sample.ts && "
        "rm a.ts b.ts list.txt",
        None,
    ),
}

# Frame indices: spread over the clip; around keyframes (with the leading
# pictures before them); only right after keyframes; only leading pictures.
INDICES: dict[str, list[int]] = {
    "sparse": [7, 100, 298],
    "around_keyframes": [57, 58, 59, 60, 61, 177, 178, 179, 180, 181],
    "after_keyframes": [120, 121, 240, 241],
    "leading": [238],
    "first": [0, 1],
}
_PARAMETER_CHANGE_INDICES: dict[str, list[int]] = {
    "sparse": [7, 100, 178],
    "around_keyframes": [88, 89, 90, 91, 118, 119, 120],
    "after_keyframes": [90, 91, 150, 151],
    "leading": [149],
    "first": [0, 1],
}


def _demux(
    src: SrcInfo, bsf: str | None, window=None
) -> spdl.io.VideoPackets:  # pyre-ignore[2]
    return spdl.io.demux_video(src.path, bsf=bsf, timestamp=window)


def _pts(buffer: spdl.io.CUDABuffer) -> list[int]:
    metadata = buffer.metadata
    assert metadata is not None
    return list(metadata.pts)


class TestSparseFrameIndices(unittest.TestCase):
    """With ``frame_indices``, ``CudaDecoders`` decodes only the decoding
    groups of the selected frames, and outputs the same frames as a full
    decoding (testsrc2 frames all differ)."""

    @parameterized.expand(list(CLIPS))
    def test_same_frames_as_full_decoding(self, name: str) -> None:
        cmd, bsf = CLIPS[name]
        src = get_sample(cmd)
        cases = (
            _PARAMETER_CHANGE_INDICES if name.endswith(("change", "cra")) else INDICES
        )
        cfg = spdl.io.cuda_config(device_index=0)
        # Seeking in MPEG-TS is not keyframe-accurate: no time window there.
        windows = [None] if name.endswith(("change", "cra")) else [None, (5.05, 25.0)]
        with spdl.io.cuda_decoders(cfg) as decoders:
            for window in windows:
                full = decoders.decode(_demux(src, bsf, window))
                frames, pts = spdl.io.to_torch(full).cpu(), _pts(full)
                for case, indices in cases.items():
                    indices = [i for i in indices if i < len(frames)]
                    if not indices:
                        continue
                    with self.subTest(window=window, case=case):
                        buffer = decoders.decode(
                            _demux(src, bsf, window), frame_indices=indices
                        )
                        actual = spdl.io.to_torch(buffer).cpu()
                        self.assertTrue(torch.equal(actual, frames[indices]))
                        self.assertEqual(_pts(buffer), [pts[i] for i in indices])
