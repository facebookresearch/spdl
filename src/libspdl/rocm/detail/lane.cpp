/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/lane.h"

#include <libspdl/core/sample_plan.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/rocm/detail/color_conversion.h"
#include "libspdl/rocm/detail/hip.h"
#include "libspdl/rocm/detail/rocdec.h"

#include <libspdl/core/rational_utils.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace spdl::rocm::detail {

namespace rd = spdl::rocm::rocdec;

// The state of the clip a lane is decoding.
struct ClipState {
  explicit ClipState(Job& j) : job{j} {}

  Job& job;
  std::optional<core::TimeWindow> window;
  core::Rational time_base{};
  SurfaceSet* set = nullptr;
  VAContextID context = VA_INVALID_ID;
  int context_profile = -1;
  int context_width = 0;
  int context_height = 0;
  // The display area of the current sequence.
  int left = 0;
  int top = 0;
  int width = 0;
  int height = 0;
  bool high_bit_depth = false;
  // The RGB/BGR conversion, resolved at the sequence.
  RgbConversion conversion{};
  size_t num_frames = 0;
  // Presentation timestamps of the output frames, in output order.
  std::vector<int64_t> pts;
  // Position in the time window, and the next selected frame of the job.
  int64_t window_index = 0;
  size_t next_index = 0;
  // The pts of the decode-only packets parsed so far: their pictures are not
  // output.
  std::vector<int64_t> decode_only_pts;
  // The pts of the frames the clip outputs (sorted), if it does not output
  // every frame; pictures that are neither output nor referenced are not
  // decoded.
  std::optional<std::vector<int64_t>> output_pts;
  // The pts of the packet being parsed. Its picture is decoded during the
  // parse call, as each packet carries `ROCDEC_PKT_ENDOFPICTURE`.
  int64_t current_pts = 0;
  // Per surface: the pts of its picture, and whether it was skipped.
  std::vector<int64_t> surface_pts;
  std::vector<bool> skipped;
  std::exception_ptr error;
  std::chrono::steady_clock::duration setup{};
};

namespace {

using Clock = std::chrono::steady_clock;

int round_up_even(int v) {
  return v + (v & 1);
}

rd::rocDecVideoCodec to_rocdec(Codec c) {
  switch (c) {
    case Codec::H264:
      return rd::rocDecVideoCodec_AVC;
    case Codec::HEVC:
      return rd::rocDecVideoCodec_HEVC;
    case Codec::VP9:
      return rd::rocDecVideoCodec_VP9;
    case Codec::AV1:
      return rd::rocDecVideoCodec_AV1;
  }
  return rd::rocDecVideoCodec_AVC;
}

VAProfile va_profile(Codec c, bool high_bit_depth) {
  switch (c) {
    case Codec::H264:
      return VAProfileH264Main;
    case Codec::HEVC:
      return high_bit_depth ? VAProfileHEVCMain10 : VAProfileHEVCMain;
    case Codec::VP9:
      return high_bit_depth ? VAProfileVP9Profile2 : VAProfileVP9Profile0;
    case Codec::AV1:
      return VAProfileAV1Profile0;
  }
  return VAProfileH264Main;
}

// What the start of a clip's bitstream tells about skipping pictures.
struct StreamStart {
  // The first picture is an IDR picture, so the parser displays every
  // picture: `frame_indices` count the same pictures in the packets and on
  // display. (A clip starting at an HEVC CRA has leading pictures that are
  // decoded but not displayed.)
  bool idr = false;
  // HEVC: the clip has an SPS, and every SPS in it declares a single
  // temporal sub-layer (sps_max_sub_layers_minus1 == 0). Only then is a
  // sub-layer non-reference picture (TRAIL_N, ...) referenced by no other
  // picture.
  bool single_temporal_layer = false;
};

// Scans the NAL units (Annex B): for H.264 up to the first picture, for HEVC
// all of them (an SPS can come later in the clip).
StreamStart scan_stream_start(const core::VideoPackets& packets, Codec codec) {
  StreamStart ret;
  const bool hevc = codec == Codec::HEVC;
  bool sps = false;
  bool multi_layer = false;
  bool first_picture = true;
  for (const auto& pkt : packets.pkts.iter_data()) {
    const uint8_t* d = pkt.data;
    for (int i = 0; i + 5 < pkt.size; ++i) {
      if (d[i] != 0 || d[i + 1] != 0 || d[i + 2] != 1) {
        continue;
      }
      const int type = hevc ? (d[i + 3] >> 1) & 0x3F : d[i + 3] & 0x1F;
      if (hevc && type == 33) {
        // NAL unit header (2 bytes), then sps_video_parameter_set_id (4 bits)
        // and sps_max_sub_layers_minus1 (3 bits).
        sps = true;
        multi_layer |= ((d[i + 5] >> 1) & 0x7) != 0;
      } else if (
          first_picture && (hevc ? type < 32 : (type >= 1 && type <= 5))) {
        first_picture = false;
        ret.idr = hevc ? (type == 19 || type == 20) : type == 5;
        if (!hevc) {
          return ret;
        }
      }
      i += 2;
    }
  }
  ret.single_temporal_layer = sps && !multi_layer;
  return ret;
}

// The pts of the frames a clip outputs, sorted (the frames of the time window
// in display order, or those `frame_indices` selects), or nullopt if the clip
// outputs every frame or a packet has no pts. H.264 and HEVC only: there a
// packet carries one picture and the parser flags the non-reference ones.
// HEVC only with one temporal sub-layer: otherwise a picture flagged
// non-reference can still be referenced from a higher sub-layer. With
// `frame_indices`, only if the clip starts at an IDR picture, so that the
// indices select the same pictures here and on display.
std::optional<std::vector<int64_t>> get_output_pts(
    const Job& job,
    const std::optional<core::TimeWindow>& window,
    const core::Rational& time_base) {
  if ((job.codec != Codec::H264 && job.codec != Codec::HEVC) ||
      (!window && job.frame_indices.empty())) {
    return std::nullopt;
  }
  const auto start = scan_stream_start(*job.packets, job.codec);
  if ((job.codec == Codec::HEVC && !start.single_temporal_layer) ||
      (!job.frame_indices.empty() && !start.idr)) {
    return std::nullopt;
  }
  std::vector<int64_t> pts;
  for (const auto& pkt : job.packets->pkts.iter_data()) {
    if (pkt.pts == std::numeric_limits<int64_t>::min()) {
      return std::nullopt;
    }
    if (pkt.decode_only) {
      continue;
    }
    if (!window ||
        core::is_within_window(
            core::to_rational(pkt.pts, time_base),
            std::get<0>(*window),
            std::get<1>(*window))) {
      pts.push_back(pkt.pts);
    }
  }
  std::sort(pts.begin(), pts.end());
  if (job.frame_indices.empty()) {
    return pts;
  }
  std::vector<int64_t> selected;
  // `submit` checked that the indices are non-negative and increasing.
  for (const auto i : job.frame_indices) {
    if (i >= 0 && i < std::ssize(pts)) {
      selected.push_back(pts[static_cast<size_t>(i)]);
    }
  }
  std::sort(selected.begin(), selected.end());
  return selected;
}

int ROCDECAPI sequence_cb(void* user, rd::RocdecVideoFormat* f) {
  return static_cast<Lane*>(user)->on_sequence(f);
}

int ROCDECAPI decode_cb(void* user, rd::RocdecPicParams* p) {
  return static_cast<Lane*>(user)->on_decode(p);
}

int ROCDECAPI display_cb(void* user, rd::RocdecParserDispInfo* d) {
  return static_cast<Lane*>(user)->on_display(d);
}

constexpr size_t kLeadingZeros = 32;

// Maps a parser picture index to the VA surface ID of the set, as in
// rocDecode's VA-API decoder (`VaapiVideoDecoder::SubmitDecode`).
template <typename T>
void map_index(T& idx, const std::vector<VASurfaceID>& ids) {
  if (static_cast<size_t>(idx) >= ids.size()) {
    throw std::runtime_error("Picture index exceeds the surface pool.");
  }
  idx = static_cast<T>(ids[static_cast<size_t>(idx)]);
}

struct Buffers {
  void* pic = nullptr;
  size_t pic_size = 0;
  void* iq = nullptr;
  size_t iq_size = 0;
  void* slices = nullptr;
  size_t slice_size = 0;
};

// Rewrites the parser's picture indices into VA surface IDs and returns the
// buffers to submit. The Rocdec* parameter structs are layout-identical to
// VA-API's.
Buffers prepare(Codec codec, rd::RocdecPicParams* p, const SurfaceSet& set) {
  const auto& ids = set.ids;
  const auto curr = ids.at(static_cast<size_t>(p->curr_pic_idx));
  Buffers b;
  switch (codec) {
    case Codec::HEVC: {
      auto& pp = p->pic_params.hevc;
      pp.curr_pic.pic_idx = curr;
      for (auto& ref : pp.ref_frames) {
        if (ref.pic_idx != 0xFF) {
          map_index(ref.pic_idx, ids);
        }
      }
      b.pic = &pp;
      b.pic_size = sizeof(pp);
      if (pp.pic_fields.bits.scaling_list_enabled_flag) {
        b.iq = &p->iq_matrix.hevc;
        b.iq_size = sizeof(p->iq_matrix.hevc);
      }
      b.slices = p->slice_params.hevc;
      b.slice_size = sizeof(rd::RocdecHevcSliceParams);
      static_assert(sizeof(rd::RocdecHevcPicParams) == 604);
      static_assert(sizeof(rd::RocdecHevcIQMatrix) == 1016);
      static_assert(sizeof(rd::RocdecHevcSliceParams) == 264);
      break;
    }
    case Codec::H264: {
      auto& pp = p->pic_params.avc;
      pp.curr_pic.pic_idx = curr;
      for (auto& ref : pp.ref_frames) {
        if (ref.pic_idx != 0xFF) {
          map_index(ref.pic_idx, ids);
        }
      }
      b.pic = &pp;
      b.pic_size = sizeof(pp);
      b.iq = &p->iq_matrix.avc;
      b.iq_size = sizeof(p->iq_matrix.avc);
      b.slices = p->slice_params.avc;
      b.slice_size = sizeof(rd::RocdecAvcSliceParams);
      static_assert(sizeof(rd::RocdecAvcPicParams) == 672);
      static_assert(sizeof(rd::RocdecAvcIQMatrix) == 240);
      static_assert(sizeof(rd::RocdecAvcSliceParams) == 3128);
      break;
    }
    case Codec::VP9: {
      auto& pp = p->pic_params.vp9;
      for (auto& ref : pp.reference_frames) {
        if (ref != 0xFF) {
          map_index(ref, ids);
        }
      }
      b.pic = &pp;
      b.pic_size = sizeof(pp);
      b.slices = p->slice_params.vp9;
      b.slice_size = sizeof(rd::RocdecVp9SliceParams);
      static_assert(sizeof(rd::RocdecVp9PicParams) == 92);
      static_assert(sizeof(rd::RocdecVp9SliceParams) == 316);
      break;
    }
    case Codec::AV1: {
      auto& pp = p->pic_params.av1;
      pp.current_frame = curr;
      if (pp.current_display_picture != 0xFF) {
        map_index(pp.current_display_picture, ids);
      }
      for (int i = 0; i < pp.anchor_frames_num; ++i) {
        map_index(pp.anchor_frames_list[i], ids);
      }
      for (auto& ref : pp.ref_frame_map) {
        if (ref != 0xFF) {
          map_index(ref, ids);
        }
      }
      b.pic = &pp;
      b.pic_size = sizeof(pp);
      b.slices = p->slice_params.av1;
      b.slice_size = sizeof(rd::RocdecAv1SliceParams);
      static_assert(sizeof(rd::RocdecAv1PicParams) == 1160);
      static_assert(sizeof(rd::RocdecAv1SliceParams) == 40);
      break;
    }
  }
  return b;
}

class VaBuffers {
  VADisplay display_;
  std::vector<VABufferID> ids_;

 public:
  explicit VaBuffers(VADisplay d) : display_{d} {}
  VaBuffers(const VaBuffers&) = delete;
  VaBuffers& operator=(const VaBuffers&) = delete;
  VaBuffers(VaBuffers&&) = delete;
  VaBuffers& operator=(VaBuffers&&) = delete;
  ~VaBuffers() {
    for (auto id : ids_) {
      (void)va().DestroyBuffer(display_, id);
    }
  }
  VABufferID
  create(VAContextID ctx, VABufferType type, size_t size, const void* data) {
    VABufferID id = VA_INVALID_ID;
    check_va(
        va().CreateBuffer(
            display_,
            ctx,
            type,
            static_cast<unsigned>(size),
            1,
            const_cast<void*>(data),
            &id),
        "vaCreateBuffer");
    ids_.push_back(id);
    return id;
  }
};

} // namespace

////////////////////////////////////////////////////////////////////////////////
// Lifecycle
////////////////////////////////////////////////////////////////////////////////

Lane::Lane(Pool& pool, int index_) : pool_{pool}, index{index_} {
  drm_fd_ = ::open(pool_.device.render_node.c_str(), O_RDWR | O_CLOEXEC);
  if (drm_fd_ < 0) {
    throw std::runtime_error(
        core::detail::format(
            "Failed to open {}: {}",
            pool_.device.render_node,
            std::generic_category().message(errno)));
  }
  try {
    init_display();
  } catch (...) {
    release_display();
    throw;
  }
}

void Lane::init_display() {
  const auto& api = va();
  display_ = api.GetDisplayDRM(drm_fd_);
  if (!display_) {
    throw std::runtime_error("vaGetDisplayDRM failed.");
  }
  api.SetInfoCallback(display_, nullptr, nullptr);
  if (api.driver_name) {
    check_va(
        api.SetDriverName(display_, const_cast<char*>(api.driver_name)),
        "vaSetDriverName");
  }
  int major = 0, minor = 0;
  if (auto st = api.Initialize(display_, &major, &minor);
      st != VA_STATUS_SUCCESS) {
    throw std::runtime_error(
        core::detail::format(
            "vaInitialize failed on {}: {}. AMD GPU video decoding needs Mesa's "
            "VA-API driver (radeonsi, e.g. the `mesa-amdgpu-va-drivers` package).",
            pool_.device.render_node,
            api.ErrorStr(st)));
  }
  // Whether the driver takes a DRM format modifier (linear surfaces).
  const VAConfigID cfg = config(VAProfileH264Main);
  unsigned n = 0;
  if (api.QuerySurfaceAttributes(display_, cfg, nullptr, &n) ==
      VA_STATUS_SUCCESS) {
    std::vector<VASurfaceAttrib> attribs(n);
    if (api.QuerySurfaceAttributes(display_, cfg, attribs.data(), &n) ==
        VA_STATUS_SUCCESS) {
      for (const auto& a : attribs) {
        linear_modifier_ |= a.type == VASurfaceAttribDRMFormatModifiers;
      }
    }
  }
}

void Lane::release_display() {
  if (display_) {
    for (auto& [profile, cfg] : configs_) {
      (void)va().DestroyConfig(display_, cfg);
    }
    (void)va().Terminate(display_);
    display_ = nullptr;
  }
  configs_.clear();
  if (drm_fd_ >= 0) {
    ::close(drm_fd_);
    drm_fd_ = -1;
  }
}

Lane::~Lane() {
  stream_.reset();
  release_display();
}

void Lane::wait_started() {
  started_future_.get();
}

void Lane::run() {
  try {
    check_hip(hipSetDevice(pool_.config.device_index), "hipSetDevice");
    stream_ = std::make_unique<Stream>();
  } catch (...) {
    // `Pool::start` fails and stops the lanes; this one takes no clip.
    started_.set_exception(std::current_exception());
    return;
  }
  started_.set_value();
  while (auto job = pool_.next_job(*this)) {
    const auto t0 = Clock::now();
    decode(*job);
    pool_.counters.busy_ns += elapsed_ns(t0);
    pool_.counters.running -= 1;
    pool_.dispose(std::move(*job));
  }
  if (stream_) {
    (void)hipStreamSynchronize(stream_->get());
  }
}

////////////////////////////////////////////////////////////////////////////////
// Parsers, configs and contexts
////////////////////////////////////////////////////////////////////////////////

// A parser per clip: creating one costs microseconds, and a parser that
// decoded another clip does not report a new sequence whose header differs
// only in fields it does not compare (e.g. the bit depth).
void* Lane::create_parser(Codec codec) {
  rd::RocdecParserParams params{};
  params.codec_type = to_rocdec(codec);
  params.max_num_decode_surfaces = 1;
  params.max_display_delay =
      static_cast<uint32_t>(pool_.options.frames_in_flight);
  params.user_data = this;
  params.pfn_sequence_callback = sequence_cb;
  params.pfn_decode_picture = decode_cb;
  params.pfn_display_picture = display_cb;
  void* p = nullptr;
  if (auto st = rd::rocDecCreateVideoParser(&p, &params);
      st != rd::ROCDEC_SUCCESS) {
    throw std::runtime_error(
        core::detail::format(
            "Failed to create the bitstream parser ({}).", int(st)));
  }
  return p;
}

VAConfigID Lane::config(VAProfile profile) {
  if (auto it = configs_.find(profile); it != configs_.end()) {
    return it->second;
  }
  const auto& api = va();
  VAConfigAttrib attrib{VAConfigAttribRTFormat, 0};
  check_va(
      api.GetConfigAttributes(display_, profile, VAEntrypointVLD, &attrib, 1),
      "vaGetConfigAttributes");
  VAConfigID id = VA_INVALID_ID;
  check_va(
      api.CreateConfig(display_, profile, VAEntrypointVLD, &attrib, 1, &id),
      "vaCreateConfig");
  configs_[profile] = id;
  return id;
}

void Lane::ensure_context(VAProfile profile, int width, int height) {
  auto& c = *clip_;
  if (c.context != VA_INVALID_ID && c.context_profile == profile &&
      c.context_width == width && c.context_height == height) {
    return;
  }
  destroy_context();
  check_va(
      va().CreateContext(
          display_,
          config(profile),
          width,
          height,
          VA_PROGRESSIVE,
          c.set->ids.data(),
          static_cast<int>(c.set->ids.size()),
          &c.context),
      "vaCreateContext");
  c.context_profile = profile;
  c.context_width = width;
  c.context_height = height;
}

void Lane::destroy_context() {
  auto& c = *clip_;
  if (c.context != VA_INVALID_ID) {
    (void)va().DestroyContext(display_, c.context);
    c.context = VA_INVALID_ID;
  }
}

////////////////////////////////////////////////////////////////////////////////
// Output
////////////////////////////////////////////////////////////////////////////////

// The output is normally allocated by the submitting thread from the codec
// parameters. If the stream turns out different, it is allocated here, with
// hipMalloc: the user allocator may need the GIL.
void Lane::ensure_output(int width, int height, bool high_bit_depth) {
  auto& job = clip_->job;
  if (job.output && job.width == width && job.height == height &&
      job.high_bit_depth == high_bit_depth) {
    return;
  }
  if (clip_->num_frames > 0) {
    throw std::runtime_error(
        core::detail::format(
            "Changing the frame size or format within a clip is not supported "
            "({}x{} -> {}x{}).",
            job.width,
            job.height,
            width,
            height));
  }
  const size_t capacity = job.capacity ? job.capacity : 1;
  const ROCmConfig cfg{
      pool_.config.device_index, pool_.config.stream, std::nullopt};
  auto out = allocate_output(
      job.format,
      high_bit_depth,
      capacity,
      width,
      height,
      cfg,
      reinterpret_cast<uintptr_t>(stream_->get()));
  // The user allocation is released on a submitting thread.
  if (job.output) {
    pool_.defer_release(std::move(job.output));
  }
  job.output = std::move(out);
  job.capacity = capacity;
  job.width = width;
  job.height = height;
  job.high_bit_depth = high_bit_depth;
}

void Lane::copy_out(size_t surface_index, size_t repeats) {
  auto& c = *clip_;
  auto& job = c.job;
  if (surface_index >= c.set->surfaces.size()) {
    throw std::runtime_error("Picture index exceeds the surface pool.");
  }
  auto& surface = c.set->surfaces[surface_index];
  if (c.num_frames + repeats >= job.capacity) {
    throw std::runtime_error(
        core::detail::format(
            "The clip has more frames than packets in its time window ({}).",
            job.capacity));
  }
  const auto t0 = Clock::now();
  check_va(va().SyncSurface(display_, surface.id), "vaSyncSurface");
  pool_.counters.sync_ns += elapsed_ns(t0);
  const size_t bps = c.high_bit_depth ? 2 : 1;
  const auto stream = stream_->get();
  const uint8_t* y = surface.plane[0] + size_t(c.top) * surface.pitch[0] +
      size_t(c.left) * bps;
  const uint8_t* uv = surface.plane[1] + size_t(c.top / 2) * surface.pitch[1] +
      size_t(c.left) * bps;
  auto* out = static_cast<uint8_t*>(job.output->data());
  const size_t frame_bytes = job.format == RocmOutputFormat::NV12
      ? size_t(job.width) * bps * size_t(job.height) * 3 / 2
      : 3 * size_t(job.width) * size_t(job.height);
  // The output of the n-th selected frame in decoding order.
  const auto slot_data = [&](size_t n) {
    return out + core::get_output_slot(job.output_slots, n) * frame_bytes;
  };
  auto* dst = slot_data(c.num_frames);
  if (job.format == RocmOutputFormat::NV12) {
    const size_t row = size_t(job.width) * bps;
    const size_t luma = row * size_t(job.height);
    check_hip(
        hipMemcpy2DAsync(
            dst,
            row,
            y,
            surface.pitch[0],
            row,
            size_t(job.height),
            hipMemcpyDeviceToDevice,
            stream),
        "hipMemcpy2DAsync");
    check_hip(
        hipMemcpy2DAsync(
            dst + luma,
            row,
            uv,
            surface.pitch[1],
            row,
            size_t(job.height) / 2,
            hipMemcpyDeviceToDevice,
            stream),
        "hipMemcpy2DAsync");
  } else {
    nv12_to_planar_rgb(
        stream,
        y,
        surface.pitch[0],
        uv,
        surface.pitch[1],
        c.high_bit_depth,
        dst,
        job.width,
        job.height,
        job.format == RocmOutputFormat::BGR,
        c.conversion);
  }
  // A repeated index outputs the frame again: copy it within the output.
  for (size_t i = 1; i <= repeats; ++i) {
    check_hip(
        hipMemcpyAsync(
            slot_data(c.num_frames + i),
            dst,
            frame_bytes,
            hipMemcpyDeviceToDevice,
            stream),
        "hipMemcpyAsync");
  }
  surface.copied->record(stream);
  surface.copy_pending = true;
  c.num_frames += 1 + repeats;
}

////////////////////////////////////////////////////////////////////////////////
// Parser callbacks
////////////////////////////////////////////////////////////////////////////////

int Lane::on_sequence(void* format) {
  auto& c = *clip_;
  try {
    const auto t0 = Clock::now();
    const auto& f = *static_cast<rd::RocdecVideoFormat*>(format);
    const auto codec = c.job.codec;
    if (f.chroma_format != rd::rocDecVideoChromaFormat_420) {
      throw UnsupportedStreamError(
          "Only 4:2:0 chroma is supported by the hardware decoder.");
    }
    const int depth_minus8 = f.bit_depth_luma_minus8;
    if (depth_minus8 != 0 && depth_minus8 != 2) {
      throw UnsupportedStreamError(
          core::detail::format(
              "{}-bit video is not supported by the hardware decoder.",
              depth_minus8 + 8));
    }
    if (codec == Codec::H264 && depth_minus8 != 0) {
      throw UnsupportedStreamError(
          "10-bit H.264 is not supported by the hardware decoder.");
    }
    // The parser's count includes its display delay.
    if (int(f.min_num_decode_surfaces) > pool_.surfaces_per_set) {
      throw std::runtime_error(
          core::detail::format(
              "The stream needs {} decode surfaces; at most {} are available.",
              f.min_num_decode_surfaces,
              pool_.surfaces_per_set));
    }
    const bool high = depth_minus8 != 0;
    const int coded_w = static_cast<int>(f.coded_width);
    const int coded_h = static_cast<int>(f.coded_height);
    const auto key = pool_.surface_key(high, coded_w, coded_h);
    if (!c.set || !(c.set->key == key)) {
      if (c.set && c.set->key.high_bit_depth == high &&
          c.set->key.width >= coded_w && c.set->key.height >= coded_h) {
        // A smaller sequence keeps the current surfaces.
      } else {
        destroy_context();
        if (c.set) {
          const auto t_wait = Clock::now();
          for (size_t i = 0; i < c.set->surfaces.size(); ++i) {
            c.set->wait_copied(i);
          }
          pool_.counters.copy_wait_ns += elapsed_ns(t_wait);
          pool_.release(c.set);
          c.set = nullptr;
        }
        c.set = pool_.acquire(*this, key);
      }
    }
    // H.264 and HEVC decode at the VA context's size, so the context is
    // created at the exact coded size. AV1 and VP9 carry the frame size in
    // each picture and use the surface size.
    const bool exact = codec == Codec::H264 || codec == Codec::HEVC;
    ensure_context(
        va_profile(codec, high),
        exact ? coded_w : c.set->key.width,
        exact ? coded_h : c.set->key.height);
    const auto& a = f.display_area;
    if (a.left < 0 || a.top < 0 || a.right <= a.left || a.bottom <= a.top ||
        a.right > c.set->key.width || a.bottom > c.set->key.height) {
      throw std::runtime_error(
          core::detail::format(
              "The display area ({}, {})-({}, {}) is outside the {}x{} "
              "surfaces.",
              a.left,
              a.top,
              a.right,
              a.bottom,
              c.set->key.width,
              c.set->key.height));
    }
    c.left = a.left;
    c.top = a.top;
    c.width = a.right - a.left;
    c.height = a.bottom - a.top;
    c.high_bit_depth = high;
    // The container's tags come first; the parser reports the bitstream's.
    const auto& signal = f.video_signal_description;
    const auto [matrix, range] = core::resolve_color(
        c.job.color_matrix,
        c.job.color_range,
        c.job.container_color,
        core::ColorTags{
            .matrix =
                signal.matrix_coefficients ? signal.matrix_coefficients : 2,
            .range = signal.video_full_range_flag ? 2 : 1});
    // The chroma is bilinear, as the CPU's default
    // (`ChromaUpsamplingMode::Bilinear`), at the container's chroma location
    // (the parser does not report it).
    const auto [h_siting, v_siting] =
        core::get_chroma_siting(c.job.container_color.chroma_location);
    c.conversion = RgbConversion{
        .yuv_to_rgb = core::get_yuv_to_rgb(matrix, range),
        .jpeg = matrix == core::ColorMatrix::BT601 &&
            range == core::ColorRange::Full,
        .h_siting = h_siting,
        .v_siting = v_siting};
    ensure_output(round_up_even(c.width), round_up_even(c.height), high);
    c.setup += Clock::now() - t0;
    return pool_.surfaces_per_set;
  } catch (...) {
    c.error = std::current_exception();
    return 0;
  }
}

int Lane::on_decode(void* picture) {
  auto& c = *clip_;
  if (c.error) {
    return 0;
  }
  try {
    auto* p = static_cast<rd::RocdecPicParams*>(picture);
    if (!c.set || c.context == VA_INVALID_ID) {
      throw std::runtime_error("A picture arrived before its sequence header.");
    }
    const auto idx = static_cast<size_t>(p->curr_pic_idx);
    if (idx >= c.set->surfaces.size()) {
      throw std::runtime_error("Picture index exceeds the surface pool.");
    }
    if (c.skipped.size() < c.set->surfaces.size()) {
      c.skipped.resize(c.set->surfaces.size());
      c.surface_pts.resize(c.set->surfaces.size());
    }
    c.surface_pts[idx] = c.current_pts;
    c.skipped[idx] = !p->ref_pic_flag && c.output_pts &&
        !std::binary_search(
            c.output_pts->begin(), c.output_pts->end(), c.current_pts);
    if (c.skipped[idx]) {
      return 1;
    }
    const auto t0 = Clock::now();
    c.set->wait_copied(idx);
    pool_.counters.copy_wait_ns += elapsed_ns(t0);
    const auto b = prepare(c.job.codec, p, *c.set);
    const uint8_t* data = p->bitstream_data;
    size_t data_size = p->bitstream_data_len;
    if (c.job.codec == Codec::H264 || c.job.codec == Codec::HEVC) {
      // An emulation prevention byte (0x000003) in the first ~32 bytes of
      // the slice data buffer makes the decoder leave the picture
      // unwritten (seen with IDR slices; the following pictures then decode
      // from it until the next IDR). Leading zero bytes before the first
      // start code are allowed by the byte stream format and avoid it. Mesa
      // looks for a start code in the first 64 bytes, so fewer than 61.
      slice_data_.assign(kLeadingZeros, 0);
      slice_data_.insert(slice_data_.end(), data, data + data_size);
      data = slice_data_.data();
      data_size = slice_data_.size();
    }
    const auto& api = va();
    VaBuffers bufs{display_};
    std::vector<VABufferID> ids;
    ids.push_back(bufs.create(
        c.context, VAPictureParameterBufferType, b.pic_size, b.pic));
    if (b.iq) {
      ids.push_back(
          bufs.create(c.context, VAIQMatrixBufferType, b.iq_size, b.iq));
    }
    for (uint32_t i = 0; i < p->num_slices; ++i) {
      ids.push_back(bufs.create(
          c.context,
          VASliceParameterBufferType,
          b.slice_size,
          static_cast<const uint8_t*>(b.slices) + i * b.slice_size));
    }
    ids.push_back(
        bufs.create(c.context, VASliceDataBufferType, data_size, data));
    const auto surface = c.set->ids[idx];
    check_va(api.BeginPicture(display_, c.context, surface), "vaBeginPicture");
    check_va(
        api.RenderPicture(
            display_, c.context, ids.data(), static_cast<int>(ids.size())),
        "vaRenderPicture");
    check_va(api.EndPicture(display_, c.context), "vaEndPicture");
    return 1;
  } catch (...) {
    c.error = std::current_exception();
    return 0;
  }
}

int Lane::on_display(void* info) {
  auto& c = *clip_;
  if (!info || c.error) {
    return c.error ? 0 : 1;
  }
  try {
    const auto& d = *static_cast<rd::RocdecParserDispInfo*>(info);
    const auto idx = static_cast<size_t>(d.picture_index);
    const bool skipped = idx < c.skipped.size() && c.skipped[idx];
    if (idx < c.surface_pts.size() &&
        c.surface_pts[idx] != static_cast<int64_t>(d.pts)) {
      // The picture was not decoded during its own packet: stop skipping.
      c.output_pts.reset();
    }
    // The frame of a decode-only packet is not displayed, as FFmpeg's
    // decoders do not output it.
    if (std::find(
            c.decode_only_pts.begin(),
            c.decode_only_pts.end(),
            static_cast<int64_t>(d.pts)) != c.decode_only_pts.end()) {
      return 1;
    }
    if (c.window) {
      const auto pts =
          core::to_rational(static_cast<int64_t>(d.pts), c.time_base);
      const auto& [start, end] = *c.window;
      if (!core::is_within_window(pts, start, end)) {
        return 1;
      }
    }
    // Frames that are not selected are not copied out. A repeated index
    // outputs the frame again.
    size_t repeats = 0;
    if (const auto& indices = c.job.frame_indices; !indices.empty()) {
      const int64_t frame = c.window_index++;
      const auto pts = static_cast<int64_t>(d.pts);
      // With `ranges`, only the selected frames' groups are decoded: match by
      // pts.
      const auto& selected = c.job.selected_pts;
      const auto matches = [&](size_t i) {
        return selected.empty() ? indices[i] == frame : selected[i] == pts;
      };
      if (c.next_index >= indices.size() || !matches(c.next_index)) {
        return 1;
      }
      while (++c.next_index < indices.size() && matches(c.next_index)) {
        ++repeats;
      }
    }
    if (skipped) {
      throw std::runtime_error(
          "A picture selected for output was not decoded (internal error).");
    }
    copy_out(idx, repeats);
    // The pts of the packet the picture came from (each packet is passed with
    // its timestamp).
    c.pts.insert(c.pts.end(), 1 + repeats, static_cast<int64_t>(d.pts));
    return 1;
  } catch (...) {
    c.error = std::current_exception();
    return 0;
  }
}

////////////////////////////////////////////////////////////////////////////////
// Clips
////////////////////////////////////////////////////////////////////////////////

void Lane::decode(Job& job) {
  ClipState state{job};
  state.window = job.packets->timestamp;
  state.time_base = job.packets->time_base;
  state.output_pts = get_output_pts(job, state.window, state.time_base);
  clip_ = &state;
  try {
    const auto t0 = Clock::now();
    if (job.allocated) {
      check_hip(
          hipStreamWaitEvent(stream_->get(), job.allocated->get(), 0),
          "hipStreamWaitEvent");
    }
    void* p = create_parser(job.codec);
    struct ParserGuard {
      void* p;
      explicit ParserGuard(void* parser) : p{parser} {}
      ParserGuard(const ParserGuard&) = delete;
      ParserGuard& operator=(const ParserGuard&) = delete;
      ParserGuard(ParserGuard&&) = delete;
      ParserGuard& operator=(ParserGuard&&) = delete;
      ~ParserGuard() {
        (void)rd::rocDecDestroyVideoParser(p);
      }
    } guard{p};
    state.setup += Clock::now() - t0;
    // With `ranges`, only those packets are parsed, each range as a separate
    // bitstream (it starts at a keyframe decoding can start from).
    const auto parse_eos = [&] {
      rd::RocdecSourceDataPacket eos{};
      eos.flags = rd::ROCDEC_PKT_ENDOFSTREAM;
      const auto st = rd::rocDecParseVideoData(p, &eos);
      if (state.error) {
        std::rethrow_exception(state.error);
      }
      if (st != rd::ROCDEC_SUCCESS) {
        throw std::runtime_error(
            core::detail::format(
                "Failed to flush the bitstream parser ({}).", int(st)));
      }
    };
    const auto& ranges = job.ranges;
    size_t next_packet = 0;
    size_t range = 0;
    for (auto pkt : job.packets->pkts.iter_data()) {
      const size_t i = next_packet++;
      if (!ranges.empty()) {
        if (range == ranges.size()) {
          break;
        }
        if (i < ranges[range].first) {
          continue;
        }
      }
      rd::RocdecSourceDataPacket packet{};
      packet.flags = rd::ROCDEC_PKT_ENDOFPICTURE | rd::ROCDEC_PKT_TIMESTAMP;
      packet.payload_size = static_cast<uint32_t>(pkt.size);
      packet.payload = pkt.data;
      packet.pts = static_cast<rd::RocdecTimeStamp>(pkt.pts);
      state.current_pts = pkt.pts;
      if (pkt.decode_only) {
        state.decode_only_pts.push_back(pkt.pts);
      }
      const auto st = rd::rocDecParseVideoData(p, &packet);
      if (state.error) {
        std::rethrow_exception(state.error);
      }
      if (st != rd::ROCDEC_SUCCESS) {
        throw std::runtime_error(
            core::detail::format(
                "Failed to parse the bitstream ({}).", int(st)));
      }
      if (!ranges.empty() && i + 1 == ranges[range].second) {
        parse_eos();
        ++range;
      }
    }
    if (ranges.empty()) {
      parse_eos();
    }
    finish(job);
  } catch (...) {
    abort(job, std::current_exception());
  }
  clip_ = nullptr;
}

void Lane::finish(Job& job) {
  auto& c = *clip_;
  if (!job.selected_pts.empty() && c.next_index < job.selected_pts.size()) {
    throw std::runtime_error(
        core::detail::format(
            "{} of the {} selected frames were not output by their decoding "
            "groups (internal error).",
            job.selected_pts.size() - c.next_index,
            job.selected_pts.size()));
  }
  if (const auto& indices = job.frame_indices; c.next_index < indices.size()) {
    throw std::runtime_error(
        core::detail::format(
            "Frame index {} is out of range: the time window has {} frames.",
            indices[c.next_index],
            c.window_index));
  }
  if (c.num_frames == 0) {
    throw std::runtime_error("No frames were decoded.");
  }
  auto ready = std::make_shared<Event>();
  ready->record(stream_->get());
  destroy_context();
  pool_.release(c.set);
  c.set = nullptr;
  auto out = std::move(job.output);
  out->shape[0] = c.num_frames;
  out->ready = std::move(ready);
  out->metadata = std::make_shared<core::FramesMetadata>(core::FramesMetadata{
      .pts = core::to_output_order(std::move(c.pts), job.output_slots),
      .time_base = c.time_base});
  pool_.counters.clips += 1;
  pool_.counters.frames += static_cast<int64_t>(c.num_frames);
  pool_.counters.setup_ns +=
      std::chrono::duration_cast<std::chrono::nanoseconds>(c.setup).count();
  job.future->set_result(std::move(*out));
}

void Lane::abort(Job& job, std::exception_ptr error) {
  auto& c = *clip_;
  destroy_context();
  (void)hipStreamSynchronize(stream_->get());
  if (c.set) {
    for (auto& s : c.set->surfaces) {
      s.copy_pending = false;
    }
    pool_.release(c.set);
    c.set = nullptr;
  }
  pool_.counters.fail(error);
  if (job.output) {
    pool_.defer_release(std::move(job.output));
  }
  job.future->set_error(std::move(error));
}

} // namespace spdl::rocm::detail
