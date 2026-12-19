/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/adaptor.h>

#include "libspdl/ffmpeg/detail/ctx_utils.h"
#include "libspdl/ffmpeg/detail/png_stream_info.h"
#include "libspdl/ffmpeg/detail/stream_info.h"

#include <memory>

extern "C" {
#include <libavutil/mem.h>
}

using namespace spdl::core::detail;

namespace spdl::core {
namespace {
// A `.png` file of a PNG image that is not animated opens with `png_pipe`
// (see `open_png_path`), and a JPEG file opens with `image2` (see
// `open_jpeg_path`), without the format probe, unless the format is given
// (and for JPEG files, the format options). Other paths open with the format
// probe.
AVFormatInputContextPtr open_input(
    const std::string& url,
    const DemuxConfig& dmx_cfg) {
  if (!dmx_cfg.format) {
    if (auto ret = open_png_path(url, dmx_cfg.format_options)) {
      return ret;
    }
    if (!dmx_cfg.format_options || dmx_cfg.format_options->empty()) {
      if (auto ret = open_jpeg_path(url)) {
        return ret;
      }
    }
  }
  return get_input_format_ctx(url, dmx_cfg.format, dmx_cfg.format_options);
}

class BasicInterface : public DataInterface {
  detail::AVFormatInputContextPtr fmt_ctx;

 public:
  BasicInterface(
      const std::string& url,
      const DemuxConfig& dmx_cfg,
      const std::optional<std::string>& name)
      : fmt_ctx(open_input(url, dmx_cfg)) {
    if (name) {
      const std::string& nm = *name;
      // Free existing URL if present before overwriting
      if (fmt_ctx->url) {
        av_freep(&fmt_ctx->url);
      }
      fmt_ctx->url = av_strdup(nm.c_str());
    }
  }
  ~BasicInterface() override = default;
  AVFormatContext* get_fmt_ctx() override {
    return fmt_ctx.get();
  }
};
} // namespace

DataInterfacePtr SourceAdaptor::get_interface(
    std::string_view url,
    const DemuxConfig& dmx_cfg,
    const std::optional<std::string>& name) const {
  return DataInterfacePtr(new BasicInterface(std::string{url}, dmx_cfg, name));
}
} // namespace spdl::core
