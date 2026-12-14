/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/color.h>
#include <libspdl/core/types.h>

#include <cstdint>
#include <string>

struct AVCodecParameters;

namespace spdl::core {
namespace detail {
struct ContainerAccess;
} // namespace detail

/// Codec information wrapper.
///
/// This class encapsulates codec parameters and provides a media-type-aware
/// interface for accessing codec properties. It abstracts away
/// AVCodecParameters so that SPDL public headers do not require FFmpeg headers.
///
/// This class is primarily intended to carry information about codecs for
/// decoding operations, as AVCodecParameters is required when creating
/// decoders. Codec objects are created by libspdl_ffmpeg (for example by
/// demuxers), which also manages the underlying codec parameters.
template <MediaType media>
class Codec {
  friend struct detail::ContainerAccess;

  struct Properties {
    Rational time_base{};
    Rational frame_rate{};
    // Names point to static strings of FFmpeg.
    const char* name = "";
    CodecID codec_id = CodecID::Unknown;
    int64_t bit_rate = 0;
    int bits_per_sample = 0;
    // Audio
    int sample_rate = 0;
    int num_channels = 0;
    const char* sample_fmt = "";
    std::string channel_layout;
    // Video / Image
    int width = 0;
    int height = 0;
    const char* pix_fmt = "";
    Rational sample_aspect_ratio{};
    ColorTags color_tags{};
  };

  // Opaque to libspdl_core. Owned through libspdl_ffmpeg.
  AVCodecParameters* codecpar_ = nullptr;
  Properties props_{};

 public:
  /// Default constructor.
  Codec() = default;

  /// Destructor.
  ~Codec();

  /// Copy constructor.
  explicit Codec(const Codec<media>&);

  /// Move constructor.
  Codec(Codec<media>&&) noexcept;

  /// Copy assignment operator.
  Codec<media>& operator=(const Codec<media>&);

  /// Move assignment operator.
  Codec<media>& operator=(Codec<media>&&) noexcept;

  ////////////////////////////////////////////////////////////////////////////////
  // Common getters
  ////////////////////////////////////////////////////////////////////////////////

  /// Get the codec name.
  /// @return Codec name as a string.
  std::string get_name() const;

  /// Get the codec ID.
  /// @return Codec identifier.
  CodecID get_codec_id() const;

  /// Get the bit rate.
  /// @return Bit rate in bits per second.
  int64_t get_bit_rate() const;

  /// Get bits per sample.
  /// @return Number of bits per sample.
  int get_bits_per_sample() const;

  /// Get the time base.
  /// @return Time base as a rational number.
  Rational get_time_base() const;

  /// Get the frame rate.
  /// @return Frame rate as a rational number.
  Rational get_frame_rate() const;

  ////////////////////////////////////////////////////////////////////////////////
  // Audio-specific getters
  ////////////////////////////////////////////////////////////////////////////////

  /// Get the audio sample rate.
  /// @return Sample rate in Hz.
  int get_sample_rate() const
    requires AudioMedia<media>;

  /// Get the number of audio channels.
  /// @return Number of channels.
  int get_num_channels() const
    requires AudioMedia<media>;

  /// Get the audio sample format.
  /// @return Sample format as a string.
  std::string get_sample_fmt() const
    requires AudioMedia<media>;

  /// Get the audio channel layout.
  /// @return Channel layout as a string.
  std::string get_channel_layout() const
    requires AudioMedia<media>;

  ////////////////////////////////////////////////////////////////////////////////
  // Video/Image-specific getters
  ////////////////////////////////////////////////////////////////////////////////

  /// Get the video/image width.
  /// @return Width in pixels.
  int get_width() const
    requires VisualMedia<media>;

  /// Get the video/image height.
  /// @return Height in pixels.
  int get_height() const
    requires VisualMedia<media>;

  /// Get the pixel format.
  /// @return Pixel format as a string.
  std::string get_pix_fmt() const
    requires VisualMedia<media>;

  /// Get the sample aspect ratio.
  /// @return Sample aspect ratio as a rational number.
  Rational get_sample_aspect_ratio() const
    requires VisualMedia<media>;

  /// Get the color matrix and range the container (or the demuxer) reports.
  /// @return The tags, unspecified if unknown.
  ColorTags get_color_tags() const
    requires VisualMedia<media>;
};

/// Audio codec type alias.
using AudioCodec = Codec<MediaType::Audio>;
/// Video codec type alias.
using VideoCodec = Codec<MediaType::Video>;
/// Image codec type alias.
using ImageCodec = Codec<MediaType::Image>;

} // namespace spdl::core
