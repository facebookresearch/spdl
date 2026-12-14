/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/codec.h>

#include "libspdl/core/detail/container_ops.h"

#include <utility>

namespace spdl::core {

template <MediaType media>
Codec<media>::Codec(const Codec<media>& other)
    : codecpar_(
          other.codecpar_ ? detail::get_container_ops().copy_codec_parameters(
                                other.codecpar_)
                          : nullptr),
      props_(other.props_) {}

template <MediaType media>
Codec<media>& Codec<media>::operator=(const Codec<media>& other) {
  Codec<media> tmp(other);
  *this = std::move(tmp);
  return *this;
}

template <MediaType media>
Codec<media>::Codec(Codec<media>&& other) noexcept {
  *this = std::move(other);
}

template <MediaType media>
Codec<media>& Codec<media>::operator=(Codec<media>&& other) noexcept {
  using std::swap;
  swap(codecpar_, other.codecpar_);
  swap(props_, other.props_);
  return *this;
}

template <MediaType media>
Codec<media>::~Codec() {
  if (codecpar_) {
    detail::get_container_ops().free_codec_parameters(codecpar_);
  }
}

template <MediaType media>
std::string Codec<media>::get_name() const {
  return props_.name;
}

template <MediaType media>
int64_t Codec<media>::get_bit_rate() const {
  return props_.bit_rate;
}

template <MediaType media>
int Codec<media>::get_bits_per_sample() const {
  return props_.bits_per_sample;
}

template <MediaType media>
int Codec<media>::get_width() const
  requires VisualMedia<media>
{
  return props_.width;
}

template <MediaType media>
int Codec<media>::get_height() const
  requires VisualMedia<media>
{
  return props_.height;
}

template <MediaType media>
int Codec<media>::get_sample_rate() const
  requires AudioMedia<media>
{
  return props_.sample_rate;
}

template <MediaType media>
int Codec<media>::get_num_channels() const
  requires AudioMedia<media>
{
  return props_.num_channels;
}

template <MediaType media>
std::string Codec<media>::get_channel_layout() const
  requires AudioMedia<media>
{
  return props_.channel_layout;
}

template <MediaType media>
std::string Codec<media>::get_sample_fmt() const
  requires AudioMedia<media>
{
  return props_.sample_fmt;
}

template <MediaType media>
CodecID Codec<media>::get_codec_id() const {
  return props_.codec_id;
}

template <MediaType media>
std::string Codec<media>::get_pix_fmt() const
  requires VisualMedia<media>
{
  return props_.pix_fmt;
}

template <MediaType media>
Rational Codec<media>::get_sample_aspect_ratio() const
  requires VisualMedia<media>
{
  return props_.sample_aspect_ratio;
}

template <MediaType media>
ColorTags Codec<media>::get_color_tags() const
  requires VisualMedia<media>
{
  return props_.color_tags;
}

template <MediaType media>
Rational Codec<media>::get_time_base() const {
  return props_.time_base;
}

template <MediaType media>
Rational Codec<media>::get_frame_rate() const {
  return props_.frame_rate;
}

template class Codec<MediaType::Audio>;
template class Codec<MediaType::Video>;
template class Codec<MediaType::Image>;

} // namespace spdl::core
