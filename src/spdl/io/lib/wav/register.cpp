/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "sample_conversion.h"
#include "wav_utils.h"

#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "memoryview_utils.h"

namespace nb = nanobind;

namespace spdl::core {
namespace {

struct WAVSamples {
  WAVHeader header;
  std::string_view samples;
  size_t num_frames;
};

WAVSamples extract_samples(
    const char* p,
    size_t s,
    std::optional<double> time_offset_seconds,
    std::optional<double> duration_seconds) {
  std::string_view d{p, s};
  WAVSamples ret{};
  ret.header = parse_wav_header(d);
  ret.samples = extract_wav_samples(d, time_offset_seconds, duration_seconds);
  ret.num_frames = ret.samples.size() / ret.header.block_align;
  return ret;
}

std::optional<FloatLayout> parse_sample_fmt(
    const std::optional<std::string>& sample_fmt) {
  if (!sample_fmt) {
    return std::nullopt;
  }
  if (*sample_fmt == "flt") {
    return FloatLayout::interleaved;
  }
  if (*sample_fmt == "fltp") {
    return FloatLayout::planar;
  }
  throw std::domain_error(
      "sample_fmt must be None, \"flt\" or \"fltp\", but found \"" +
      *sample_fmt + "\".");
}

const char* get_native_typestr(const WAVHeader& header) {
  switch (header.bits_per_sample) {
    case 8:
      return "|u1";
    case 16:
      return "<i2";
    case 24:
      throw std::domain_error(
          "24-bit PCM has no native dtype. "
          "Set sample_fmt to \"flt\" or \"fltp\".");
    case 32:
      return header.audio_format == 3 ? "<f4" : "<i4";
    case 64:
      return "<f8";
    default:
      throw std::domain_error(
          "Unsupported bits_per_sample: " +
          std::to_string(header.bits_per_sample));
  }
}

nb::dict make_array_interface(
    nb::tuple shape,
    const char* typestr,
    const void* data,
    bool read_only,
    nb::handle owner) {
  nb::dict array_interface;
  array_interface["version"] = 3;
  array_interface["shape"] = shape;
  array_interface["typestr"] = nb::str{typestr};
  array_interface["data"] =
      nb::make_tuple(reinterpret_cast<uintptr_t>(data), read_only);
  array_interface["owner"] = owner;
  return array_interface;
}

nb::dict view_samples(const WAVSamples& w, bool read_only, nb::handle owner) {
  return make_array_interface(
      nb::make_tuple(w.num_frames, w.header.num_channels),
      get_native_typestr(w.header),
      w.samples.data(),
      read_only,
      owner);
}

// A GIL hand-off between threads takes more time than the conversion of a
// small output. Thus the conversion releases the GIL only for a large output.
constexpr size_t kMinSizeToReleaseGIL = 256 * 1024;

void convert(const WAVSamples& w, FloatLayout layout, char* dst, size_t size) {
  if (size < kMinSizeToReleaseGIL) {
    convert_to_float(w.header, w.samples, dst, layout);
    return;
  }
  nb::gil_scoped_release _{};
  convert_to_float(w.header, w.samples, dst, layout);
}

nb::dict convert_samples(const WAVSamples& w, FloatLayout layout) {
  const size_t size = float_output_size(w.header, w.num_frames);
  if (size > static_cast<size_t>(PY_SSIZE_T_MAX)) {
    throw std::domain_error("The float output is too large");
  }
  // A bytearray made from a null pointer is not initialized.
  auto out = nb::steal(
      PyByteArray_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size)));
  if (!out.is_valid()) {
    throw nb::python_error();
  }
  char* dst = PyByteArray_AsString(out.ptr());
  convert(w, layout, dst, size);
  auto shape = layout == FloatLayout::planar
      ? nb::make_tuple(w.header.num_channels, w.num_frames)
      : nb::make_tuple(w.num_frames, w.header.num_channels);
  return make_array_interface(shape, "<f4", dst, false, out);
}

nb::dict load_wav_impl(
    const char* p,
    size_t s,
    bool read_only,
    nb::handle owner,
    std::optional<double> time_offset_seconds,
    std::optional<double> duration_seconds,
    const std::optional<std::string>& sample_fmt) {
  const auto layout = parse_sample_fmt(sample_fmt);
  if (!layout) {
    WAVSamples w{};
    {
      nb::gil_scoped_release _{};
      w = extract_samples(p, s, time_offset_seconds, duration_seconds);
    }
    return view_samples(w, read_only, owner);
  }
  // The parse is short, so it holds the GIL. Then the conversion releases the
  // GIL at most once.
  return convert_samples(
      extract_samples(p, s, time_offset_seconds, duration_seconds), *layout);
}

WAVHeader parse_wav_impl(const char* p, size_t s) {
  WAVHeader header{};
  {
    nb::gil_scoped_release _{};
    std::string_view d{p, s};
    header = parse_wav_header(d);
  }
  return header;
}

bool is_read_only(const nb::memoryview& data) {
  return PyMemoryView_GET_BUFFER(data.ptr())->readonly != 0;
}

NB_MODULE(_wav, m) {
  nb::class_<WAVHeader>(m, "WAVHeader", "WAV file header information.")
      .def_ro(
          "audio_format",
          &WAVHeader::audio_format,
          "Audio format code (1=PCM, 3=IEEE float, etc.). For\n"
          "WAVE_FORMAT_EXTENSIBLE (65534) with a PCM or IEEE float\n"
          "sub-format, the code of the sub-format.")
      .def_ro(
          "num_channels", &WAVHeader::num_channels, "Number of audio channels")
      .def_ro("sample_rate", &WAVHeader::sample_rate, "Sample rate in Hz")
      .def_ro(
          "byte_rate",
          &WAVHeader::byte_rate,
          "Byte rate (sample_rate * num_channels * bits_per_sample / 8)")
      .def_ro(
          "block_align",
          &WAVHeader::block_align,
          "Block alignment (num_channels * bits_per_sample / 8)")
      .def_ro("bits_per_sample", &WAVHeader::bits_per_sample, "Bits per sample")
      .def_ro(
          "data_size", &WAVHeader::data_size, "Size of audio data in bytes");
  m.def(
      "load_wav",
      [](const nb::memoryview& data,
         std::optional<double> time_offset_seconds = std::nullopt,
         std::optional<double> duration_seconds = std::nullopt,
         const std::optional<std::string>& sample_fmt =
             std::nullopt) -> nb::dict {
        auto sv = ::spdl::detail::memoryview_to_sv(data);
        return load_wav_impl(
            sv.data(),
            sv.size(),
            is_read_only(data),
            data,
            time_offset_seconds,
            duration_seconds,
            sample_fmt);
      },
      nb::arg("data"),
      nb::kw_only(),
      nb::arg("time_offset_seconds") = nb::none(),
      nb::arg("duration_seconds") = nb::none(),
      nb::arg("sample_fmt") = nb::none(),
      "Extract audio samples from WAV data.\n\n"
      "Args:\n"
      "    data: Buffer containing binary WAV data\n"
      "    time_offset_seconds: Optional starting time in seconds (default: 0.0)\n"
      "    duration_seconds: Optional duration in seconds (default: until end)\n"
      "    sample_fmt: None for a view of the samples in their native dtype,\n"
      "        \"flt\" for float32 samples of shape (num_samples, num_channels),\n"
      "        or \"fltp\" for float32 samples of shape (num_channels, num_samples)\n\n"
      "Returns:\n"
      "    dict: Dictionary compliant with Array Interface Protocol containing:\n"
      "        - version: Protocol version (3)\n"
      "        - shape: Tuple of (num_samples, num_channels), or\n"
      "          (num_channels, num_samples) for \"fltp\"\n"
      "        - typestr: Data type string\n"
      "        - data: Tuple of (data_pointer, read_only_flag)\n"
      "        - owner: Object owning the data buffer: the input for a view,\n"
      "          or a new bytearray for float32 samples\n\n"
      "Raises:\n"
      "    WAVParseError: If the WAV data is invalid or time range is out of bounds");

  m.def(
      "parse_wav",
      [](const nb::memoryview& data) -> WAVHeader {
        auto sv = ::spdl::detail::memoryview_to_sv(data);
        return parse_wav_impl(sv.data(), sv.size());
      },
      nb::arg("data"),
      "Parse WAV file header and extract metadata.\n\n"
      "Args:\n"
      "    data: Buffer containing binary WAV data\n\n"
      "Returns:\n"
      "    WAVHeader: Object containing WAV header information with attributes:\n"
      "        - audio_format: Audio format code (1=PCM, 3=IEEE float, etc.),\n"
      "          or the code of the PCM or IEEE float sub-format of\n"
      "          WAVE_FORMAT_EXTENSIBLE\n"
      "        - num_channels: Number of audio channels\n"
      "        - sample_rate: Sample rate in Hz\n"
      "        - byte_rate: Byte rate (sample_rate * num_channels * bits_per_sample / 8)\n"
      "        - block_align: Block alignment (num_channels * bits_per_sample / 8)\n"
      "        - bits_per_sample: Bits per sample\n"
      "        - data_size: Size of audio data in bytes\n\n"
      "Raises:\n"
      "    WAVParseError: If the WAV data is invalid or malformed");
}
} // namespace
} // namespace spdl::core
