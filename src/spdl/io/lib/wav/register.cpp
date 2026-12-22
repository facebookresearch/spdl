/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "sample_conversion.h"
#include "wav_utils.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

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

// The dtype of the samples, as the array interface (`typestr`) and the buffer
// protocol (`format`) name it.
struct SampleType {
  const char* typestr;
  const char* format;
  Py_ssize_t itemsize;
};

constexpr SampleType kFloat32{"<f4", "<f", 4};

SampleType get_native_type(const WAVHeader& header) {
  switch (header.bits_per_sample) {
    case 8:
      return {"|u1", "B", 1};
    case 16:
      return {"<i2", "<h", 2};
    case 24:
      throw std::domain_error(
          "24-bit PCM has no native dtype. "
          "Set sample_fmt to \"flt\" or \"fltp\".");
    case 32:
      return header.audio_format == 3 ? kFloat32 : SampleType{"<i4", "<i", 4};
    case 64:
      return {"<f8", "<d", 8};
    default:
      throw std::domain_error(
          "Unsupported bits_per_sample: " +
          std::to_string(header.bits_per_sample));
  }
}

// A buffer export. The export keeps the memory valid (it cannot be released
// or resized) while it exists.
class BufferExport {
  Py_buffer view_{};
  bool valid_ = false;

  void release() {
    if (valid_) {
      PyBuffer_Release(&view_);
      valid_ = false;
    }
  }

 public:
  BufferExport() = default;
  // Returns false if the object cannot export a buffer for the flags. The
  // Python error is set then.
  bool get(nb::handle obj, int flags) {
    release();
    valid_ = PyObject_GetBuffer(obj.ptr(), &view_, flags) == 0;
    return valid_;
  }
  ~BufferExport() {
    release();
  }
  BufferExport(const BufferExport&) = delete;
  BufferExport& operator=(const BufferExport&) = delete;
  BufferExport(BufferExport&& other) noexcept
      : view_{other.view_}, valid_{other.valid_} {
    other.valid_ = false;
  }
  BufferExport& operator=(BufferExport&& other) noexcept {
    if (this != &other) {
      release();
      view_ = other.view_;
      valid_ = other.valid_;
      other.valid_ = false;
    }
    return *this;
  }

  const Py_buffer& view() const {
    return view_;
  }
  std::string_view bytes() const {
    return {
        static_cast<const char*>(view_.buf), static_cast<size_t>(view_.len)};
  }
};

// The samples that `load_wav` returns. NumPy reads them through the buffer
// protocol, which is faster than reading the array interface dictionary.
class WAVArray {
  // The memory of a view of the input, or of `storage`.
  BufferExport memory_;
  // The float32 samples, when they are not written to `storage`.
  std::unique_ptr<char[]> samples_;
  // The `owner` of the array interface, if it is not computed.
  nb::object owner_;
  char* data_ = nullptr;
  bool read_only_ = true;
  SampleType type_{};
  Py_ssize_t shape_[2]{};
  Py_ssize_t strides_[2]{};

  WAVArray(
      char* data,
      bool read_only,
      SampleType type,
      size_t rows,
      size_t cols)
      : data_{data},
        read_only_{read_only},
        type_{type},
        shape_{static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols)},
        strides_{static_cast<Py_ssize_t>(cols) * type.itemsize, type.itemsize} {
  }

 public:
  static WAVArray view(BufferExport input, const WAVSamples& w) {
    WAVArray ret{
        const_cast<char*>(w.samples.data()),
        input.view().readonly != 0,
        get_native_type(w.header),
        w.num_frames,
        w.header.num_channels};
    ret.memory_ = std::move(input);
    return ret;
  }

  static WAVArray
  owned(std::unique_ptr<char[]> samples, size_t rows, size_t cols) {
    WAVArray ret{samples.get(), false, kFloat32, rows, cols};
    ret.samples_ = std::move(samples);
    return ret;
  }

  static WAVArray
  into(BufferExport storage, nb::handle owner, size_t rows, size_t cols) {
    WAVArray ret{
        static_cast<char*>(storage.view().buf), false, kFloat32, rows, cols};
    ret.memory_ = std::move(storage);
    ret.owner_ = nb::borrow(owner);
    return ret;
  }

  nb::dict array_interface(nb::handle self) const {
    nb::object owner = owner_;
    if (!owner.is_valid()) {
      // A new export, so that releasing it does not release the input.
      owner = samples_ ? nb::borrow(self)
                       : nb::steal(PyMemoryView_FromObject(memory_.view().obj));
      if (!owner.is_valid()) {
        throw nb::python_error();
      }
    }
    nb::dict ret;
    ret["version"] = 3;
    ret["shape"] = nb::make_tuple(shape_[0], shape_[1]);
    ret["typestr"] = nb::str{type_.typestr};
    ret["data"] =
        nb::make_tuple(reinterpret_cast<uintptr_t>(data_), read_only_);
    ret["owner"] = owner;
    return ret;
  }

  // The samples are C-contiguous. They are also Fortran-contiguous when at
  // most one dimension has more than one element.
  bool is_f_contiguous() const {
    return shape_[0] <= 1 || shape_[1] <= 1;
  }

  // Whether the buffer can be exported for the flags. If not, it sets
  // `BufferError`.
  bool check_flags(int flags) const {
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE && read_only_) {
      return buffer_error("The samples are read-only.");
    }
    if ((flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS &&
        !is_f_contiguous()) {
      return buffer_error("The samples are not Fortran-contiguous.");
    }
    if ((flags & PyBUF_ND) != PyBUF_ND &&
        (flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
      return buffer_error("The format cannot be given without the shape.");
    }
    return true;
  }

  static bool buffer_error(const char* message) {
    PyErr_SetString(PyExc_BufferError, message);
    return false;
  }

  int get_buffer(PyObject* self, Py_buffer* view, int flags) {
    view->obj = nullptr;
    if (!check_flags(flags)) {
      return -1;
    }
    const bool nd = (flags & PyBUF_ND) == PyBUF_ND;
    view->buf = data_;
    view->obj = self;
    Py_INCREF(self);
    view->len = shape_[0] * shape_[1] * type_.itemsize;
    view->readonly = read_only_ ? 1 : 0;
    view->itemsize = type_.itemsize;
    view->format = (flags & PyBUF_FORMAT) == PyBUF_FORMAT
        ? const_cast<char*>(type_.format)
        : nullptr;
    view->ndim = nd ? 2 : 1;
    view->shape = nd ? shape_ : nullptr;
    view->strides =
        (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? strides_ : nullptr;
    view->suboffsets = nullptr;
    view->internal = nullptr;
    return 0;
  }
};

int wav_array_get_buffer(PyObject* self, Py_buffer* view, int flags) {
  return nb::inst_ptr<WAVArray>(self)->get_buffer(self, view, flags);
}

const PyType_Slot wav_array_slots[] = {
    {Py_bf_getbuffer, reinterpret_cast<void*>(wav_array_get_buffer)},
    {0, nullptr}};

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

std::pair<size_t, size_t> get_float_shape(
    const WAVSamples& w,
    FloatLayout layout) {
  return layout == FloatLayout::planar
      ? std::pair<size_t, size_t>{w.header.num_channels, w.num_frames}
      : std::pair<size_t, size_t>{w.num_frames, w.header.num_channels};
}

WAVArray convert_samples(const WAVSamples& w, FloatLayout layout) {
  const size_t size = float_output_size(w.header, w.num_frames);
  if (size > static_cast<size_t>(PY_SSIZE_T_MAX)) {
    throw std::domain_error("The float output is too large");
  }
  std::unique_ptr<char[]> out;
  auto run = [&]() {
    out = std::make_unique_for_overwrite<char[]>(size);
    convert_to_float(w.header, w.samples, out.get(), layout);
  };
  if (size < kMinSizeToReleaseGIL) {
    run();
  } else {
    nb::gil_scoped_release _{};
    run();
  }
  const auto [rows, cols] = get_float_shape(w, layout);
  return WAVArray::owned(std::move(out), rows, cols);
}

bool overlaps(const char* a, size_t a_size, const char* b, size_t b_size) {
  const auto a_begin = reinterpret_cast<uintptr_t>(a);
  const auto b_begin = reinterpret_cast<uintptr_t>(b);
  return a_begin < b_begin + b_size && b_begin < a_begin + a_size;
}

WAVArray convert_samples_into(
    const WAVSamples& w,
    FloatLayout layout,
    std::string_view input,
    nb::handle storage) {
  const size_t size = float_output_size(w.header, w.num_frames);
  // Export a new memoryview of the storage, so that the caller can still
  // release `storage` itself (as `memoryview(storage)` in Python).
  BufferExport out;
  const auto pin = nb::steal(PyMemoryView_FromObject(storage.ptr()));
  if (!pin.is_valid() || !out.get(pin, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
    PyErr_Clear();
    throw std::domain_error(
        "storage must be a writable, C-contiguous memoryview "
        "that is not released.");
  }
  char* dst = static_cast<char*>(out.view().buf);
  const auto capacity = static_cast<size_t>(out.view().len);
  if (capacity < size) {
    throw std::domain_error(
        "storage is too small: the output needs " + std::to_string(size) +
        " bytes, but storage has " + std::to_string(capacity) + " bytes");
  }
  if (overlaps(dst, size, input.data(), input.size())) {
    throw std::domain_error("storage must not overlap the input data.");
  }
  convert(w, layout, dst, size);
  const auto [rows, cols] = get_float_shape(w, layout);
  return WAVArray::into(std::move(out), storage, rows, cols);
}

BufferExport export_input(nb::handle data) {
  // Export a new memoryview of a memoryview input, so that the caller can
  // still release its memoryview (as `memoryview(data)` in Python).
  auto src = nb::borrow(data);
  if (PyMemoryView_Check(data.ptr())) {
    src = nb::steal(PyMemoryView_FromObject(data.ptr()));
    if (!src.is_valid()) {
      throw nb::python_error();
    }
  }
  BufferExport ret;
  if (!ret.get(src, PyBUF_FULL_RO)) {
    throw nb::python_error();
  }
  const auto& v = ret.view();
  if (v.ndim != 1 || v.itemsize != 1 || !PyBuffer_IsContiguous(&v, 'C')) {
    throw nb::value_error(
        "Expected a one-dimensional, C-contiguous byte buffer.");
  }
  return ret;
}

WAVArray load_wav_impl(
    nb::handle data,
    std::optional<double> time_offset_seconds,
    std::optional<double> duration_seconds,
    const std::optional<std::string>& sample_fmt,
    nb::handle storage) {
  const auto layout = parse_sample_fmt(sample_fmt);
  if (!layout && storage.is_valid()) {
    throw std::domain_error(
        "storage needs sample_fmt. Without sample_fmt, the output is a view "
        "of the input, and nothing is written to storage.");
  }
  auto input = export_input(data);
  const auto bytes = input.bytes();
  // The parse reads only the headers of the chunks, so it holds the GIL. A GIL
  // hand-off between threads takes more time than the parse. Then the
  // conversion releases the GIL at most once.
  const auto w = extract_samples(
      bytes.data(), bytes.size(), time_offset_seconds, duration_seconds);
  if (!layout) {
    return WAVArray::view(std::move(input), w);
  }
  if (storage.is_valid()) {
    return convert_samples_into(w, *layout, bytes, storage);
  }
  return convert_samples(w, *layout);
}

// The parse is short, so it holds the GIL (see `load_wav_impl`).
WAVHeader parse_wav_impl(const char* p, size_t s) {
  return parse_wav_header(std::string_view{p, s});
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
  nb::class_<WAVArray>(
      m,
      "WAVArray",
      nb::type_slots(wav_array_slots),
      "Audio samples that :py:func:`load_wav` returns.\n\n"
      "The samples are exposed through the buffer protocol and the array\n"
      "interface protocol.")
      .def_prop_ro(
          "__array_interface__",
          [](nb::handle self) {
            return nb::inst_ptr<WAVArray>(self)->array_interface(self);
          },
          nb::sig("def __array_interface__(self) -> dict[str, typing.Any]"),
          "See https://numpy.org/doc/stable/reference/arrays.interface.html.");
  m.def(
      "load_wav",
      [](nb::handle data,
         std::optional<double> time_offset_seconds,
         std::optional<double> duration_seconds,
         const std::optional<std::string>& sample_fmt,
         const std::optional<nb::memoryview>& storage) -> WAVArray {
        return load_wav_impl(
            data,
            time_offset_seconds,
            duration_seconds,
            sample_fmt,
            storage ? nb::handle{*storage} : nb::handle{});
      },
      nb::arg("data"),
      nb::arg("time_offset_seconds") = nb::none(),
      nb::arg("duration_seconds") = nb::none(),
      nb::arg("sample_fmt") = nb::none(),
      nb::arg("storage") = nb::none(),
      "Extract audio samples from WAV data.\n\n"
      "Args:\n"
      "    data: Buffer containing binary WAV data\n"
      "    time_offset_seconds: Optional starting time in seconds (default: 0.0)\n"
      "    duration_seconds: Optional duration in seconds (default: until end)\n"
      "    sample_fmt: None for a view of the samples in their native dtype,\n"
      "        \"flt\" for float32 samples of shape (num_samples, num_channels),\n"
      "        or \"fltp\" for float32 samples of shape (num_channels, num_samples)\n"
      "    storage: Optional writable, C-contiguous memoryview to write the\n"
      "        float32 samples to, from its first byte. Needs sample_fmt.\n\n"
      "Returns:\n"
      "    WAVArray: The samples, with shape (num_samples, num_channels), or\n"
      "        (num_channels, num_samples) for \"fltp\". Without sample_fmt,\n"
      "        it is a view of the input, and it keeps the input exported.\n\n"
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
