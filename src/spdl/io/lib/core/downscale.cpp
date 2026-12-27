/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/buffer.h>
#include <libspdl/core/downscale.h>

#include "spdl/io/lib/fused/external.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace nb = nanobind;

namespace spdl::core::ext {
namespace {
using src_array = nb::ndarray<const uint8_t, nb::device::cpu>;
using dst_array = nb::ndarray<nb::numpy, uint8_t>;

std::string shape_str(const std::vector<size_t>& shape) {
  std::string s = "(";
  for (size_t d = 0; d < shape.size(); ++d) {
    s += (d ? ", " : "") + std::to_string(shape[d]);
  }
  return s + (shape.size() == 1 ? ",)" : ")");
}

// An input as `[N, H, W, C]`, with its strides in bytes.
struct Input {
  const uint8_t* data;
  size_t ndim;
  std::array<size_t, 4> shape;
  std::array<int64_t, 4> strides;
};

Input to_input(
    const uint8_t* data,
    const std::vector<size_t>& shape,
    const std::vector<int64_t>& strides) {
  Input in{.data = data, .ndim = shape.size(), .shape = {}, .strides = {}};
  switch (shape.size()) {
    case 2: // [H, W]
      in.shape = {1, shape[0], shape[1], 1};
      in.strides = {0, strides[0], strides[1], 1};
      break;
    case 3: // [H, W, C]
      in.shape = {1, shape[0], shape[1], shape[2]};
      in.strides = {0, strides[0], strides[1], strides[2]};
      break;
    case 4: // [N, H, W, C]
      in.shape = {shape[0], shape[1], shape[2], shape[3]};
      in.strides = {strides[0], strides[1], strides[2], strides[3]};
      break;
    default:
      throw std::invalid_argument(
          "The image must be [H, W], [H, W, C] or [N, H, W, C]. Found: " +
          shape_str(shape) + ".");
  }
  const size_t c = in.shape[3];
  if (c != 1 && c != 3 && c != 4) {
    throw std::invalid_argument(
        "The number of channels must be 1, 3 or 4. Found: " +
        std::to_string(c) + " (shape: " + shape_str(shape) + ").");
  }
  return in;
}

Input to_input(const src_array& a) {
  std::vector<size_t> shape(a.ndim());
  std::vector<int64_t> strides(a.ndim());
  for (size_t d = 0; d < a.ndim(); ++d) {
    shape[d] = a.shape(d);
    strides[d] = a.stride(d);
  }
  return to_input(a.data(), shape, strides);
}

// A contiguous CPU buffer of the fused program, for example the output of
// `load_image`.
Input to_input(const CPUBuffer& buffer) {
  if (buffer.depth != 1 || buffer.elem_class != ElemClass::UInt) {
    throw std::invalid_argument("The data type must be uint8.");
  }
  const auto& shape = buffer.shape;
  std::vector<int64_t> strides(shape.size());
  int64_t stride = 1;
  for (size_t d = shape.size(); d-- > 0;) {
    strides[d] = stride;
    stride *= static_cast<int64_t>(shape[d]);
  }
  return to_input(static_cast<const uint8_t*>(buffer.data()), shape, strides);
}

void check_size(const Input& in, int factor_height, int factor_width) {
  if (factor_height < 1 || factor_width < 1) {
    return; // `downscale_area_batch` reports it.
  }
  const size_t h = in.shape[1], w = in.shape[2];
  const auto fh = static_cast<size_t>(factor_height);
  const auto fw = static_cast<size_t>(factor_width);
  if (h % fh || w % fw) {
    throw std::invalid_argument(
        "The image size (" + std::to_string(h) + " x " + std::to_string(w) +
        ") must be a multiple of the factors (" + std::to_string(fh) + " x " +
        std::to_string(fw) +
        "). To drop the last rows and columns, slice the image first: "
        "`data[" +
        (in.ndim == 4 ? ":, " : "") + ":" + std::to_string(h - h % fh) +
        ", :" + std::to_string(w - w % fw) + "]`.");
  }
}

// The pixels of each row must be contiguous for the kernel.
bool rows_contiguous(const Input& in) {
  const auto w = static_cast<int64_t>(in.shape[2]);
  const auto c = static_cast<int64_t>(in.shape[3]);
  // Rows that overlap, for example of a broadcast array, are copied.
  return in.strides[0] >= 0 && (in.shape[1] <= 1 || in.strides[1] >= w * c) &&
      in.strides[2] == c && (c == 1 || in.strides[3] == 1);
}

// A copy of an input with contiguous `[N, H, W, C]` samples.
std::vector<uint8_t> copy_contiguous(const Input& in) {
  const auto [n, h, w, c] = in.shape;
  std::vector<uint8_t> out(n * h * w * c);
  uint8_t* o = out.data();
  for (size_t i = 0; i < n; ++i) {
    for (size_t y = 0; y < h; ++y) {
      for (size_t x = 0; x < w; ++x) {
        const uint8_t* p = in.data + static_cast<int64_t>(i) * in.strides[0] +
            static_cast<int64_t>(y) * in.strides[1] +
            static_cast<int64_t>(x) * in.strides[2];
        for (size_t k = 0; k < c; ++k) {
          *o++ = p[static_cast<int64_t>(k) * in.strides[3]];
        }
      }
    }
  }
  return out;
}

// The work for one input, prepared with the GIL held.
struct Task {
  Input in;
  std::vector<size_t> out_shape;
  size_t out_size;
  std::unique_ptr<uint8_t[]> out;
  std::vector<uint8_t> copy;
};

Task make_task(Input in, int factor_height, int factor_width) {
  Task t{.in = in, .out_shape = {}, .out_size = 0, .out = nullptr, .copy = {}};
  check_size(t.in, factor_height, factor_width);
  const size_t fh = factor_height > 0 ? factor_height : 1;
  const size_t fw = factor_width > 0 ? factor_width : 1;
  const auto [n, h, w, c] = t.in.shape;
  switch (t.in.ndim) {
    case 2:
      t.out_shape = {h / fh, w / fw};
      break;
    case 3:
      t.out_shape = {h / fh, w / fw, c};
      break;
    default:
      t.out_shape = {n, h / fh, w / fw, c};
  }
  t.out_size = n * (h / fh) * (w / fw) * c;
  t.out.reset(new uint8_t[t.out_size > 0 ? t.out_size : 1]);
  return t;
}

// Downscales all the tasks. Called without the GIL.
void run_tasks(
    std::vector<Task>& tasks,
    int factor_height,
    int factor_width,
    int num_threads) {
  size_t num_frames = 0;
  for (const auto& t : tasks) {
    num_frames += t.in.shape[0];
  }
  std::vector<DownscaleJob> jobs;
  jobs.reserve(num_frames);
  for (auto& t : tasks) {
    if (!rows_contiguous(t.in)) {
      t.copy = copy_contiguous(t.in);
      const auto [n, h, w, c] = t.in.shape;
      t.in.data = t.copy.data();
      t.in.strides = {
          static_cast<int64_t>(h * w * c),
          static_cast<int64_t>(w * c),
          static_cast<int64_t>(c),
          1};
    }
    const auto [n, h, w, c] = t.in.shape;
    const size_t out_frame = factor_height > 0 && factor_width > 0
        ? (h / factor_height) * (w / factor_width) * c
        : 0;
    for (size_t i = 0; i < n; ++i) {
      jobs.push_back(
          {.src =
               {.data = t.in.data + static_cast<int64_t>(i) * t.in.strides[0],
                .height = h,
                .width = w,
                .channels = c,
                .row_stride = static_cast<size_t>(t.in.strides[1])},
           .dst = t.out.get() + i * out_frame});
    }
  }
  downscale_area_batch(jobs, factor_height, factor_width, num_threads);
}

// The capsule owns the output once it exists, so no exception leaks it.
nb::object to_array(Task& t) {
  uint8_t* data = t.out.get();
  nb::capsule owner(
      data, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
  static_cast<void>(t.out.release());
  return nb::cast(
      dst_array(data, t.out_shape.size(), t.out_shape.data(), owner));
}

void check_factors(int factor_height, int factor_width) {
  if (factor_height < 1 || factor_height > 255 || factor_width < 1 ||
      factor_width > 255) {
    throw std::invalid_argument(
        "The factors must be from 1 to 255. Found: " +
        std::to_string(factor_height) + " x " + std::to_string(factor_width) +
        ".");
  }
}

// Checked when the call is recorded, as the factors are.
void check_num_threads(int num_threads) {
  if (num_threads < 1) {
    throw std::invalid_argument(
        "The number of threads must be positive. Found: " +
        std::to_string(num_threads) + ".");
  }
}

std::vector<nb::object> downscale(
    const std::vector<src_array>& srcs,
    int factor_height,
    int factor_width,
    int num_threads) {
  check_factors(factor_height, factor_width);
  std::vector<Task> tasks;
  tasks.reserve(srcs.size());
  for (const auto& a : srcs) {
    tasks.push_back(make_task(to_input(a), factor_height, factor_width));
  }
  {
    nb::gil_scoped_release release;
    run_tasks(tasks, factor_height, factor_width, num_threads);
  }
  std::vector<nb::object> ret;
  ret.reserve(tasks.size());
  for (auto& t : tasks) {
    ret.push_back(to_array(t));
  }
  return ret;
}
////////////////////////////////////////////////////////////////////////////////
// The operation of fused programs (`spdl.io.fuse`)
////////////////////////////////////////////////////////////////////////////////

// The output of the operation, which becomes a NumPy array in Python.
struct DownscaledImage : fused::ExternalValue {
  Task task;

  explicit DownscaledImage(Task t) : task{std::move(t)} {}

  nb::object to_python() override {
    return to_array(task);
  }
};

// Downscales a CPU buffer of the program (for example, the output of
// `load_image`), without the GIL.
struct DownscaleOp : fused::ExternalOp {
  int factor_height;
  int factor_width;
  int num_threads;

  DownscaleOp(int fh, int fw, int nt)
      : factor_height{fh}, factor_width{fw}, num_threads{nt} {}

  fused::ExternalValuePtr run(
      const std::vector<fused::ExternalInput>& inputs) const override {
    const auto* buffer = inputs.size() == 1
        ? std::get_if<CPUBufferPtr*>(inputs.data())
        : nullptr;
    if (!buffer) {
      throw std::invalid_argument(
          "`downscale_area` takes one CPU buffer, such as the output of "
          "`load_image`.");
    }
    std::vector<Task> tasks;
    tasks.push_back(
        make_task(to_input(***buffer), factor_height, factor_width));
    run_tasks(tasks, factor_height, factor_width, num_threads);
    return std::make_shared<DownscaledImage>(std::move(tasks[0]));
  }
};

} // namespace

void register_downscale(nb::module_& m) {
  m.def(
      "_downscale_area",
      [](const src_array& src,
         int factor_height,
         int factor_width,
         int num_threads) {
        return downscale({src}, factor_height, factor_width, num_threads)[0];
      },
      nb::arg("src").noconvert(),
      nb::arg("factor_height"),
      nb::arg("factor_width"),
      nb::arg("num_threads"),
      "Downscale a uint8 `[H, W]`, `[H, W, C]` or `[N, H, W, C]` array with "
      "an area filter. See `spdl.io.downscale_area`.");
  m.def(
      "_downscale_area_list",
      &downscale,
      nb::arg("srcs").noconvert(),
      nb::arg("factor_height"),
      nb::arg("factor_width"),
      nb::arg("num_threads"),
      "Downscale a list of uint8 arrays with an area filter. See "
      "`spdl.io.downscale_area`.");
  m.def(
      "_fused_downscale_area",
      // Typed as `object`, as the CUDA operations are, so that the stubs do not
      // depend on the Python version (the capsule type has no common name).
      [](int factor_height, int factor_width, int num_threads) -> nb::object {
        check_factors(factor_height, factor_width);
        check_num_threads(num_threads);
        return fused::to_capsule(
            std::make_shared<DownscaleOp>(
                factor_height, factor_width, num_threads));
      },
      nb::arg("factor_height"),
      nb::arg("factor_width"),
      nb::arg("num_threads"),
      "The operation of `spdl.io.downscale_area` for fused programs.");
}
} // namespace spdl::core::ext
