/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_cuda_extensions.h"

#include <libspdl/core/buffer.h>
#include <libspdl/cuda/buffer.h>

#include "libspdl/core/detail/format.h"
#include "spdl/io/lib/async_decoders/metadata.h"

#include <memory>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#if defined(__clang__) && !defined(SPDL_USE_CUDA)
// Without CUDA, some of these functions only raise an error. Newer Clang
// reports such functions as candidates for `[[noreturn]]`.
#pragma clang diagnostic ignored "-Wmissing-noreturn"
#endif

namespace nb = nanobind;

// Workaround for -Werror,-Wunused-variable in case SPDL_USE_CUDA
// is not defined. It hides the variable name.
#ifdef SPDL_USE_CUDA
#define _(var_name) var_name
#else
#define _(var_name)
#endif

namespace spdl::cuda {
using namespace spdl::core;
#ifdef SPDL_USE_CUDA
namespace {
////////////////////////////////////////////////////////////////////////////////
// Array interface supplements
////////////////////////////////////////////////////////////////////////////////
std::string get_typestr(const ElemClass elem_class, size_t depth) {
  const auto key = [&]() {
    switch (elem_class) {
      case ElemClass::UInt:
        return "u";
      case ElemClass::Int:
        return "i";
      case ElemClass::Float:
        return "f";
      default:
        throw std::runtime_error(
            core::detail::format("Unsupported class {}.", int(elem_class)));
    }
  }();
  return core::detail::format("|{}{}", key, depth);
}

nb::dict get_cuda_array_interface(CUDABuffer& b) {
  auto typestr = get_typestr(b.elem_class, b.depth);
  nb::dict ret;
  ret["version"] = 2;
  ret["shape"] = nb::tuple(nb::cast(b.shape));
  ret["typestr"] = typestr;
  ret["data"] = std::tuple<size_t, bool>{(uintptr_t)b.data(), false};
  ret["strides"] = nb::none();
  ret["stream"] = b.get_cuda_stream();
  return ret;
}

////////////////////////////////////////////////////////////////////////////////
// DLPack
////////////////////////////////////////////////////////////////////////////////
// The ABI-stable structures of the DLPack protocol (unversioned capsule).
// https://dmlc.github.io/dlpack/latest/c_api.html
struct DLDevice {
  int32_t device_type;
  int32_t device_id;
};

struct DLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
};

struct DLTensor {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
};

struct DLManagedTensor {
  DLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(DLManagedTensor*);
};

constexpr int32_t kDLCUDA = 2;

// Keeps the storage alive while the consumer uses the memory.
struct DLPackContext {
  CUDAStoragePtr storage;
  std::vector<int64_t> shape;
  DLManagedTensor tensor{};
};

uint8_t get_dl_type_code(ElemClass elem_class) {
  switch (elem_class) {
    case ElemClass::Int:
      return 0;
    case ElemClass::UInt:
      return 1;
    case ElemClass::Float:
      return 2;
    default:
      throw std::runtime_error(
          core::detail::format("Unsupported class {}.", int(elem_class)));
  }
}

void delete_dl_tensor(DLManagedTensor* tensor) {
  delete static_cast<DLPackContext*>(tensor->manager_ctx);
}

void delete_dl_capsule(PyObject* capsule) noexcept {
  // A consumer renames the capsule to "used_dltensor" when it takes over.
  if (!PyCapsule_IsValid(capsule, "dltensor")) {
    return;
  }
  auto* tensor =
      static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
  tensor->deleter(tensor);
}

// Map a stream value of the DLPack protocol to a CUDA stream handle.
// `None` means the legacy default stream; -1 means no synchronization.
std::optional<uintptr_t> to_consumer_stream(const nb::object& stream) {
  if (stream.is_none()) {
    return 0x1;
  }
  auto value = nb::cast<int64_t>(stream);
  if (value == -1) {
    return std::nullopt;
  }
  if (value == 0) {
    throw std::invalid_argument(
        "stream=0 is ambiguous in the DLPack protocol. "
        "Pass 1 for the legacy default stream or 2 for the per-thread one.");
  }
  return (uintptr_t)value;
}

// The DLPack protocol asks a producer to raise BufferError for requests it
// cannot honor.
[[noreturn]] void raise_buffer_error(const char* msg) {
  PyErr_SetString(PyExc_BufferError, msg);
  throw nb::python_error();
}

void check_dlpack_request(
    const CUDABuffer& b,
    const nb::object& dl_device,
    const nb::object& copy) {
  if (!copy.is_none() && nb::cast<bool>(copy)) {
    raise_buffer_error("CUDABuffer cannot be exported as a copy.");
  }
  if (!dl_device.is_none()) {
    auto [type, id] = nb::cast<std::tuple<int, int>>(dl_device);
    if (type != kDLCUDA || id != b.device_index) {
      raise_buffer_error(
          "CUDABuffer can be exported only to the CUDA device it is on.");
    }
  }
}

nb::object to_dlpack(
    CUDABuffer& b,
    const nb::object& stream,
    const nb::object& dl_device,
    const nb::object& copy) {
  check_dlpack_request(b, dl_device, copy);
  if (auto consumer = to_consumer_stream(stream)) {
    nb::gil_scoped_release release;
    b.wait_ready(*consumer);
  }
  auto ctx = std::make_unique<DLPackContext>();
  ctx->storage = b.storage;
  ctx->shape.assign(b.shape.begin(), b.shape.end());
  ctx->tensor = DLManagedTensor{
      .dl_tensor =
          DLTensor{
              .data = b.data(),
              .device = DLDevice{kDLCUDA, b.device_index},
              .ndim = (int32_t)ctx->shape.size(),
              .dtype =
                  DLDataType{
                      get_dl_type_code(b.elem_class),
                      (uint8_t)(b.depth * 8),
                      1},
              .shape = ctx->shape.data(),
              .strides = nullptr,
              .byte_offset = 0,
          },
      .manager_ctx = ctx.get(),
      .deleter = delete_dl_tensor,
  };
  auto* capsule = PyCapsule_New(&ctx->tensor, "dltensor", delete_dl_capsule);
  if (!capsule) {
    throw nb::python_error();
  }
  (void)ctx.release();
  return nb::steal(capsule);
}
} // namespace
#endif

void register_buffers(nb::module_& m) {
  nb::class_<CUDABuffer>(
      m,
      "CUDABuffer",
      "CUDABuffer implements CUDA array interface.\n\n"
      "To be passed to casting functions like :py:func:`~spdl.io.to_torch` and\n"
      ":py:func:`~spdl.io.to_numba`.")
      .def_prop_ro(
          "__cuda_array_interface__",
          [](CUDABuffer& _(self)) -> nb::dict {
#ifndef SPDL_USE_CUDA
            throw std::runtime_error("SPDL is not compiled with CUDA support.");
#else
            return get_cuda_array_interface(self);
#endif
          },
          "See https://numba.pydata.org/numba-doc/latest/cuda/cuda_array_interface.html.")
      .def(
          "__dlpack__",
          [](CUDABuffer& _(self),
             const nb::object& _(stream),
             const nb::object&,
             const nb::object& _(dl_device),
             const nb::object& _(copy)) -> nb::object {
#ifndef SPDL_USE_CUDA
            throw std::runtime_error("SPDL is not compiled with CUDA support.");
#else
            return to_dlpack(self, stream, dl_device, copy);
#endif
          },
          nb::kw_only(),
          nb::arg("stream") = nb::none(),
          nb::arg("max_version") = nb::none(),
          nb::arg("dl_device") = nb::none(),
          nb::arg("copy") = nb::none(),
          R"(Export the buffer through the DLPack protocol.

Before returning, the consumer's ``stream`` is made to wait (on the device)
until the buffer is ready, so no host synchronization is needed.

Buffers written by worker threads (such as bulk-decoded clips) carry
an event that marks them ready, so any thread can consume them. Other buffers
are ordered against the stream they were written on, as seen from the calling
thread (as with ``__cuda_array_interface__``): a buffer written on the
per-thread default stream must be consumed on the thread that wrote it.

Args:
    stream: The consumer's CUDA stream. ``None`` means the legacy default
        stream, ``1`` the legacy default stream, ``2`` the per-thread default
        stream, and ``-1`` no synchronization.
    max_version: Ignored. An unversioned DLPack capsule is returned.
    dl_device: ``None`` or ``(2, device_index)`` (the buffer's CUDA device).
    copy: ``None`` or ``False``. The memory is never copied.

Returns:
    A ``dltensor`` capsule.

Raises:
    BufferError: ``copy=True``, or ``dl_device`` is another device.

.. versionadded:: 0.9.0
)")
      .def(
          "__dlpack_device__",
          [](CUDABuffer& _(self)) -> std::tuple<int, int> {
#ifndef SPDL_USE_CUDA
            throw std::runtime_error("SPDL is not compiled with CUDA support.");
#else
            return {kDLCUDA, self.device_index};
#endif
          },
          R"(Return the DLPack device type (CUDA) and the device index.

.. versionadded:: 0.9.0
)")
      .def(
          "synchronize",
          [](CUDABuffer& _(self)) {
#ifndef SPDL_USE_CUDA
            throw std::runtime_error("SPDL is not compiled with CUDA support.");
#else
            self.synchronize();
#endif
          },
          nb::call_guard<nb::gil_scoped_release>(),
          R"(Block the calling thread until the buffer is ready.

For a buffer without a ready event, this synchronizes the stream it was
written on, as seen from the calling thread.

The calling thread sleeps while it waits, so it does not keep a CPU core
busy.

.. versionadded:: 0.9.0

.. versionchanged:: 0.11.0

   The calling thread sleeps while it waits, instead of spinning.
)")
      .def_prop_ro(
          "metadata",
          async_decoders::metadata_getter<CUDABuffer>(),
          async_decoders::metadata_signature(),
          R"(Metadata of the frames (:py:class:`FramesMetadata`), or ``None``
if the producer provides none. Buffers from :py:class:`CudaVideoDecoders`,
:py:class:`NvDecDecoder` and :py:func:`decode_packets_nvdec` carry the
presentation timestamp of each frame.

.. versionadded:: 0.10.0
)")
      .def_prop_ro(
          "device_index",
          [](CUDABuffer& _(self)) -> int {
#ifndef SPDL_USE_CUDA
            throw std::runtime_error("SPDL is not compiled with CUDA support.");
#else
            return self.device_index;
#endif
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The device index.");
}
} // namespace spdl::cuda
