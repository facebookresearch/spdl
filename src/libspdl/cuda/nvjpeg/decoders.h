/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/types.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spdl::cuda {

// Decodes JPEG images with nvJPEG on one CUDA device. Thread-safe.
//
// The object keeps a pool of decoder states. A decoder state has the batched
// nvJPEG state and its header parser, the single-image states, the decode
// buffer of the images that are resized, and CUDA events. Each call takes the
// most recently returned idle state, or creates one, and returns it at the
// end. So threads that come and go do not create states again.
//
// The library handles are process-wide. The output of each call is allocated
// with the allocator of the call's config, on the stream of the config.
class CudaJpegDecoders {
 public:
  struct Options {
    // "hardware", "gpu_hybrid", "single" or std::nullopt. std::nullopt
    // selects "hardware" if the device has hardware JPEG decoders, and
    // "single" (one `nvjpegDecode` call per image) if not.
    std::optional<std::string> backend;
    // The largest number of images in one batched nvJPEG call.
    size_t max_batch_size = 64;
    // The maximum number of decoder states. At the maximum, a call waits for
    // an idle state. std::nullopt means no maximum.
    std::optional<size_t> max_states;
    // The cap of the decode buffer of each state. A call that needs more
    // uses a temporary allocation. std::nullopt means no cap.
    std::optional<size_t> decode_buffer_bytes;
  };

  CudaJpegDecoders(int device_index, Options options);
  ~CudaJpegDecoders();

  CudaJpegDecoders(const CudaJpegDecoders&) = delete;
  CudaJpegDecoders& operator=(const CudaJpegDecoders&) = delete;
  CudaJpegDecoders(CudaJpegDecoders&&) = delete;
  CudaJpegDecoders& operator=(CudaJpegDecoders&&) = delete;

  // Resolve the backend. The first call does it if this is not called.
  void start();

  // Decode a batch of images into one buffer.
  //
  // If `scale_width` and `scale_height` are positive, the images are resized
  // to that size. If not, all the images must have the same size.
  //
  // The images that the batched decoder supports are decoded with batched
  // calls of at most `max_batch_size` images. The other images (for example,
  // progressive JPEG with the hardware backend) are decoded one by one.
  CUDABufferPtr decode(
      const std::vector<std::string_view>& data,
      const CUDAConfig& cuda_config,
      int scale_width,
      int scale_height,
      const std::string& pix_fmt,
      bool sync = true);

  // Decode one image.
  CUDABufferPtr decode_image(
      std::string_view data,
      const CUDAConfig& cuda_config,
      int scale_width,
      int scale_height,
      const std::string& pix_fmt,
      bool sync = true);

  // Free the decoder states. Later calls raise an error. If `wait`, wait for
  // the calls that run. If not, their states are freed when they complete.
  void shutdown(bool wait = true);
  bool is_shut_down() const;

  int device_index() const;
  // "hardware", "gpu_hybrid" or "single".
  std::string backend();
  bool has_hardware();
  size_t max_batch_size() const;
  // The number of decoder states that the pool holds now.
  size_t num_states() const;
  // The total bytes of the decode buffers that the pool holds now.
  size_t decode_buffer_bytes() const;

  // True in a forked child process of the process that created the object.
  bool is_foreign_process() const;

 private:
  class Pool;
  void check_process() const;

  int device_index_;
  Options options_;
  int process_id_;
  std::unique_ptr<Pool> pool_;
};

// The decoders of the device and the backend that SPDL functions share. They
// are created at the first call, and are not freed before the process exits.
CudaJpegDecoders& shared_cuda_jpeg_decoders(
    int device_index,
    const std::optional<std::string>& backend = std::nullopt);

} // namespace spdl::cuda
