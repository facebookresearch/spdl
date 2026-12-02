/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/storage.h>

#include <libspdl/core/generator.h>
#include <libspdl/core/packets.h>
#include <libspdl/core/types.h>

#include <memory>

#ifdef SPDL_USE_NVCODEC
#define _RET_ATTR
#else
// To workaround -Wmissing-noreturn when NVDEC is disabled
#define _RET_ATTR [[noreturn]]
#endif

namespace spdl::cuda {

namespace detail {
class NvDecDecoderCore;
}

/// Tuning parameters of NVDEC decoder sessions.
struct NvDecOptions {
  /// Number of decoded frames that can stay mapped while their copies are in
  /// flight (`CUVIDDECODECREATEINFO::ulNumOutputSurfaces`). Each one is an
  /// output surface allocated by the driver.
  unsigned int num_output_surfaces = 2;
  /// Number of frames the parser holds before it hands a frame for output
  /// (`CUVIDPARSERPARAMS::ulMaxDisplayDelay`). Larger values keep more frames
  /// queued on the decode engine.
  unsigned int max_display_delay = 2;
  /// Minimum `ulMaxWidth` / `ulMaxHeight` a decoder is created with. Streams
  /// up to this size (within the codec's hardware limit) reuse the decoder
  /// through `cuvidReconfigureDecoder`, which takes microseconds, instead of
  /// destroying and creating one, which takes hundreds of milliseconds. The
  /// driver allocates the decode surfaces at this size.
  unsigned int decoder_max_width = 1920;
  unsigned int decoder_max_height = 1088;
  /// Maximum number of decoders (one per codec, chroma format and bit depth)
  /// and parsers (one per codec) kept alive for reuse. When exceeded, the least
  /// recently used one is destroyed.
  unsigned int max_cached_decoders = 4;
};

/// Pixel format of the buffers returned by NVDEC decoding.
enum class NvDecOutputFormat {
  /// NV12, shape `[num_frames, height*1.5, width]`.
  NV12,
  /// Planar RGB (BT.709), shape `[num_frames, 3, height, width]`.
  RGB,
  /// Planar BGR (BT.709), shape `[num_frames, 3, height, width]`.
  BGR,
};

/// Generator type for yielding decoded frame batches.
using CUDABufferGenerator = spdl::core::Generator<CUDABuffer>;

/// NVDEC-based video decoder for hardware-accelerated video decoding.
///
/// This class provides two decoding modes:
///
/// 1. **Batch decoding** - Decode all packets at once:
/// @code
///   NvDecDecoder decoder;
///   decoder.init_decoder(cuda_config, codec, crop, width, height);
///   auto buffer = decoder.decode_packets(packets);
/// @endcode
///
/// 2. **Streaming decoding** - Process packets incrementally with batched
/// output:
/// @code
///   NvDecDecoder decoder;
///   decoder.init_decoder(cuda_config, codec, crop, width, height);
///   decoder.init_buffer(num_frames);  // Initialize frame buffer
///
///   for (auto packets : packet_stream) {
///     for (auto batch : decoder.streaming_decode_packets(packets)) {
///       // Process batch (CUDABuffer with num_frames)
///     }
///   }
///
///   // Flush and get remaining frames
///   for (auto batch : decoder.flush()) {
///     // Process final batches
///   }
/// @endcode
///
/// **Error Recovery**:
/// If an error occurs, call reset() before reinitializing:
/// @code
///   decoder.reset();
///   decoder.init_decoder(cuda_config, codec, ...);
/// @endcode
class NvDecDecoder {
#ifdef SPDL_USE_NVCODEC
  std::unique_ptr<detail::NvDecDecoderCore> core_;
#endif

 public:
  explicit NvDecDecoder(const NvDecOptions& options = {});
  NvDecDecoder(const NvDecDecoder&) = delete;
  NvDecDecoder& operator=(const NvDecDecoder&) = delete;
  // Deleting the move constructor for now.
  NvDecDecoder(NvDecDecoder&&) = delete;
  NvDecDecoder& operator=(NvDecDecoder&&) = delete;

  ~NvDecDecoder();

  _RET_ATTR void reset();

  // Initialize the decoder object for a new stream of
  // video packets
  _RET_ATTR void init_decoder(
      // device config
      const CUDAConfig& cuda_config,
      // Source codec information
      const spdl::core::VideoCodec& codec,
      // Post-decoding processing params
      CropArea crop,
      int width = -1,
      int height = -1);

  ////////////////////////////////////////////////////////////////////////////
  // One-off decoding
  ////////////////////////////////////////////////////////////////////////////

  // Decode all packets and return one buffer.
  // Allocates the buffer internally based on the number of packets in the
  // time window of the packets.
  // The buffer shape's first dimension reflects the actual frame count.
  // RGB/BGR frames are converted directly from the decoder's output, without
  // an intermediate NV12 buffer. The returned buffer is complete on return.
  _RET_ATTR CUDABuffer decode_packets(
      spdl::core::VideoPacketsPtr packets,
      NvDecOutputFormat format = NvDecOutputFormat::NV12);

  ////////////////////////////////////////////////////////////////////////////
  // Streaming decoding
  ////////////////////////////////////////////////////////////////////////////

  // Initialize frame buffer for streaming decode
  _RET_ATTR void init_buffer(size_t num_frames);

  // Streaming decode packets and yield batches.
  //
  // This method decodes packets and yields batches of frames as they become
  // ready. The frame buffer must be initialized with init_buffer() before
  // calling this.
  //
  // @param packets Video packets to decode.
  // @return Generator that yields CUDABuffer batches in NV12 format.
  _RET_ATTR CUDABufferGenerator
  streaming_decode_packets(spdl::core::VideoPacketsPtr packets);

  // Flush the decoder and yield remaining batches.
  //
  // Call this method at the end of video stream to flush the decoder
  // and retrieve any remaining buffered frames as batches.
  //
  // @return Generator that yields remaining CUDABuffer batches in NV12 format.
  _RET_ATTR CUDABufferGenerator flush();
};

} // namespace spdl::cuda

#undef _RET_ATTR
