# libspdl

A modern C++20 media codec library wrapping FFmpeg, with optional CUDA GPU
acceleration. It provides a composable pipeline for demuxing, decoding,
filtering, encoding, and muxing audio, video, and image data.

## Architecture

```
Source Data --> Adaptor --> DataInterface --> Demuxer --> Packets
                                                          |
                                                          v
                                            Decoder --> Frames --> CPUBuffer
                                                       ^  |            |
                                                       |  v            v
                                                    FilterGraph   CUDABuffer (GPU)
                                                       |
                                                       v
                                            Encoder --> Packets --> Muxer --> Output
```

The FilterGraph transforms Frames into Frames. It is commonly used as part of
the decode pipeline for video/image resize and color space conversion, or audio
sample rate and channel layout manipulation. It can also feed into the Encoder
for transcoding workflows.

### Pipeline stages

| Stage | Header | Description |
|-------|--------|-------------|
| Adaptor | `ffmpeg/adaptor.h` | Pluggable data sources (file, memory, custom) |
| Demuxer | `ffmpeg/demuxing.h` | Extracts compressed packets from containers |
| Packets | `core/packets.h` | Type-safe compressed packet containers |
| Decoder | `ffmpeg/decoder.h` | Converts packets to raw frames (CPU or NVDEC) |
| Frames | `ffmpeg/frames.h` | Decoded frame containers with media-specific accessors |
| FilterGraph | `ffmpeg/filter_graph.h` | FFmpeg filter chain processing |
| Encoder | `ffmpeg/encoder.h` | Compresses frames back to packets |
| Muxer | `ffmpeg/muxer.h` | Writes packets to output containers |
| Buffer | `core/buffer.h`, `cuda/buffer.h` | Contiguous N-D arrays (CPU or GPU) |

### Streaming support

The library uses C++20 coroutines (`core/generator.h`) for lazy evaluation.
`streaming_demux()` and `streaming_decode_packets()` yield results on demand
without buffering entire files in memory.

## Directory layout

```
libspdl/
  core/            libspdl_core: FFmpeg-independent types (packets, codecs,
                   buffers) and utilities, shared by all the libraries below.
    detail/        Internal implementation (not part of the public API)
  ffmpeg/          libspdl_ffmpeg: demuxing, decoding, filtering, encoding and
                   muxing with FFmpeg. Built once per FFmpeg version.
    detail/        RAII wrappers around FFmpeg C structs and other internals
    adaptor/       Data source abstraction
  cuda/            libspdl_cuda: GPU acceleration (CUDA, NVDEC, NVJPEG).
                   Depends on libspdl_core only, so it is built once.
    detail/        Internal CUDA implementation
    nvjpeg/        NVIDIA JPEG decoder
  tests/           Tests and test data generation
```

## Type system

All core types are templated on `MediaType` (Audio, Video, Image). C++20
`requires` clauses with the concepts in `core/types.h` restrict operations to
valid media types at compile time:

- `AudioMedia`: `get_sample_rate()`, `get_num_channels()`
- `VisualMedia` (Video or Image): `get_width()`, `get_height()`, `get_num_planes()`
- `TemporalMedia` (Audio or Video): `streaming_decode_packets()`, `flush()`
- `VideoMedia`: `slice()`, `set_buffer_size()`

`Encoder` and the muxer's stream functions are constrained to
`TemporalMedia` (Audio and Video); encoding a single image is handled through
the Video path.

## Design decisions

### Pimpl ownership

Public headers own forward-declared implementation types with
`std::unique_ptr`. Constructors and destructors are defined out of line in the
`.cpp` files where the implementation types are complete. This provides
automatic cleanup while keeping FFmpeg headers out of the public API and
downstream include paths.

### Optional parameters in public APIs

Functions like `demux_window()` and `make_demuxer()` take `std::optional`
parameters with defaults. This is intentional — the common case is clean
(e.g., `demuxer->demux_window<MediaType::Video>()`), and a builder/config
pattern would add complexity for little gain.

### CUDAConfig simplicity

`CUDAConfig` requires only `device_index`; `stream` and `allocator` have
sensible defaults. A convenience wrapper is unnecessary — the struct is already
minimal: `CUDAConfig{.device_index = 0}`.

### NVDEC per-frame synchronization

In `cuda/nvdec/detail/buffer.cpp`, `cuMemcpy2DAsync` is immediately followed by
`cuStreamSynchronize` on every frame. This is intentional: the source pointer
comes from `cuvidMapVideoFrame` and is unmapped by the caller as soon as `push()`
returns. The sync ensures the async copy completes before the mapped frame is
released. Batching would require deferring unmap, which is a significant
architectural change.

### CUDA context cache locking

`cuda/detail/utils.cpp` uses double-checked locking with `shared_mutex` for the
CUDA context cache. The pattern is correct: the write-lock path re-validates
before inserting, preventing duplicate entries.

## Quick start

```cpp
#include <libspdl/ffmpeg/demuxing.h>
#include <libspdl/ffmpeg/decoder.h>
#include <libspdl/ffmpeg/conversion.h>

using namespace spdl::core;

// Demux
auto demuxer = make_demuxer("input.mp4");
auto codec = demuxer->get_default_codec<MediaType::Video>();
auto packets = demuxer->demux_window<MediaType::Video>();

// Decode
Decoder<MediaType::Video> decoder(codec, std::nullopt, std::nullopt);
auto frames = decoder.decode_packets(std::move(packets));

// Convert to buffer
auto buffer = convert_frames(std::move(frames));
```

### With GPU acceleration

```cpp
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/transfer.h>

using namespace spdl::cuda;

CUDAConfig cuda_cfg{.device_index = 0};
auto gpu_buffer = transfer_buffer(buffer, cuda_cfg);
```
