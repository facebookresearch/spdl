NVDEC Video Decoding in Detail
==============================

SPDL supports hardware-accelerated video decoding using NVIDIA's NVDEC (NVIDIA Video Decoder).
Hardware-accelerated decoding can significantly speed up video processing workflows, especially when the decoded frames
are used for GPU-based operations like deep learning inference.

For most data pipelines, :py:class:`~spdl.io.CudaVideoDecoders` is enough, and
:doc:`gpu_decoding` shows how to use it. This page is for the cases where you
need more control. It explains NVDEC in detail: the formats that it decodes,
the conversion of its output to RGB, resize and crop, the NV12 output format,
memory and streams, and the older functions that decode one clip or one
stream at a time.

Overview
--------

Hardware-accelerated video decoding with NVDEC offers several advantages:

- **Hardware acceleration**: Offloads decoding from CPU to dedicated video decoder hardware
- **Zero-copy operations**: Decoded frames stay in GPU memory, avoiding CPU-GPU transfers
- **Built-in preprocessing**: Hardware-accelerated resize and crop operations with zero overhead
- **Direct CUDA buffer output**: Returns :py:class:`~spdl.io.CUDABuffer` directly, no conversion needed

**Key differences from CPU decoding:**

+---------------------------+--------------------------------+--------------------------------+
| Feature                   | CPU Decoding                   | Hardware Decoding (NVDEC)      |
+===========================+================================+================================+
| Output                    | :py:class:`~spdl.io.CPUBuffer` | :py:class:`~spdl.io.CUDABuffer`|
+---------------------------+--------------------------------+--------------------------------+
| FFmpeg filters            | ✓ Supported                    | ✗ Not supported                |
+---------------------------+--------------------------------+--------------------------------+
| Resize/Crop               | Via FFmpeg filters             | Hardware-accelerated (zero     |
|                           |                                | overhead)                      |
+---------------------------+--------------------------------+--------------------------------+
| Buffer conversion         | Required                       | Not required (direct output)   |
+---------------------------+--------------------------------+--------------------------------+
| Bitstream filtering       | Optional                       | **Required** for H.264/HEVC    |
+---------------------------+--------------------------------+--------------------------------+

Basic Usage
-----------

The simplest way to use hardware-accelerated decoding is with :py:func:`~spdl.io.decode_packets_nvdec`:

.. code-block:: python

   import spdl.io

   # Demux video packets
   packets = spdl.io.demux_video("video.mp4")

   # Decode using hardware acceleration
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0)
   )

   # Convert to PyTorch CUDA tensor (zero-copy)
   tensor = spdl.io.to_torch(buffer)
   # tensor is on GPU: tensor.device == torch.device('cuda:0')

.. _cuda-decoders-vs-nvdec-decoder:

CudaVideoDecoders or NvDecDecoder?
----------------------------------

:py:class:`~spdl.io.NvDecDecoder`, :py:func:`~spdl.io.decode_packets_nvdec` and
:py:func:`~spdl.io.streaming_load_video_nvdec` decode with a :py:class:`~spdl.io.CudaVideoDecoders` of the
GPU that they share, created with the default options on first use.
They keep their interfaces: a call decodes one clip (or one chunk of a stream) and returns buffers
allocated with the allocator of the given CUDA config, complete on return.
Use :py:class:`~spdl.io.CudaVideoDecoders` directly to decode many clips:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * -
     - ``NvDecDecoder`` and the ``*_nvdec`` functions
     - ``CudaVideoDecoders``
   * - Decoders
     - The shared ``CudaVideoDecoders`` of the GPU, with the default options
     - Your own object, with your number of lanes, size buckets and memory cap
   * - Concurrency
     - The call waits for its clip; one Python thread per clip in flight
     - Futures, so one thread can keep many clips in flight
   * - Output buffer
     - Copied into a buffer of the given CUDA config, complete on return
     - Allocated at submission with the allocator of the ``CudaVideoDecoders``, ordered on its stream
   * - Fixed-size batches of a stream
     - Supported (``streaming_load_video_nvdec``, ``NvDecDecoder.init_buffer``)
     - Not supported

The design behind these characteristics is described in :doc:`../notes/gpu_video_decoding`.

.. _nvdec-chroma-formats:

Supported Chroma Formats
------------------------

NVDEC decodes the codecs, chroma formats and bit depths that the GPU supports (see
`NVIDIA's decoder support matrix <https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new>`_).
SPDL outputs the decoded frames of these streams:

- 4:2:0 at 8, 10 and 12 bits, and monochrome.
- 4:4:4 at 8, 10 and 12 bits (for example HEVC Format Range Extensions). The frames keep the full chroma
  in RGB and BGR output. NV12 output takes the mean of each 2x2 block of chroma samples.

Streams that the GPU does not decode, or does not output in these formats, raise
:py:class:`~spdl.io.NvDecUnsupportedStreamError`, and
:py:meth:`~spdl.io.CudaVideoDecoders.supports` returns ``False`` for them, so that they
can be decoded on the CPU instead. Current GPUs (for example A100, H100 and GB300) do not decode H.264 4:4:4.

Like NV12, the output of 4:4:4 streams has an even size: an odd width or height is cropped by one column
or row (see ``odd_size``).

.. note::

   Before version 0.10.0, 4:4:4 streams raised :py:class:`~spdl.io.NvDecUnsupportedStreamError`.

.. _nvdec-color-conversion:

Color Conversion
----------------

The decoder outputs YUV frames (NV12). With ``pix_fmt="rgb"`` or ``"bgr"``, SPDL converts them to RGB on
the GPU. The conversion needs the color matrix that the video was encoded with (BT.601, BT.709 or
BT.2020) and the range of its samples (limited, 16-235, or full, 0-255).

By default (``color_matrix="auto"`` and ``color_range="auto"``), the conversion follows the tags of the
video: those of the container, else those of the bitstream.
A video without tags is converted as BT.601 limited range, like FFmpeg does, so the GPU output matches
SPDL's CPU decoding of the same file.
To override the tags, pass the matrix or the range:

.. code-block:: python

   buffer = decoders.decode(packets, pix_fmt="rgb", color_matrix="bt709", color_range="limited")

:py:func:`~spdl.io.nv12_to_rgb` converts NV12 buffers, which carry no tags, so it takes the matrix and the
range as arguments, BT.709 limited range by default.

Only the matrix and the range are applied. HDR transfer functions (PQ, HLG) are not applied, and there is
no tone mapping.

10-bit 4:2:0 videos (for example HEVC Main 10) are decoded into 10-bit frames (P016), and the conversion
uses the 10-bit samples. The chroma is interpolated as in SPDL's CPU decoding: each row takes a bicubic
interpolation of the chroma rows, and a chroma sample applies to its two pixels of a row. So the GPU output
is the same as the CPU output. Videos of other bit depths, and NV12 buffers converted with
:py:func:`~spdl.io.nv12_to_rgb`, use 8-bit samples, and each chroma sample applies to its 2x2 pixels, as in
SPDL's CPU decoding of 8-bit video.

.. note::

   Before version 0.10.0, the GPU conversion always used BT.709 limited range, with chroma scaled slightly
   too much. The RGB output of BT.601, untagged and full-range videos changed, and that of BT.709 videos
   changed slightly in saturated colors.

   Before version 0.10.0, the GPU converted 10-bit video from 8-bit samples (NVDEC's conversion), and
   copied each chroma sample to its 2x2 pixels. The RGB output of 10-bit video changed at chroma edges, by up
   to about 90 levels.

.. _nvdec-resize-crop:

Hardware-Accelerated Resize and Crop
-------------------------------------

NVDEC provides hardware-accelerated resize and crop operations with **zero overhead**.
These operations happen during decoding and don't require additional processing time.

Resizing
~~~~~~~~

Resize video to a specific resolution:

.. code-block:: python

   import spdl.io

   packets = spdl.io.demux_video("video.mp4")

   # Decode and resize to 256x256
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0),
       scale_width=256,
       scale_height=256
   )

   tensor = spdl.io.to_torch(buffer)
   # tensor.shape: (num_frames, 3, 256, 256)

**Important constraints:**

- Width and height must be **even numbers** (divisible by 2)
- Negative values are not allowed
- Aspect ratio is not preserved automatically (image will be stretched)

Cropping
~~~~~~~~

Crop video by specifying pixels to remove from each edge:

.. code-block:: python

   import spdl.io

   packets = spdl.io.demux_video("video.mp4")  # Original: 1920x1080

   # Crop 100 pixels from left, 200 from right, 50 from top, 50 from bottom
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0),
       crop_left=100,
       crop_right=200,
       crop_top=50,
       crop_bottom=50
   )

   tensor = spdl.io.to_torch(buffer)
   # Output size: (1920 - 100 - 200) x (1080 - 50 - 50) = 1620 x 980
   # tensor.shape: (num_frames, 3, 980, 1620)

**Crop parameters:**

- ``crop_left``: Pixels to remove from the left edge
- ``crop_right``: Pixels to remove from the right edge
- ``crop_top``: Pixels to remove from the top edge
- ``crop_bottom``: Pixels to remove from the bottom edge
- All values must be non-negative

Combining Crop and Resize
~~~~~~~~~~~~~~~~~~~~~~~~~~

Crop and resize can be combined for efficient preprocessing:

.. code-block:: python

   import spdl.io

   packets = spdl.io.demux_video("video.mp4")  # Original: 1920x1080

   # First crop to 1620x980, then resize to 224x224
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0),
       crop_left=100,
       crop_right=200,
       crop_top=50,
       crop_bottom=50,
       scale_width=224,
       scale_height=224
   )

   tensor = spdl.io.to_torch(buffer)
   # tensor.shape: (num_frames, 3, 224, 224)

The same options are available per clip with :py:class:`CudaVideoDecoders`:

.. code-block:: python

   buffer = decoders.decode(
       packets,
       pix_fmt="rgb",
       crop_left=100,
       crop_right=200,
       crop_top=50,
       crop_bottom=50,
       scale_width=224,
       scale_height=224,
   )

**Processing order**: Crop is applied first, then resize.

Pixel Format Conversion
------------------------

NVDEC outputs video in NV12 format by default, but can convert to RGB during decoding:

Default Output (NV12)
~~~~~~~~~~~~~~~~~~~~~

By default, NVDEC outputs NV12 format (YUV 4:2:0 with interleaved UV plane).
:py:meth:`CudaVideoDecoders.decode <spdl.io.CudaVideoDecoders.decode>` gives this output
when you do not give ``pix_fmt``. (:py:func:`~spdl.io.decode_packets_nvdec` outputs only RGB
or BGR.)

.. code-block:: python

   import spdl.io

   cfg = spdl.io.cuda_config(device_index=0)
   with spdl.io.cuda_video_decoders(cfg) as decoders:
       packets = spdl.io.demux_video("video.mp4", bsf="h264_mp4toannexb")
       buffer = decoders.decode(packets)  # pix_fmt="nv12" (default)

   tensor = spdl.io.to_torch(buffer)
   # tensor.shape: (num_frames, 1, height * 3 // 2, width)
   # Top 2/3: Y plane (luma)
   # Bottom 1/3: Interleaved UV plane (chroma)

RGB Conversion
~~~~~~~~~~~~~~

Convert to RGB format during decoding:

.. code-block:: python

   import spdl.io

   packets = spdl.io.demux_video("video.mp4")
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0),
       pix_fmt="rgb"  # or "bgr"
   )

   tensor = spdl.io.to_torch(buffer)
   # tensor.shape: (num_frames, 3, height, width) for RGB or BGR

Post-Processing NV12 to RGB
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Alternatively, convert NV12 to RGB after decoding using :py:func:`~spdl.io.nv12_to_rgb`:

.. code-block:: python

   import spdl.io

   cfg = spdl.io.cuda_config(device_index=0)
   with spdl.io.cuda_video_decoders(cfg) as decoders:
       packets = spdl.io.demux_video("video.mp4", bsf="h264_mp4toannexb")

       # Decode to NV12
       nv12_buffer = decoders.decode(packets)

       # Convert NV12 to RGB on GPU
       rgb_buffer = spdl.io.nv12_to_rgb(nv12_buffer, device_config=cfg)

   tensor = spdl.io.to_torch(rgb_buffer)
   # tensor.shape: (num_frames, 3, height, width)

Memory Management
-----------------

Custom memory allocators can be used with hardware-accelerated decoding via the ``allocator`` parameter
in :py:func:`spdl.io.cuda_config`. This feature is part of ``CUDAConfig`` and works with all GPU operations in SPDL.

For details on custom allocators, see the :ref:`Custom Memory Allocators <custom-allocators>` section in :doc:`basic`.

The default allocator uses ``cudaMalloc`` and ``cudaFree``. ``cudaFree`` waits until all the
work on the device completes. This is safe when a consumer on another stream still uses the
memory, but it slows down decoding, in particular when several threads decode at the same time.
For better throughput, for example with :py:func:`spdl.io.load_image_batch_nvjpeg`, pass
PyTorch's caching allocator:

.. code-block:: python

   import spdl.io
   import torch

   cuda_config = spdl.io.cuda_config(
       device_index=0,
       allocator=(
           torch.cuda.caching_allocator_alloc,
           torch.cuda.caching_allocator_delete,
       ),
   )
   buffer = spdl.io.load_image_batch_nvjpeg(srcs, device_config=cuda_config)

PyTorch's caching allocator can reuse freed memory as soon as the work queued on the allocating
stream completes. If a consumer uses the buffer on another stream, keep the buffer alive until
that consumer's work completes.

.. _cuda-jpeg-decoders-streams:

Using the output on another stream
----------------------------------

The output of a call is allocated with the allocator of the call's ``device_config``, and is
ordered on its stream. When a consumer reads the output on another stream, protect the output
before it is freed. There are two methods:

- Make the decoding stream wait for the consumer's work, for example with
  ``decoding_stream.wait_stream(consumer_stream)``, before the output is freed.
- Keep the output until the consumer's work completes. For example, record
  ``torch.cuda.Event(blocking=True)`` on the consumer stream after its work,
  and keep the output until ``event.synchronize()`` returns. The thread sleeps
  while it waits. (``consumer_stream.synchronize()`` also works, but the
  thread spins and keeps a CPU core busy while it waits.)

``Tensor.record_stream`` does not protect the output, because PyTorch does not own the memory of
the output, also when it comes from PyTorch's caching allocator. Without protection, the caching
allocator can give the memory to the next output while the consumer still reads it.

Streaming Decoding
------------------

For long videos, use streaming to avoid loading everything into memory:

.. code-block:: python

   import spdl.io

   device_config = spdl.io.cuda_config(device_index=0)

   # Stream video in chunks of 32 frames
   streamer = spdl.io.streaming_load_video_nvdec(
       "long_video.mp4",
       device_config,
       num_frames=32,
       post_processing_params={
           "scale_width": 224,
           "scale_height": 224,
       }
   )

   for buffer in streamer:
       # buffer is a CUDABuffer of 32 frames (NV12 format)
       # Convert to RGB
       rgb_buffer = spdl.io.nv12_to_rgb(buffer, device_config=device_config)
       tensor = spdl.io.to_torch(rgb_buffer)

       # Process tensor...
       # tensor.shape: (batch_size, 3, 224, 224)

.. _streaming-with-nvdec:

Low-Level Streaming with NvDecDecoder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When using the low-level :py:class:`spdl.io.NvDecDecoder` class for streaming decoding, you **must manually apply**
bitstream filtering for H.264 and HEVC videos.

For hardware-accelerated streaming video decoding with manual control, use :py:class:`spdl.io.NvDecDecoder`:

.. code-block:: python

   import spdl.io

   demuxer = spdl.io.Demuxer("video.mp4")
   codec = demuxer.video_codec

   # Initialize NVDEC decoder, with batches of 32 frames
   cuda_config = spdl.io.cuda_config(device_index=0)
   decoder = spdl.io.nvdec_decoder(cuda_config, codec)
   decoder.init_buffer(32)

   # IMPORTANT: Bitstream filtering is REQUIRED when using NvDecDecoder
   # Apply bitstream filtering for H.264/HEVC
   bsf = None
   if codec.name in ("h264", "hevc"):
       bsf = spdl.io.BSF(codec, f"{codec.name}_mp4toannexb")

   # Stream and decode
   for packets in demuxer.streaming_demux(demuxer.video_stream_index, num_packets=10):
       # Apply bitstream filter if needed
       if bsf is not None:
           packets = bsf.filter(packets)
           if packets is None:
               continue

       # Yields CUDABuffer batches of 32 NV12 frames
       for buffer in decoder.streaming_decode_packets(packets):
           # Convert from NV12 to RGB
           rgb_buffer = spdl.io.nv12_to_rgb(buffer, device_config=cuda_config)
           tensor = spdl.io.to_torch(rgb_buffer)  # CUDA tensor
           # Process tensor...

   # Flush bitstream filter and decoder
   if bsf is not None and (packets := bsf.flush()) is not None:
       for buffer in decoder.streaming_decode_packets(packets):
           rgb_buffer = spdl.io.nv12_to_rgb(buffer, device_config=cuda_config)
           # Process remaining buffers...

   for buffer in decoder.flush():
       rgb_buffer = spdl.io.nv12_to_rgb(buffer, device_config=cuda_config)
       # Process buffer...

.. note::

   :py:func:`spdl.io.streaming_load_video_nvdec` handles bitstream filtering automatically
   for H.264 and HEVC codecs.

Complete Example
----------------

Here's a complete example combining all features:

.. code-block:: python

   import spdl.io
   import torch

   def decode_video_gpu(
       video_path: str,
       device_index: int = 0,
       target_size: tuple[int, int] = (224, 224),
       crop: tuple[int, int, int, int] | None = None,
   ) -> torch.Tensor:
       """
       Decode video using hardware acceleration with optional preprocessing.

       Args:
           video_path: Path to video file
           device_index: CUDA device index
           target_size: (width, height) for resizing
           crop: (left, right, top, bottom) pixels to crop, or None

       Returns:
           PyTorch CUDA tensor with shape (N, 3, H, W)
       """
       # Setup device config with PyTorch allocator
       device_config = spdl.io.cuda_config(
           device_index=device_index,
           allocator=(
               torch.cuda.caching_allocator_alloc,
               torch.cuda.caching_allocator_delete
           )
       )

       # Demux video
       packets = spdl.io.demux_video(video_path)

       # Prepare decode options
       decode_options = {
           "scale_width": target_size[0],
           "scale_height": target_size[1],
           "pix_fmt": "rgb",
       }

       # Add crop if specified
       if crop is not None:
           left, right, top, bottom = crop
           decode_options.update({
               "crop_left": left,
               "crop_right": right,
               "crop_top": top,
               "crop_bottom": bottom,
           })

       # Decode using hardware acceleration (bitstream filter applied automatically)
       buffer = spdl.io.decode_packets_nvdec(
           packets,
           device_config=device_config,
           **decode_options
       )

       # Convert to PyTorch tensor (zero-copy)
       tensor = spdl.io.to_torch(buffer)

       return tensor

   # Usage
   video_tensor = decode_video_gpu(
       "video.mp4",
       device_index=0,
       target_size=(224, 224),
       crop=(100, 100, 50, 50)  # Crop before resize
   )

   print(f"Shape: {video_tensor.shape}")  # (N, 3, 224, 224)
   print(f"Device: {video_tensor.device}")  # cuda:0
   print(f"Dtype: {video_tensor.dtype}")  # torch.uint8

This function decodes one video per call. To decode many videos, create one
:py:class:`~spdl.io.CudaVideoDecoders` and call its
:py:meth:`~spdl.io.CudaVideoDecoders.decode` method, which takes the same crop, scale and
``pix_fmt`` arguments (see :doc:`gpu_decoding`).

Performance Considerations
--------------------------

To decide when to decode on the GPU, see :doc:`gpu_decoding`.

Hardware Limitations
~~~~~~~~~~~~~~~~~~~~

- **Decoder count**: GPUs have a limited number of hardware decoders (typically 3-5 per GPU)
- **Concurrent decoding**: Limit concurrent decoding operations to the number of available decoders
- **Resolution limits**: Check `NVIDIA's decoder support matrix <https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new>`_

Benchmarking
~~~~~~~~~~~~

Compare CPU vs hardware-accelerated decoding for your use case. The following functions
time one call each, which includes the first-use setup. For a fair comparison, call each
function a few times before you measure. To measure GPU decoding of many clips, use
:py:class:`~spdl.io.CudaVideoDecoders` (see :doc:`gpu_decoding`).

.. code-block:: python

   import time
   import spdl.io

   def benchmark_cpu_decode(video_path: str, width: int, height: int) -> float:
       t0 = time.time()
       buffer = spdl.io.load_video(
           video_path,
           filter_desc=spdl.io.get_video_filter_desc(
               scale_width=width,
               scale_height=height,
               pix_fmt="rgb24"
           )
       )
       elapsed = time.time() - t0
       num_frames = spdl.io.to_numpy(buffer).shape[0]
       return num_frames / elapsed

   def benchmark_hardware_decode(video_path: str, width: int, height: int) -> float:
       t0 = time.time()
       packets = spdl.io.demux_video(video_path)
       buffer = spdl.io.decode_packets_nvdec(
           packets,
           device_config=spdl.io.cuda_config(device_index=0),
           scale_width=width,
           scale_height=height,
           pix_fmt="rgb"
       )
       elapsed = time.time() - t0
       num_frames = spdl.io.to_torch(buffer).shape[0]
       return num_frames / elapsed

   # Run benchmarks
   video = "test_video.mp4"
   cpu_fps = benchmark_cpu_decode(video, 224, 224)
   hw_fps = benchmark_hardware_decode(video, 224, 224)

   print(f"CPU: {cpu_fps:.1f} FPS")
   print(f"Hardware: {hw_fps:.1f} FPS")
   print(f"Speedup: {hw_fps / cpu_fps:.2f}x")

Troubleshooting
---------------

Common Issues
~~~~~~~~~~~~~

**Issue: "Odd width/height not supported"**

NVDEC requires even dimensions:

.. code-block:: python

   # Wrong
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=device_config,
       scale_width=225,  # Odd number!
       scale_height=225
   )

   # Correct
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=device_config,
       scale_width=224,  # Even number
       scale_height=224
   )

**Issue: "Bitstream filter required"**

For H.264/HEVC in MP4 containers, ensure bitstream filtering is applied.
Use :py:func:`~spdl.io.decode_packets_nvdec` which applies it automatically.

**Issue: Out of memory**

For long videos, use streaming:

.. code-block:: python

   # Instead of loading entire video
   # buffer = spdl.io.decode_packets_nvdec(packets, ...)

   # Use streaming
   streamer = spdl.io.streaming_load_video_nvdec(
       video_path,
       device_config,
       num_frames=32  # Process in batches
   )

**Issue: "No decoder available"**

Too many concurrent decoding operations. Limit concurrency to the number of hardware decoders available.

Checking NVDEC Support
~~~~~~~~~~~~~~~~~~~~~~~

Verify NVDEC is available:

.. code-block:: python

   import spdl.io.utils

   # Check if SPDL was built with NVDEC support
   if spdl.io.utils.built_with_nvcodec():
       print("NVDEC support is available")
   else:
       print("NVDEC support not available")

See Also
--------

- :doc:`gpu_decoding` - Decoding on the GPU with ``CudaVideoDecoders`` and ``CudaJpegDecoders``
- :doc:`basic` - High-level loading functions
- :doc:`decoding_overview` - Understanding the decoding pipeline
- :py:func:`spdl.io.decode_packets_nvdec` - Hardware-accelerated decoding function
- :py:func:`spdl.io.cuda_video_decoders` - Bulk decoding of many clips on one GPU
- :py:func:`spdl.io.streaming_load_video_nvdec` - Streaming hardware-accelerated decoding
- :py:func:`spdl.io.nv12_to_rgb` - NV12 to RGB conversion
- :py:class:`spdl.io.BSF` - Bitstream filter class
- `NVIDIA Video Codec SDK <https://developer.nvidia.com/nvidia-video-codec-sdk>`_ - Official NVIDIA documentation
