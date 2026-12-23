Hardware-Accelerated Video Decoding
====================================

SPDL supports hardware-accelerated video decoding using NVIDIA's NVDEC (NVIDIA Video Decoder).
Hardware-accelerated decoding can significantly speed up video processing workflows, especially when the decoded frames
are used for GPU-based operations like deep learning inference.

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

.. _bulk-decoding-cuda-decoders:

Decoding Many Clips with CudaVideoDecoders
------------------------------------------

To decode many clips, for example in a training data pipeline, use :py:func:`~spdl.io.cuda_video_decoders`.
It creates a :py:class:`~spdl.io.CudaVideoDecoders` for one GPU, which decodes the clips on its own worker
threads (lanes), with a pool of NVDEC decoders shared by all lanes.
Call :py:meth:`~spdl.io.CudaVideoDecoders.decode` from any number of threads, or keep many clips in flight from
one thread with :py:meth:`~spdl.io.CudaVideoDecoders.decode_future` or
:py:meth:`~spdl.io.CudaVideoDecoders.decode_async`.

.. code-block:: python

   import spdl.io
   import torch

   cfg = spdl.io.cuda_config(
       device_index=0,
       allocator=(
           torch.cuda.caching_allocator_alloc,
           torch.cuda.caching_allocator_delete,
       ),
   )
   with spdl.io.cuda_video_decoders(cfg) as decoders:
       packets = spdl.io.demux_video("video.mp4", bsf="h264_mp4toannexb")
       buffer = decoders.decode(packets, pix_fmt="rgb")
       frames = torch.from_dlpack(buffer)  # [num_frames, 3, height, width]

When a clip only needs some of its frames, for example 16 frames sampled from a window of 64 for
training, use :py:meth:`~spdl.io.CudaVideoDecoders.sample_decode`, the GPU counterpart of
:py:func:`~spdl.io.sample_decode_video`.
The ``sampling_config`` argument says which frames to output, the same way on the CPU and the GPU:

- :py:class:`~spdl.io.AllFrames`: every frame.
- :py:class:`~spdl.io.IndexSampling`, or a plain list of indices: the frames at these indices.
- :py:class:`~spdl.io.TimestampSampling`: the frame displayed at each time (in seconds).
- :py:class:`~spdl.io.ClipSampling`: a number of clips of a number of frames each, placed at
  random or regularly, with frames a number of frames apart.

Each config can also resample the video to a ``frame_rate`` and trim it to ``start`` and ``end``,
before it selects; see :ref:`decoding-selected-frames`.

The output holds only the selected frames, the same as decoding all the frames and selecting them:

.. code-block:: python

   buffer = decoders.sample_decode(packets, sampling_config=range(0, 64, 4), pix_fmt="rgb")
   buffer = decoders.sample_decode(
       packets, sampling_config=spdl.io.TimestampSampling([0.5, 1.0, 1.5]), pix_fmt="rgb"
   )
   # 4 random clips of 8 consecutive frames, as [4, 8, 3, H, W].
   buffer = decoders.sample_decode(
       packets, sampling_config=spdl.io.ClipSampling(4, 8, seed=0), pix_fmt="rgb"
   )
   frames = spdl.io.to_torch(buffer)
   clips = frames.reshape(4, 8, *frames.shape[1:])

Clips can overlap; each frame is decoded once and copied to every place it is output.

Only what the selected frames need is decoded.
The packets are split at the keyframes that decoding can start from (H.264 and HEVC IDR pictures,
VP9 and AV1 keyframes), and the parts that hold no selected frame are skipped.
Within a part, the frames that later frames refer to are decoded, and the other frames are not
decoded where the codec allows it (H.264), and are not converted or copied.
So taking a few frames from a long video costs about one group of pictures per selected frame:

.. code-block:: python

   packets = spdl.io.demux_video("long_video.mp4", bsf="h264_mp4toannexb")
   num_frames = len(packets.get_timestamps())
   indices = sorted({i * num_frames // 8 for i in range(8)})  # up to 8 frames spread over the video
   buffer = decoders.sample_decode(packets, sampling_config=indices)

Videos encoded with open groups of pictures (the default of libx265, and of libx264 with
``open_gop=1``) have frames that refer to the group before them, so their parts are longer and
decoding them saves less.

.. _cuda-decoders-vs-nvdec-decoder:

CudaVideoDecoders or NvDecDecoder?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

By default, NVDEC outputs NV12 format (YUV 4:2:0 with interleaved UV plane):

.. code-block:: python

   import spdl.io

   packets = spdl.io.demux_video("video.mp4")
   buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0)
   )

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

   packets = spdl.io.demux_video("video.mp4")

   # Decode to NV12
   nv12_buffer = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0)
   )

   # Convert NV12 to RGB on GPU
   rgb_buffer = spdl.io.nv12_to_rgb(
       [nv12_buffer],  # Must be a list
       device_config=spdl.io.cuda_config(device_index=0)
   )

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

.. _bulk-decoding-cuda-jpeg-decoders:

Decoding Many JPEG Images with CudaJpegDecoders
-----------------------------------------------

To decode many JPEG images, for example in a training data pipeline, use
:py:func:`~spdl.io.cuda_jpeg_decoders`.
It creates a :py:class:`~spdl.io.CudaJpegDecoders` for one GPU.
Call :py:meth:`~spdl.io.CudaJpegDecoders.decode` from any number of threads.
If the GPU has hardware JPEG decoders, the images are decoded with them.

.. code-block:: python

   import spdl.io
   import torch

   cfg = spdl.io.cuda_config(
       device_index=0,
       allocator=(
           torch.cuda.caching_allocator_alloc,
           torch.cuda.caching_allocator_delete,
       ),
   )
   with spdl.io.cuda_jpeg_decoders(cfg) as decoders:
       buffer = decoders.decode(jpeg_bytes, scale_width=224, scale_height=224)
       images = spdl.io.to_torch(buffer)  # [num_images, 3, 224, 224]

The object keeps a pool of decoder states. Each call takes an idle state, and returns it at the
end. A new state takes up to about 100 milliseconds to create, but it is kept for later calls.
So threads that come and go do not create states again.
:py:func:`~spdl.io.load_image_batch_nvjpeg` and :py:func:`~spdl.io.decode_image_nvjpeg` use the
decoders that SPDL shares for each device.

.. _cuda-jpeg-decoders-streams:

Using the output on another stream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The output of a call is allocated with the allocator of the call's ``device_config``, and is
ordered on its stream. When a consumer reads the output on another stream, protect the output
before it is freed. There are two methods:

- Make the decoding stream wait for the consumer's work, for example with
  ``decoding_stream.wait_stream(consumer_stream)``, before the output is freed.
- Keep the output until the consumer's work completes, for example with
  ``consumer_stream.synchronize()``.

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

   for buffers in streamer:
       # buffers is a list of CUDABuffer objects (NV12 format)
       # Convert to RGB
       rgb_buffer = spdl.io.nv12_to_rgb(buffers, device_config=device_config)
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

   # Initialize NVDEC decoder
   cuda_config = spdl.io.cuda_config(device_index=0)
   decoder = spdl.io.nvdec_decoder(cuda_config, codec)

   # IMPORTANT: Bitstream filtering is REQUIRED when using NvDecDecoder
   # Apply bitstream filtering for H.264/HEVC
   bsf = None
   if codec.name in ("h264", "hevc"):
       bsf = spdl.io.BSF(codec, f"{codec.name}_mp4toannexb")

   # Stream and decode
   for packets in demuxer.streaming_demux_video(num_packets=10):
       # Apply bitstream filter if needed
       if bsf is not None:
           packets = bsf.filter(packets)

       buffers = decoder.decode(packets)  # Returns list[CUDABuffer]

       # Convert from NV12 to RGB
       for buffer in buffers:
           rgb_buffer = spdl.io.nv12_to_rgb(buffer)
           tensor = spdl.io.to_torch(rgb_buffer)  # CUDA tensor
           # Process tensor...

   # Flush bitstream filter and decoder
   if bsf is not None:
       packets = bsf.flush()
       if len(packets):
           buffers = decoder.decode(packets)
           # Process remaining buffers...

   buffers = decoder.flush()
   for buffer in buffers:
       rgb_buffer = spdl.io.nv12_to_rgb(buffer)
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
           "width": target_size[0],
           "height": target_size[1],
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

Performance Considerations
--------------------------

Hardware Limitations
~~~~~~~~~~~~~~~~~~~~

- **Decoder count**: GPUs have a limited number of hardware decoders (typically 3-5 per GPU)
- **Concurrent decoding**: Limit concurrent decoding operations to the number of available decoders
- **Resolution limits**: Check `NVIDIA's decoder support matrix <https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new>`_

When to Use Hardware-Accelerated Decoding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Hardware-accelerated decoding is beneficial when:**

- Decoded frames are used for GPU operations (inference, training)
- Processing high-resolution videos (4K, 8K)
- Decoding entire videos sequentially
- Memory bandwidth is a bottleneck

**CPU decoding may be better when:**

- Only sampling a few frames from long videos
- Need FFmpeg filter support (complex transformations)
- High concurrency is required (more CPU threads than GPU decoders)
- Decoded frames are used on CPU

Benchmarking
~~~~~~~~~~~~

Compare CPU vs hardware-accelerated decoding for your use case:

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

   # Check FFmpeg configuration
   config = spdl.io.utils.get_ffmpeg_config()
   if "nvdec" in config.lower():
       print("FFmpeg has NVDEC support")

See Also
--------

- :doc:`basic` - High-level loading functions
- :doc:`decoding_overview` - Understanding the decoding pipeline
- :py:func:`spdl.io.decode_packets_nvdec` - Hardware-accelerated decoding function
- :py:func:`spdl.io.cuda_video_decoders` - Bulk decoding of many clips on one GPU
- :py:func:`spdl.io.streaming_load_video_nvdec` - Streaming hardware-accelerated decoding
- :py:func:`spdl.io.nv12_to_rgb` - NV12 to RGB conversion
- :py:class:`spdl.io.BSF` - Bitstream filter class
- `NVIDIA Video Codec SDK <https://developer.nvidia.com/nvidia-video-codec-sdk>`_ - Official NVIDIA documentation
