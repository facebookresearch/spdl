High-Level Loading Functions
=============================

Overview
--------

To load audio/video/image data from a file or in-memory buffer, you can use the following high-level functions:

- :py:func:`spdl.io.load_audio`
- :py:func:`spdl.io.load_video`
- :py:func:`spdl.io.load_image`

These functions provide a simple interface that handles the entire decoding pipeline internally.
They return a :py:class:`spdl.io.CPUBuffer` or :py:class:`spdl.io.CUDABuffer` object containing the decoded data as a contiguous memory region.

Basic Usage
-----------

Loading Audio
~~~~~~~~~~~~~

.. code-block:: python

   import spdl.io

   # Load from file with minimum input
   buffer = spdl.io.load_audio("audio.mp3")

   # The buffer can be converted to different array types

   # NumPy array
   array = spdl.io.to_numpy(buffer)  # shape: (time, channel), dtype: float32

   # PyTorch tensor
   tensor = spdl.io.to_torch(buffer)

   # JAX array
   jax_array = spdl.io.to_jax(buffer)

   # Load from bytes
   data: bytes = download_from_remote_storage("audio.mp3")
   buffer = spdl.io.load_audio(data)

   # Load specific time window
   buffer = spdl.io.load_audio("audio.wav", timestamp=(5.0, 10.0))  # 5-10 seconds

For WAV data in memory, :py:func:`~spdl.io.load_wav` is faster. It reads the samples
without a decoder, and its default output is a view of the input data, without a copy:

.. code-block:: python

   data: bytes = download_from_remote_storage("audio.wav")
   array = spdl.io.load_wav(data)  # shape: (time, channel), dtype: int16 for 16-bit PCM

   # Load specific time window
   array = spdl.io.load_wav(data, time_offset_seconds=5.0, duration_seconds=5.0)

Loading Video
~~~~~~~~~~~~~

.. code-block:: python

   import spdl.io

   # Load from file with minimum input
   buffer = spdl.io.load_video("video.mp4")

   # The buffer can be converted to different array types

   # NumPy array
   array = spdl.io.to_numpy(buffer)  # shape: (time, height, width, channel), dtype: uint8

   # PyTorch tensor
   tensor = spdl.io.to_torch(buffer)

   # JAX array
   jax_array = spdl.io.to_jax(buffer)

   # Load from URL
   buffer = spdl.io.load_video("https://example.com/video.mp4")

   # Load specific time window
   buffer = spdl.io.load_video("video.mp4", timestamp=(0.0, 5.0))  # First 5 seconds

Loading Image
~~~~~~~~~~~~~

.. code-block:: python

   import spdl.io

   # Load from file with minimum input
   buffer = spdl.io.load_image("image.jpg")

   # The buffer can be converted to different array types

   # NumPy array
   array = spdl.io.to_numpy(buffer)  # shape: (height, width, channel), dtype: uint8

   # PyTorch tensor
   tensor = spdl.io.to_torch(buffer)

   # JAX array
   jax_array = spdl.io.to_jax(buffer)

   # Load from bytes
   data: bytes = download_from_remote_storage("image.png")
   buffer = spdl.io.load_image(data)

Loading a Batch of Images
~~~~~~~~~~~~~~~~~~~~~~~~~

To make a batch, use :py:func:`~spdl.io.load_image_batch`. It decodes the images,
resizes them to one size and puts them in one buffer, in one native call:

.. code-block:: python

   import spdl.io

   srcs = ["image1.jpg", "image2.png", "image3.webp"]
   buffer = spdl.io.load_image_batch(srcs, width=224, height=224)
   array = spdl.io.to_numpy(buffer)  # shape: (3, 224, 224, 3), dtype: uint8

WebP Images and libwebp
~~~~~~~~~~~~~~~~~~~~~~~

When SPDL is built with libwebp, :py:func:`~spdl.io.load_image` decodes still WebP
images with libwebp instead of FFmpeg. This applies when the output is the default
RGB24 (``filter_desc``, ``demux_config`` and ``decode_config`` at their defaults),
and the source is in memory or is a path that ends with ``.webp``.

To decode WebP images with FFmpeg instead, set the environment variable
``SPDL_USE_LIBWEBP=0``. SPDL reads the variable once, when the first WebP image is
loaded, so set it before that. Other values have no effect. The variable does not
change encoding.

Saving and Encoding Images
--------------------------

The following functions encode images (RGB or RGBA arrays of ``uint8``) to WebP
with libwebp. They release the GIL, and many threads can call them at the same
time.

- :py:func:`spdl.io.encode_webp_image` encodes one image to ``bytes`` in memory.
  For a batch of images (an array of shape ``(N, height, width, C)`` or a list of
  arrays), it encodes them on a thread pool with one release of the GIL, and
  returns a list of ``bytes``, or with ``packed=True``, the images one after
  another in one ``bytes`` object with their offsets.
- :py:func:`spdl.io.save_webp_image` saves one image to a file, or a batch of
  images to a list of files. For a batch, the threads of the pool encode the
  images and write the files.

By default, the images are encoded without loss, as fast as possible. The
arguments ``lossless``, ``quality`` and ``effort`` change that.

.. code-block:: python

   import numpy as np
   import spdl.io

   frames = np.zeros((64, 144, 320, 3), dtype=np.uint8)

   # One image, in memory. `load_image` decodes it back to the same values.
   data = spdl.io.encode_webp_image(frames[0])

   # Many images, packed in one `bytes` object: image `i` is
   # `data[offsets[i]:offsets[i + 1]]`.
   data, offsets = spdl.io.encode_webp_image(frames, packed=True)

   # Smaller lossless output, at about half the speed of the default.
   spdl.io.save_webp_image("frame.webp", frames[0], effort=2)

   # Many files.
   paths = [f"frames/{i:05d}.webp" for i in range(len(frames))]
   spdl.io.save_webp_image(paths, frames)

With ``out``, the encoded data goes to a writer in pieces as the encoder makes
them, and is not collected into one ``bytes`` object. A batch is written one
image after another, and the function returns the offsets of the images in the
written data.

- :py:class:`spdl.io.ChainedBuffer` keeps the data in memory, in a chain of blocks
  that are never reallocated, and :py:class:`spdl.io.FileWriter` writes it to a
  file. Both are written in native code, without the GIL.
  :py:class:`spdl.io.ChainedBuffer` is the recommended destination for many
  images.
- Another object with a ``write`` method, such as :py:class:`io.BytesIO` or a
  file opened in binary mode, is called with the GIL. It gets each piece as a
  ``bytes`` object, a copy that it can keep.

.. code-block:: python

   buf = spdl.io.ChainedBuffer()
   for chunk in chunks_of_frames:  # many batches, appended to one buffer
       offsets = spdl.io.encode_webp_image(chunk, out=buf)
   data = buf.getvalue()

:py:func:`spdl.io.save_webp_image` writes each file through a
:py:class:`spdl.io.FileWriter` with its default, direct writes, which do not fill
the page cache. For buffered writes, give
``out=spdl.io.FileWriter(path, direct=False)`` to
:py:func:`spdl.io.encode_webp_image`.

:py:func:`spdl.io.encode_png_image` and :py:func:`spdl.io.save_png_image` do the
same for PNG, from gray, gray and alpha, RGB and RGBA arrays of ``uint8``. The
arguments ``compression_level`` and ``filter`` set the compression; the defaults
are chosen for speed.

.. code-block:: python

   data = spdl.io.encode_png_image(frames[0])

   paths = [f"frames/{i:05d}.png" for i in range(len(frames))]
   spdl.io.save_png_image(paths, frames)

:py:func:`spdl.io.save_image` saves images with FFmpeg.

Buffer Objects
--------------

The buffer objects returned by the loading functions implement standard array interface protocols:

- `The array interface protocol <https://numpy.org/doc/stable/reference/arrays.interface.html>`_ for CPU buffers
- `The CUDA array interface <https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html>`_ for CUDA buffers

This allows zero-copy conversion to commonly used array classes.

SPDL provides the following conversion functions:

- :py:func:`spdl.io.to_numpy` (CPU only)
- :py:func:`spdl.io.to_torch`
- :py:func:`spdl.io.to_jax` (CPU only)
- :py:func:`spdl.io.to_numba`

Default Output Formats
-----------------------

By default, the loading functions produce the following formats:

**Audio:**

- Sample format: 32-bit floating point (``float32``)
- Channel layout: Interleaved (channel-last)
- Shape: ``(time, channel)``

**Video:**

- Pixel format: RGB24 (interleaved)
- Layout: ``NHWC`` where ``N`` is time, ``C=3`` (RGB)
- Shape: ``(time, height, width, channel)``
- Data type: ``uint8``

**Image:**

- Pixel format: RGB24 (interleaved)
- Layout: ``HWC`` where ``C=3`` (RGB)
- Shape: ``(height, width, channel)``
- Data type: ``uint8``

.. note::

   The ``spdl.io`` module supports decoding images and videos into various color formats beyond RGB,
   including YUV420p, NV12, and other pixel formats. You can specify the desired pixel format using
   the ``pix_fmt`` parameter in :py:func:`spdl.io.get_video_filter_desc`. See :doc:`filtering` for details.

Customizing Output Format
--------------------------

You can customize the output format by providing a ``filter_desc`` parameter.
SPDL provides helper functions to construct filter descriptions:

- :py:func:`spdl.io.get_audio_filter_desc` - For audio preprocessing
- :py:func:`spdl.io.get_video_filter_desc` - For video and image preprocessing
- :py:func:`spdl.io.get_filter_desc` - For advanced custom filters

.. note::

   :py:func:`spdl.io.get_video_filter_desc` can be used for both image and video loading.

These helper functions allow you to specify common preprocessing operations such as:

- Resampling/rescaling
- Format conversion
- Cropping
- Frame rate adjustment
- Trimming to specific number of frames/samples

For detailed information about custom filter creation, see :doc:`filtering`.

A ``filter_desc`` other than the default makes FFmpeg's filter graph convert the
output. For images, SPDL then does not use its own PNG decoder, libwebp, or its JPEG
conversion to RGB24. So, use the default output where it is sufficient.

Custom Audio Format Example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import spdl.io

   # Resample to 16kHz, convert to mono, change format to 16-bit signed integer
   buffer = spdl.io.load_audio(
       "audio.wav",
       filter_desc=spdl.io.get_audio_filter_desc(
           sample_rate=16_000,
           num_channels=1,
           sample_fmt="s16p",
           num_frames=80_000,
       )
   )
   array = spdl.io.to_numpy(buffer)

Custom Video Format Example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import spdl.io

   # Resize to 256x256, then crop to 224x224, adjust frame rate to 30fps
   buffer = spdl.io.load_video(
       "video.mp4",
       filter_desc=spdl.io.get_video_filter_desc(
           frame_rate=(30, 1),  # 30 fps as (numerator, denominator)
           scale_width=256,
           scale_height=256,
           scale_algo='bicubic',
           crop_width=224,
           crop_height=224,
           num_frames=10,
       )
   )
   tensor = spdl.io.to_torch(buffer)

Custom Image Format Example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import spdl.io

   # Note: get_video_filter_desc works for images too
   buffer = spdl.io.load_image(
       "image.jpg",
       filter_desc=spdl.io.get_video_filter_desc(
           scale_width=256,
           scale_height=256,
           crop_width=224,
           crop_height=224,
       )
   )
   array = spdl.io.to_numpy(buffer)

.. _io-storage:

Decoding into Memory That You Allocate
--------------------------------------

By default, each call of a loading function allocates the memory of its
output buffer. :py:func:`~spdl.io.load_image`,
:py:func:`~spdl.io.load_image_batch`, :py:func:`~spdl.io.load_video`,
:py:func:`~spdl.io.load_audio` and :py:func:`~spdl.io.load_wav` also take a
``storage`` argument. With this argument, the function writes its output into
memory that you give. The memory can be a storage object from
:py:func:`~spdl.io.cpu_storage`, or a writable, C-contiguous ``memoryview``,
for example of a NumPy array. The buffer starts at the first byte of the
memory, and the memory must be at least as large as the output.

The following example writes each image into its slot of a batch array, so
the batch needs no copy:

.. code-block:: python

   import numpy as np
   import spdl.io

   filter_desc = spdl.io.get_video_filter_desc(scale_width=224, scale_height=224)
   batch = np.empty((len(srcs), 224, 224, 3), dtype=np.uint8)
   for i, src in enumerate(srcs):
       spdl.io.load_image(src, filter_desc=filter_desc, storage=memoryview(batch[i]))

The next example uses one storage again for each call. The storage is
page-locked (pinned) memory, which the GPU can copy from directly:

.. code-block:: python

   import spdl.io

   storage = spdl.io.cpu_storage(224 * 224 * 3, pin_memory=True)
   for src in srcs:
       buffer = spdl.io.load_image(src, filter_desc=filter_desc, storage=storage)
       tensor = spdl.io.to_torch(buffer)
       # Use the tensor before the next call. The next call writes into the
       # same memory.

A storage helps in these ways. The output goes directly to the memory where
you need it, so you do not copy it there: into a slot of a batch, into shared
memory, or into pinned memory for the copy to the GPU. A storage that you use
again is allocated only once, so the calls do not allocate memory or touch new
memory pages for the output. SPDL also keeps some large freed buffers for the
next calls, so for large outputs, most of the gain comes from the copy that
you do not do. In our measurements, decoding into a storage was as fast as
decoding into memory that SPDL allocates.

The storage must not overlap the memory of the source. The buffer that a call
returns uses the memory of the storage, so a later call with the same storage
overwrites it.

Transferring to GPU
-------------------

High-level loading functions accept a ``device_config`` parameter to automatically transfer decoded data to GPU:

.. code-block:: python

   import spdl.io

   # Create GPU device configuration
   cuda_config = spdl.io.cuda_config(device_index=0)

   # Audio
   audio_buffer = spdl.io.load_audio("audio.mp3", device_config=cuda_config)
   audio_tensor = spdl.io.to_torch(audio_buffer)  # CUDA tensor

   # Video
   video_buffer = spdl.io.load_video("video.mp4", device_config=cuda_config)
   video_tensor = spdl.io.to_torch(video_buffer)  # CUDA tensor

   # Image
   image_buffer = spdl.io.load_image("image.jpg", device_config=cuda_config)
   image_tensor = spdl.io.to_torch(image_buffer)  # CUDA tensor

.. note::

   The ``device_config`` parameter performs CPU decoding followed by GPU transfer.
   It does **not** use hardware-accelerated video decoding.

   For hardware-accelerated video decoding using NVIDIA's NVDEC hardware decoder, see :doc:`gpu_decoding`.

The ``device_config`` parameter copies the data in the thread that calls the function,
after the decoding. In a training pipeline, decode on the CPU and make the batch first.
Then copy the batch in a separate stage with :py:func:`~spdl.io.transfer_tensor_h2d`, which
uses a dedicated CUDA stream, so that the copy runs at the same time as the model computation.

.. _custom-allocators:

Custom Memory Allocators
~~~~~~~~~~~~~~~~~~~~~~~~~

For better integration with PyTorch or other frameworks, you can specify custom memory allocators
via the ``allocator`` parameter in :py:func:`spdl.io.cuda_config`:

.. code-block:: python

   import spdl.io
   import torch

   # Use PyTorch's caching allocator
   cuda_config = spdl.io.cuda_config(
       device_index=0,
       allocator=(
           torch.cuda.caching_allocator_alloc,
           torch.cuda.caching_allocator_delete
       )
   )

   # Load and transfer using PyTorch's allocator
   buffer = spdl.io.load_video("video.mp4", device_config=cuda_config)
   tensor = spdl.io.to_torch(buffer)
   # Memory is managed by PyTorch's allocator

**Benefits of custom allocators:**

- Unified memory management with your framework
- Better memory pooling and reuse
- Reduced memory fragmentation

.. note::

   Custom allocators work with all GPU operations in SPDL, including hardware-accelerated
   video decoding. See :doc:`nvdec_details` for more details.
