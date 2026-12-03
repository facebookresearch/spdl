Decoding on the GPU
===================

NVIDIA GPUs (graphics processing units) have hardware engines that decode
video. The video decoder engine is called NVDEC. NVIDIA also provides a
library, nvJPEG, that decodes JPEG images on the GPU, with the hardware JPEG
decoders of the GPU if it has them (for example, A100, H100 and GB300).

When your model uses the decoded data on the GPU, decoding on the GPU has two
advantages. The CPU does not do the decoding work, and the decoded data does
not have to move from the CPU to the GPU. The output is a
:py:class:`~spdl.io.CUDABuffer`, which you can give to PyTorch without a copy.

This page shows the two objects that we recommend for decoding on the GPU:
:py:class:`~spdl.io.CudaVideoDecoders` for video and
:py:class:`~spdl.io.CudaJpegDecoders` for JPEG images. Each object serves one
GPU, and any number of threads can use it at the same time. If you use AMD
GPUs, :py:func:`~spdl.io.rocm_video_decoders` gives an object with the same
methods for video as :py:class:`~spdl.io.CudaVideoDecoders`.

This page shows only the usage. For the details of the hardware video
decoder, such as the formats that it
decodes (:ref:`nvdec-chroma-formats`), the conversion to RGB
(:ref:`nvdec-color-conversion`), resize and crop (:ref:`nvdec-resize-crop`),
and the older functions that decode one clip at a time, see
:doc:`nvdec_details`.

When to Decode on the GPU
-------------------------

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

.. _checking-gpu-decoder-support:

Checking What the GPU Decoders Support
--------------------------------------

.. versionadded:: 0.10.0

The hardware decoders do not decode every video or image. What they decode
depends on the GPU, its driver, the codec, the chroma format, the bit depth
and the size. The functions below tell you, before you send data to the GPU,
what the decoders of a GPU support. Each function loads the extension of its
decoder only when you call it.

- :py:func:`spdl.io.utils.get_nvdec_caps` and
  :py:func:`spdl.io.utils.get_rocm_decoder_caps` return a list of
  :py:class:`~spdl.io.utils.VideoDecoderCaps`, one for each combination of
  codec, chroma format and bit depth. ``supported`` tells whether the hardware
  can decode the combination. ``spdl_supported`` tells whether SPDL sends it
  to the decoder (:py:class:`~spdl.io.CudaVideoDecoders` or
  :py:func:`~spdl.io.rocm_video_decoders`). A stream must also be within the
  size limits of its record.
- :py:func:`spdl.io.utils.get_nvjpeg_caps` returns a
  :py:class:`~spdl.io.utils.NvJpegCaps`. It tells whether the GPU has
  hardware JPEG decoders, and which kinds of images
  :py:class:`~spdl.io.CudaJpegDecoders` decodes with them.

.. code-block:: python

   import spdl.io.utils

   for caps in spdl.io.utils.get_nvdec_caps(device_index=0):
       if caps.spdl_supported:
           print(caps)
   print(spdl.io.utils.get_nvjpeg_caps(device_index=0))

On an H100 GPU, it prints the following (some lines are left out).

.. code-block:: text

   h264 4:2:0 8-bit: SPDL uses it; 7 engines, 48x16 to 4096x4096, at most 65536 macroblocks; output: NV12
   hevc 4:2:0 8-bit: SPDL uses it; 7 engines, 144x144 to 8192x8192, at most 262144 macroblocks; output: NV12
   hevc 4:2:0 10-bit: SPDL uses it; 7 engines, 144x144 to 8192x8192, at most 262144 macroblocks; output: NV12, P016
   hevc 4:4:4 8-bit: SPDL uses it; 7 engines, 144x144 to 8192x8192, at most 262144 macroblocks; output: YUV444
   vp9 4:2:0 8-bit: SPDL uses it; 7 engines, 128x128 to 8192x8192, at most 262144 macroblocks; output: NV12
   ...
   nvJPEG: 7 hardware engines, 1 core each; default backend: hardware; hardware inputs: baseline 4:4:4, baseline 4:2:2, baseline 4:2:0, baseline 4:4:0, baseline gray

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

Some streams cannot be decoded on the GPU, and some clips need more than
decoding. The following notes tell you where to find more.

Streams that the GPU cannot decode raise
:py:class:`~spdl.io.NvDecUnsupportedStreamError`.
:py:meth:`~spdl.io.CudaVideoDecoders.supports` tells you before you decode, so
that you can decode these clips on the CPU instead. See
:ref:`nvdec-chroma-formats`.

The :py:meth:`~spdl.io.CudaVideoDecoders.decode` method can also crop and
resize the frames while it decodes them. See :ref:`nvdec-resize-crop`.

Other functions also decode video on the GPU. The older functions :py:func:`~spdl.io.decode_packets_nvdec`,
:py:func:`~spdl.io.streaming_load_video_nvdec` and
:py:class:`~spdl.io.NvDecDecoder` also decode on the GPU. To choose between
them and :py:class:`~spdl.io.CudaVideoDecoders`, see
:ref:`cuda-decoders-vs-nvdec-decoder`.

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

The output of a call is ordered on the stream of the call's
``device_config``. Before a consumer on another stream reads the output, see
:ref:`cuda-jpeg-decoders-streams`.
