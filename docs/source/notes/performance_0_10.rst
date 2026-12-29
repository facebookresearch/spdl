.. _performance-0-10:

Performance of SPDL 0.10.0 Compared with 0.9.0
==============================================

This note compares the speed of SPDL 0.9.0 and SPDL 0.10.0. Version 0.10.0
changes many parts of SPDL: the decoders of video, audio and images on the
CPU, the decoding on the GPU, and the pipeline. This note shows how these
changes affect the speed of common tasks. Both versions do the same tasks on
the same machines. The note also shows the speed of two new features of
v0.10.0, image encoding and downscaling, and the CPU tasks on Python 3.14 and
on free-threaded Python 3.14t (:ref:`perf-0-10-free-threaded`). Each figure shows one kind of task,
and the table under it gives the same values as numbers.

All the values in this note are results of our benchmarks. The speed of
decoding depends on the CPU, the GPU, the media format and the number of
threads, so your results can be different. To measure the speed on your own
hardware and data, use the benchmark scripts on the :doc:`../examples` page.

How to read the figures
-----------------------

Each row of a figure is one task. The open circle is the value of v0.9.0. The
filled square is the value of v0.10.0. The number next to each marker is the
measured value. The x-axis title tells you if a higher value or a lower value
is better. Most figures use a log scale, because the values of the tasks are
very different.

A "caller" is a Python thread that calls the SPDL function. With 16 callers,
16 threads call the function at the same time.

Some tasks need a function or an argument that only v0.10.0 has. For these
tasks, each version uses its best public API for the same result. An asterisk
(*) after the name of a task marks these tasks. The text under each figure
names the API of each version.

A dagger (†) marks tasks where many callers make very short calls, from a
few to tens of microseconds each. At that rate, the Python loop that calls
SPDL holds the global interpreter lock (GIL) for a large part of each call,
so the callers keep only some of the CPU cores busy, in both versions. These
values show the speed of a Python program that calls the function in a loop,
not the limit of the library.

The figures of the new features (image encoding and downscaling) show only
v0.10.0. They use other markers: the open triangle is the value with 1 Python
thread, the filled diamond is the value with 16 Python threads, and the cross
is the value of one batch call with 16 native threads.

Hardware and software
---------------------

- x86-64 CPU: one server type with 176 logical CPUs, in a machine without a
  GPU. Before and after each run, a short speed test confirmed that the
  machine ran at the normal clock speed of this type.
- Arm CPU: the Arm (AArch64) CPU of an NVIDIA GB300 machine, with 35 cores
  for the benchmark. The image encoding and downscaling tasks had 72 cores.
- GPU: one NVIDIA H100 GPU.
- Software: Python 3.12, FFmpeg 7.1.1 and PyTorch 2.14.1, in one environment
  for both SPDL versions.
- SPDL v0.9.0: the packages from the Python Package Index (PyPI). The PyPI
  package of v0.9.0 does not include nvJPEG, so the nvJPEG tasks use v0.9.0
  built from source with nvJPEG.
- SPDL v0.10.0: the packages that the SPDL repository builds for the release.
  We measured the CPU decoding and pipeline tasks two times: first with the
  packages of commit ``92b8dfb5``, and again with the packages of commit
  ``da5c96b4``. The GPU tasks use the packages of commit ``92b8dfb5``. The
  image encoding and downscaling tasks use the packages of commit
  ``da5c96b4``.

How we measured
---------------

The v0.9.0 build and the v0.10.0 build ran on the same machine. The order of
the two builds changed in each round, and there were 3 rounds. Each round had
one untimed pass and 3 timed passes. Each value is the mean of the 3 rounds.
The caller threads stayed alive across the passes.

The input data was in memory (``bytes``), unless the task says otherwise. The
functions used their default settings: RGB24 output and one decoder thread,
unless the task says otherwise.

In the second run of the CPU tasks, only the stop of a process region changed
by more than the noise of the measurement: it took 3.3 seconds with commit
``92b8dfb5`` and 0.39 seconds with commit ``da5c96b4``, on both CPUs. The note
shows the stop times of commit ``da5c96b4``. For all the other tasks, the
note shows the values of the first run, because the second run gave the same
values within the noise.

v0.10.0 changes some decoded values slightly, for example the conversion from
YUV to RGB. An untimed pass compared the outputs of the two versions. The
differences agree with the changes that the v0.10.0 release notes list.

The image encoding and downscaling tasks ran only v0.10.0, in separate runs.
For each number of threads, the caller threads stayed alive across the passes,
and each thread took the next image when it was free. There were 3 rounds of
one untimed pass and 3 timed passes, and each value is the mean of the 3
rounds. Each batch call got the same images as one pass of the 16 threads.
Every task kept all its outputs until the end of a pass, so that the memory
use is the same for all the ways to call the function. The BLAS library of
NumPy used one thread (``OPENBLAS_NUM_THREADS=1``).

Video decoding on the CPU
-------------------------

.. image:: ../_static/data/benchmark_versions_video_cpu.png
   :width: 100%
   :alt: Frames per second of v0.9.0 and v0.10.0 for seven video decoding tasks on the CPU. v0.10.0 is faster in each task.

The first five tasks use :py:func:`spdl.io.load_video`. The last two tasks use
:py:func:`spdl.io.sample_decode_video` in a fused function. "Automatic decoder
threads" means that FFmpeg selects the number of decoder threads.

.. list-table:: Video decoding on the CPU
   :header-rows: 1

   * - Task
     - Callers and decoder threads
     - Hardware
     - v0.9.0, frames/s (higher is better)
     - v0.10.0, frames/s (higher is better)
   * - 1080p H.264
     - 1 caller, automatic decoder threads
     - x86-64 CPU
     - 540
     - 1,138
   * - 1080p H.264
     - 16 callers, 1 decoder thread
     - x86-64 CPU
     - 1,668
     - 2,121
   * - 1080p H.264
     - 1 caller, automatic decoder threads
     - Arm CPU
     - 308
     - 1,315
   * - 456x256 H.264, 8-second clips
     - 1 caller, automatic decoder threads
     - x86-64 CPU
     - 5,135
     - 10,843
   * - 1080p HEVC Main10 (10-bit)
     - 1 caller, automatic decoder threads
     - x86-64 CPU
     - 85
     - 871
   * - 4 clips of 8 frames, 456x256 H.264
     - 1 caller, automatic decoder threads
     - x86-64 CPU
     - 1,084
     - 3,272
   * - 8 random frames of a 2-minute 1080p H.264 video
     - 1 caller, automatic decoder threads
     - x86-64 CPU
     - 17.1
     - 70.5

Video decoding on the GPU
-------------------------

.. image:: ../_static/data/benchmark_versions_video_gpu.png
   :width: 100%
   :alt: Frames per second of v0.9.0 and v0.10.0 for four GPU video decoding tasks on an NVIDIA H100 GPU.

The "200 mixed clips" are 200 short clips at 9 sizes, in H.264, HEVC (8-bit
and 10-bit) and VP9. The first two tasks use
:py:func:`spdl.io.decode_packets_nvdec` with 1 caller. In the second task, the
decoder crops 16 pixels from each edge and resizes the frames to 224x224.

The two tasks with an asterisk use these APIs:

- 8 random frames of a 2-minute 1080p H.264 video. v0.9.0 decodes one short
  window for each frame with :py:func:`spdl.io.decode_packets_nvdec`. v0.10.0
  uses ``CudaVideoDecoders.sample_decode``, which decodes only the groups of
  frames that hold the selected frames.
- HEVC 4:4:4 1080p to RGB, with 8 callers. v0.9.0 cannot decode this format
  on the GPU, so it uses :py:func:`spdl.io.load_video` on the CPU. v0.10.0
  uses ``CudaVideoDecoders.decode`` on the GPU.

.. list-table:: Video decoding on the GPU, NVIDIA H100
   :header-rows: 1

   * - Task
     - v0.9.0, frames/s (higher is better)
     - v0.10.0, frames/s (higher is better)
   * - 200 mixed clips to RGB
     - 1,524
     - 1,644
   * - 200 mixed clips, crop, 224x224
     - 354
     - 1,671
   * - 8 random frames, 2-minute 1080p (*)
     - 8.7
     - 82.3
   * - HEVC 4:4:4 1080p to RGB (*)
     - 299
     - 5,053

Decoding many clips on one GPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next figure compares how the two versions decode many clips at the same
time on one GPU. In v0.9.0, each thread owns one
:py:class:`~spdl.io.NvDecDecoder`. In v0.10.0, one
:py:class:`~spdl.io.CudaVideoDecoders` object serves the GPU. It runs a number
of lanes (decoding threads), which share one pool of hardware decoders. In
v0.10.0, ``NvDecDecoder`` itself runs on ``CudaVideoDecoders``, so in v0.10.0
the two are not separate paths, and this figure is a comparison of the two
versions. The figure also shows ``NvDecDecoder`` of v0.8.0, before the NVDEC
fixes of v0.9.0.

.. image:: ../_static/data/benchmark_versions_cuda_video_decoders.png
   :width: 100%
   :alt: Clips per second and peak GPU memory of NvDecDecoder (v0.8.0 and v0.9.0) and CudaVideoDecoders (v0.10.0) against the number of decoder threads, for mixed clips and Kinetics clips.

These values come from one NVIDIA GPU with 7 NVDEC engines. The "mixed clips"
are 200 clips of 1 to 5 seconds, in H.264, HEVC (8-bit and 10-bit) and VP9,
at nine sizes from 240p to 1080p. "Kinetics" is 500 clips of about 10
seconds, in H.264 at 720p or less. The output is NV12. A decoder thread is a
thread that owns one ``NvDecDecoder``, or one lane of ``CudaVideoDecoders``.
The solid lines with filled markers show warm decoders (the median of 3
passes). The dashed lines with open markers show the first pass, which also
creates the decoders.

With warm decoders, the two versions decode at the same speed with the same
number of decoder threads. When the decoders must be created, for example at
the start of a job with varied clips, v0.10.0 is faster, because the lanes
share the decoders and destroy them outside the decoding path. On Kinetics,
both versions reach the limit of the NVDEC engines, about 60 clips per
second. With a crop, v0.10.0 is also much faster: for example, 12 against 85
clips per second with 14 threads on the mixed clips, because ``NvDecDecoder``
of v0.9.0 creates and destroys a decoder for each cropped clip.

In this run, two threads fed each lane, and the queued clips kept their
output buffers, so ``CudaVideoDecoders`` used more GPU memory. With one thread
for each lane, it uses the same peak GPU memory as one ``NvDecDecoder`` for
each thread (7.4 GB against 7.2 GB with 14 threads on the mixed clips), at the
same speed.

.. list-table:: Decoding many clips on one GPU (NV12 output)
   :header-rows: 1

   * - Clips
     - Decoder threads
     - v0.9.0 NvDecDecoder, warm, clips/s (higher is better)
     - v0.10.0 CudaVideoDecoders, warm, clips/s (higher is better)
     - v0.9.0 NvDecDecoder, first pass, clips/s (higher is better)
     - v0.10.0 CudaVideoDecoders, first pass, clips/s (higher is better)
   * - Mixed clips
     - 14
     - 85.3
     - 87.4
     - 35.6
     - 55.3
   * - Mixed clips
     - 28
     - 105.4
     - 101.5
     - 24.4
     - 50.3
   * - Kinetics
     - 14
     - 59.4
     - 60.1
     - 54.8
     - 55.9
   * - Kinetics
     - 28
     - 60.4
     - 60.9
     - 54.6
     - 52.5

Audio decoding on the CPU
-------------------------

.. image:: ../_static/data/benchmark_versions_audio.png
   :width: 100%
   :alt: Throughput of v0.9.0 and v0.10.0 for AAC, Ogg Vorbis, FLAC and WAV audio decoding on the x86-64 CPU.

The AAC, Ogg Vorbis and FLAC tasks use :py:func:`spdl.io.load_audio`. The
AAC task decodes 10-second windows of a 917-second file. The Ogg Vorbis and
FLAC tasks decode complete 10-second clips from memory. The unit is seconds of
audio that SPDL decodes in one second.

The WAV tasks use :py:func:`spdl.io.load_wav` on 16-bit PCM files of about 10
seconds at 44.1 kHz. The default output is a view of the input data, without a
copy. In the tasks with an asterisk, the caller needs float32 samples. v0.9.0
loads the samples, and then the caller converts them to float32. v0.10.0 gives
float32 samples directly with ``load_wav(..., sample_fmt="fltp")``.

All the tasks ran on the x86-64 CPU.

.. list-table:: Audio decoding on the CPU, x86-64 CPU
   :header-rows: 1

   * - Task
     - Callers
     - Unit
     - v0.9.0 (higher is better)
     - v0.10.0 (higher is better)
   * - AAC, 10-second windows
     - 1
     - audio seconds/s
     - 1,292
     - 1,481
   * - AAC, 10-second windows
     - 16
     - audio seconds/s
     - 10,268
     - 18,002
   * - Ogg Vorbis, 10-second clips
     - 1
     - audio seconds/s
     - 1,238
     - 1,451
   * - Ogg Vorbis, 10-second clips
     - 16
     - audio seconds/s
     - 13,333
     - 20,858
   * - FLAC, 10-second clips
     - 1
     - audio seconds/s
     - 847
     - 1,286
   * - FLAC, 10-second clips
     - 16
     - audio seconds/s
     - 13,006
     - 19,932
   * - WAV, default output (†)
     - 16
     - files/s
     - 28,587
     - 39,766
   * - WAV, float32 output (*)
     - 1
     - files/s
     - 3,919
     - 4,819
   * - WAV, float32 output (*) (†)
     - 16
     - files/s
     - 11,038
     - 21,428

Image decoding on the CPU
-------------------------

.. image:: ../_static/data/benchmark_versions_image_cpu.png
   :width: 100%
   :alt: Images per second of v0.9.0 and v0.10.0 for JPEG, PNG and WebP decoding on the x86-64 CPU.

The single-image tasks call ``to_torch(load_image(...))``. The batch task uses
:py:func:`spdl.io.load_image_batch` to decode 16 JPEG images of 456x256 and
resize them to 224x224. All the tasks ran on the x86-64 CPU.

The WebP images are lossy (quality 90) or lossless. v0.9.0 decodes WebP with
the WebP decoder of FFmpeg, and v0.10.0 decodes it with libwebp. Lossy WebP is
stored as YUV, so the RGB values of the two versions can differ by a few
levels. Lossless WebP gives the same values in both versions.

.. list-table:: Image decoding on the CPU, x86-64 CPU
   :header-rows: 1

   * - Task
     - Callers
     - v0.9.0, images/s (higher is better)
     - v0.10.0, images/s (higher is better)
   * - JPEG 456x256
     - 1
     - 1,086
     - 2,174
   * - JPEG 456x256 (†)
     - 16
     - 6,618
     - 15,693
   * - JPEG 1920x1080
     - 1
     - 106
     - 143
   * - JPEG 1920x1080
     - 16
     - 1,299
     - 1,998
   * - PNG 456x256
     - 1
     - 210
     - 1,218
   * - PNG 456x256
     - 16
     - 3,247
     - 13,933
   * - PNG 1920x1080
     - 1
     - 16
     - 91
   * - WebP lossy 456x256
     - 1
     - 485
     - 1,025
   * - WebP lossy 456x256
     - 16
     - 6,105
     - 8,034
   * - WebP lossless 456x256
     - 1
     - 123
     - 237
   * - WebP lossless 456x256
     - 16
     - 1,946
     - 3,680
   * - WebP lossy 1920x1080
     - 1
     - 36
     - 74
   * - WebP lossy 1920x1080
     - 16
     - 540
     - 1,089
   * - Batch of 16 JPEG images, resize to 224x224
     - 1
     - 728
     - 1,093

.. _perf-0-10-image-encoding:

Image encoding on the CPU
-------------------------

.. image:: ../_static/data/benchmark_versions_image_encode.png
   :width: 100%
   :alt: Images per second of SPDL 0.10.0 for WebP lossless, WebP lossy and PNG encoding on the x86-64 CPU and the Arm CPU, with 1 Python thread, 16 Python threads and one batch call.

Image encoding is new in v0.10.0, so this section shows only v0.10.0.
:py:func:`spdl.io.encode_webp_image` encodes WebP with libwebp, and
:py:func:`spdl.io.encode_png_image` encodes PNG with libdeflate. Each function
encodes one image, or a list of images on native threads with one call.

The inputs are RGB images in two sets: 512 computer-rendered frames at
320x144, which have large areas of the same color, and 64 natural video frames at
456x256 (frames of Kinetics-400 clips). The tasks use these calls:

- WebP lossless: ``encode_webp_image(image)``. The default is lossless, with
  ``effort=0`` (the fastest preset of libwebp).
- WebP lossy: ``encode_webp_image(image, lossless=False, quality=90)``.
- PNG: ``encode_png_image(image)``. The default is compression level 3 and
  no row filter.
- One batch call: ``encode_webp_image(images, num_threads=16)`` (with the
  same options) and ``encode_png_image(images, num_threads=16)``.

The encoding functions release the GIL while they encode, so 16 Python
threads encode about 16 times as many images per second as 1 thread. The
batch call gives the same speed as 16 Python threads, within 4%. It is a
simpler way to encode a list of images in parallel.

The default PNG encoding uses no row filter, because this is the fastest to
encode and to decode. Images with smooth changes of color, such as the
natural frames, make smaller files with a row filter (the ``filter`` argument
of :py:func:`spdl.io.encode_png_image`), but the encoding is slower.

Output check: the lossless WebP and PNG outputs decode to the input images
exactly.

.. list-table:: Image encoding on the CPU, SPDL 0.10.0
   :header-rows: 1

   * - Task
     - Hardware
     - 1 Python thread, images/s (higher is better)
     - 16 Python threads, images/s (higher is better)
     - One batch call, images/s (higher is better)
     - Bytes for each image (lower is better)
   * - WebP lossless, rendered 320x144
     - x86-64 CPU
     - 512
     - 8,158
     - 7,906
     - 52,966
   * - WebP lossless, rendered 320x144
     - Arm CPU
     - 502
     - 7,934
     - 8,256
     - 52,966
   * - WebP lossless, natural 456x256
     - x86-64 CPU
     - 223
     - 3,558
     - 3,431
     - 105,275
   * - WebP lossless, natural 456x256
     - Arm CPU
     - 221
     - 3,523
     - 3,630
     - 108,396
   * - WebP lossy q90, rendered 320x144
     - x86-64 CPU
     - 185
     - 2,931
     - 2,921
     - 12,124
   * - WebP lossy q90, rendered 320x144
     - Arm CPU
     - 197
     - 3,128
     - 3,123
     - 12,124
   * - WebP lossy q90, natural 456x256
     - x86-64 CPU
     - 89.6
     - 1,420
     - 1,421
     - 15,780
   * - WebP lossy q90, natural 456x256
     - Arm CPU
     - 91.8
     - 1,458
     - 1,456
     - 15,770
   * - PNG, rendered 320x144
     - x86-64 CPU
     - 676
     - 10,475
     - 10,581
     - 68,118
   * - PNG, rendered 320x144
     - Arm CPU
     - 969
     - 15,047
     - 15,477
     - 68,118
   * - PNG, natural 456x256
     - x86-64 CPU
     - 262
     - 4,117
     - 4,143
     - 209,470
   * - PNG, natural 456x256
     - Arm CPU
     - 365
     - 5,789
     - 5,881
     - 213,031

.. _perf-0-10-downscale:

Downscaling images on the CPU
-----------------------------

.. image:: ../_static/data/benchmark_versions_downscale.png
   :width: 100%
   :alt: Images per second of SPDL 0.10.0 for downscaling images by 2 on the x86-64 CPU and the Arm CPU, with 1 Python thread, 16 Python threads and one batch call.

Downscaling is new in v0.10.0, so this section shows only v0.10.0.
:py:func:`spdl.io.downscale_area` makes a smaller copy of an image. It reduces
the size by an integer factor with an area filter: each output pixel is the
mean of a block of input pixels. These tasks reduce the size by 2, so each
output pixel is the mean of 2x2 input pixels. The inputs are the two sets of
images of the encoding tasks.

The tasks call ``downscale_area(image, 2)``, which returns a NumPy array. The
batch call is ``downscale_area(images, 2, num_threads=16)``, which returns a
list of NumPy arrays.

One call takes only 7 to 38 microseconds. So with 16 Python threads, the
Python code between the calls holds the GIL for a large part of the time, and
the speed is only 1.3 to 4.6 times the speed of 1 thread (†). The batch call
processes all the images in one native call, so it gives 2.5 to 3.7 times the
speed of 16 Python threads. Use the batch call to downscale many images. The
passes of the batch call are short, so its values vary more between the
rounds (up to 20%) than the other values.

Output check: each output pixel is the mean of its 2x2 input pixels, rounded
to the nearest integer. The outputs are the same as the outputs of a second
area filter implementation for all the images.

.. list-table:: Downscaling by 2 on the CPU, SPDL 0.10.0
   :header-rows: 1

   * - Task
     - Hardware
     - 1 Python thread, images/s (higher is better)
     - 16 Python threads (†), images/s (higher is better)
     - One batch call, images/s (higher is better)
   * - Rendered 320x144 to 160x72
     - x86-64 CPU
     - 60,148
     - 141,229
     - 452,573
   * - Rendered 320x144 to 160x72
     - Arm CPU
     - 144,889
     - 188,917
     - 695,854
   * - Natural 456x256 to 228x128
     - x86-64 CPU
     - 26,142
     - 119,896
     - 298,302
   * - Natural 456x256 to 228x128
     - Arm CPU
     - 71,356
     - 176,161
     - 491,215

JPEG decoding on the GPU
------------------------

.. image:: ../_static/data/benchmark_versions_image_gpu.png
   :width: 100%
   :alt: Images per second of v0.9.0 and v0.10.0 for nvJPEG decoding on an NVIDIA H100 GPU.

These tasks use :py:func:`spdl.io.load_image_batch_nvjpeg`, which decodes
JPEG images on the GPU with the NVIDIA nvJPEG library. Each call decodes a
batch of 16 images from memory. "Caching allocator" means that SPDL gets the
GPU memory from the PyTorch caching allocator, not from the default allocator.

In the task with an asterisk, the images keep their size. v0.9.0 needs a width
and a height, so the caller sets them to the image size. In v0.10.0, the
caller does not give a width or a height.

.. list-table:: JPEG decoding on the GPU, NVIDIA H100
   :header-rows: 1

   * - Task
     - v0.9.0, images/s (higher is better)
     - v0.10.0, images/s (higher is better)
   * - 456x256 to 224x224, 1 thread
     - 5,069
     - 18,659
   * - 456x256 to 224x224, 8 threads
     - 9,950
     - 19,877
   * - 456x256 to 224x224, 8 threads, caching allocator
     - 23,893
     - 34,094
   * - 1920x1080 to 224x224, 8 threads
     - 1,960
     - 3,920
   * - 1920x1080 to 224x224, 8 threads, caching allocator
     - 3,371
     - 4,263
   * - 456x256, no resize, 1 thread (*)
     - 5,109
     - 20,930

Pipeline overhead
-----------------

.. image:: ../_static/data/benchmark_versions_pipeline.png
   :width: 100%
   :alt: CPU time for each item, and the start and stop time of a process region, for v0.9.0 and v0.10.0. Lower values are better.

The pipeline adds a small CPU cost to each item that goes through it. The
first four tasks measure this cost. Each item runs one small asynchronous task
in a default pipeline, with a concurrency of 64 or 256. The value is the CPU
time of the process for each item. On the x86-64 CPU, the pipeline handles
about 12,100 items per second in v0.10.0 and about 9,500 items per second in
v0.9.0.

A process region runs a stage of the pipeline in worker processes. The other
tasks measure how long it takes to start and to stop a process region:

- Start: a region with 12 worker processes (``forkserver``) and a stage
  argument of 64 MiB. The time is from ``build()`` to the first output.
- Stop: a region with 8 worker processes (``spawn``) that are blocked because
  nothing reads their output. The time is from the stop request until the
  pipeline stops.

.. list-table:: Pipeline overhead
   :header-rows: 1

   * - Task
     - Hardware
     - Unit
     - v0.9.0 (lower is better)
     - v0.10.0 (lower is better)
   * - CPU time for each item, concurrency 64
     - x86-64 CPU
     - µs per item
     - 115.4
     - 93.2
   * - CPU time for each item, concurrency 256
     - x86-64 CPU
     - µs per item
     - 116.6
     - 94.1
   * - CPU time for each item, concurrency 64
     - Arm CPU
     - µs per item
     - 103.3
     - 83.4
   * - CPU time for each item, concurrency 256
     - Arm CPU
     - µs per item
     - 105.9
     - 83.5
   * - Start of a process region
     - x86-64 CPU
     - seconds
     - 1.50
     - 0.44
   * - Start of a process region
     - Arm CPU
     - seconds
     - 1.05
     - 0.28
   * - Stop of a process region
     - x86-64 CPU
     - seconds
     - 27.04
     - 0.39
   * - Stop of a process region
     - Arm CPU
     - seconds
     - 27.03
     - 0.39

.. _perf-0-10-free-threaded:

Python 3.12, 3.14 and free-threaded 3.14t
-----------------------------------------

The sections above use Python 3.12. This section shows the same CPU tasks on
two builds of Python 3.14: the regular build, and the free-threaded build,
Python 3.14t. In the free-threaded build, the global interpreter lock (GIL)
is off, so Python code can run on many threads at the same time. A data
loader often calls SPDL from many threads, and each thread runs some Python
code between the calls. With the GIL, only one thread at a time can run this
Python code. Without the GIL, all the threads can run it at the same time.

In v0.10.0, :py:func:`spdl.io.fuse` fuses the functions in all builds of
Python, so the fused native paths are also used when the GIL is off. In
summary:

- On all three Python builds, v0.10.0 is faster than v0.9.0 in all the
  decoding tasks, with one exception: on Python 3.14t, WAV files with the
  default output and 16 callers decode at the same speed in both versions
  (172,774 and 172,026 files per second). In the pipeline, v0.10.0 uses 19%
  to 24% less CPU time for each item, and starts and stops a process region
  faster, on all three builds.
- With the GIL off (Python 3.14t) and the GIL on (Python 3.14), v0.10.0 with
  1 caller gives the same values within 3% in most tasks. With 16 callers,
  the tasks with short calls are much faster with the GIL off: for example,
  JPEG 456x256 images decode at 30,672 images per second instead of 15,138,
  and WAV files at 172,026 files per second instead of 35,011. The pipeline
  uses 20% to 25% more CPU time for each item with the GIL off.
- Python 3.14 with the GIL gives the same values as Python 3.12 within 6% in
  most tasks. The exceptions are the WAV tasks with 16 callers, which are 8%
  to 12% slower on Python 3.14.

Environment and method
~~~~~~~~~~~~~~~~~~~~~~

- Python 3.12: the values of the sections above.
- Python 3.14: the regular build of Python 3.14.11 from conda-forge.
- Python 3.14t: the free-threaded build of Python 3.14.11 from conda-forge.
- Both Python 3.14 environments have the same FFmpeg 7.1.1, NumPy 2.6.0 and
  PyTorch 2.14.1, so only the build of Python is different.
- SPDL v0.9.0: the packages for Python 3.14 and Python 3.14t from PyPI.
- SPDL v0.10.0: the packages for Python 3.14 and Python 3.14t that the SPDL
  repository built from commit ``8b0597f6``.
- In each run, after the imports of ``spdl.io``, ``spdl.pipeline``, NumPy
  and PyTorch, ``sys._is_gil_enabled()`` returned ``True`` on Python 3.14 and
  ``False`` on Python 3.14t, for both SPDL versions.
- The hardware, the tasks and the method are the same as in the sections
  above (`How we measured`_), with one run on each machine for each Python
  build.

In the figures, each task has three rows, one for each Python build: the
small circle is Python 3.12, the medium triangle is Python 3.14, and the
large square is Python 3.14t (GIL off). The open marker is v0.9.0, and the
filled marker is v0.10.0. The number is the value of v0.10.0. An asterisk (*)
and a dagger (†) mark the same tasks as above. The tables give all the
values.

Video decoding by Python build
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: ../_static/data/benchmark_versions_pyver_video_cpu.png
   :width: 100%
   :alt: Frames per second of v0.9.0 and v0.10.0 for seven video decoding tasks on the CPU, on Python 3.12, Python 3.14 and Python 3.14t.

With 1 caller, the values of v0.10.0 are the same on all three builds within
3%, except 4 clips of 8 frames, which is 6% slower with the GIL off (3,053
against 3,240 frames per second). With 16 callers, 1080p H.264 is 12% faster
with the GIL off (2,230 against 1,994 frames per second).

.. list-table:: Video decoding on the CPU, by Python version
   :header-rows: 1

   * - Task
     - Unit
     - Python 3.12, v0.9.0 (higher is better)
     - Python 3.12, v0.10.0 (higher is better)
     - Python 3.14, v0.9.0 (higher is better)
     - Python 3.14, v0.10.0 (higher is better)
     - Python 3.14t (GIL off), v0.9.0 (higher is better)
     - Python 3.14t (GIL off), v0.10.0 (higher is better)
   * - 1080p H.264, 1 caller
     - frames/s
     - 540
     - 1,138
     - 512
     - 1,135
     - 516
     - 1,126
   * - 1080p H.264, 16 callers
     - frames/s
     - 1,668
     - 2,121
     - 1,510
     - 1,994
     - 1,718
     - 2,230
   * - 1080p H.264, 1 caller, Arm CPU
     - frames/s
     - 308
     - 1,315
     - 312
     - 1,343
     - 318
     - 1,348
   * - 456x256 H.264, 1 caller
     - frames/s
     - 5,135
     - 10,843
     - 6,082
     - 10,561
     - 5,003
     - 10,542
   * - 1080p HEVC 10-bit, 1 caller
     - frames/s
     - 85.0
     - 871
     - 82.3
     - 862
     - 81.5
     - 858
   * - 4 clips of 8 frames, 456x256
     - frames/s
     - 1,084
     - 3,272
     - 1,075
     - 3,240
     - 1,071
     - 3,053
   * - 8 random frames, 2-min 1080p
     - frames/s
     - 17.1
     - 70.5
     - 17.1
     - 70.0
     - 17.1
     - 70.5

Audio decoding by Python build
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: ../_static/data/benchmark_versions_pyver_audio.png
   :width: 100%
   :alt: Throughput of v0.9.0 and v0.10.0 for AAC, Ogg Vorbis, FLAC and WAV audio decoding on the x86-64 CPU, on Python 3.12, Python 3.14 and Python 3.14t.

The WAV tasks change the most. With the GIL off, v0.10.0 decodes WAV files
with the default output 4.9 times as fast as with the GIL on, and WAV files
to float32 1.5 times (1 caller) to 3.1 times (16 callers) as fast. AAC with
16 callers is 7% faster with the GIL off. The other tasks are the same within
2%.

.. list-table:: Audio decoding on the CPU, x86-64 CPU, by Python version
   :header-rows: 1

   * - Task
     - Unit
     - Python 3.12, v0.9.0 (higher is better)
     - Python 3.12, v0.10.0 (higher is better)
     - Python 3.14, v0.9.0 (higher is better)
     - Python 3.14, v0.10.0 (higher is better)
     - Python 3.14t (GIL off), v0.9.0 (higher is better)
     - Python 3.14t (GIL off), v0.10.0 (higher is better)
   * - AAC, 10-s windows, 1 caller
     - audio seconds/s
     - 1,292
     - 1,481
     - 1,295
     - 1,474
     - 1,297
     - 1,454
   * - AAC, 10-s windows, 16 callers
     - audio seconds/s
     - 10,268
     - 18,002
     - 10,853
     - 18,687
     - 17,445
     - 20,087
   * - Ogg Vorbis, 10-s clips, 1 caller
     - audio seconds/s
     - 1,238
     - 1,451
     - 1,238
     - 1,456
     - 1,294
     - 1,469
   * - Ogg Vorbis, 10-s clips, 16 callers
     - audio seconds/s
     - 13,333
     - 20,858
     - 15,802
     - 20,799
     - 19,441
     - 20,890
   * - FLAC, 10-s clips, 1 caller
     - audio seconds/s
     - 847
     - 1,286
     - 872
     - 1,293
     - 864
     - 1,301
   * - FLAC, 10-s clips, 16 callers
     - audio seconds/s
     - 13,006
     - 19,932
     - 13,217
     - 19,796
     - 13,393
     - 20,233
   * - WAV, default output, 16 callers †
     - files/s
     - 28,587
     - 39,766
     - 24,704
     - 35,011
     - 172,774
     - 172,026
   * - WAV, float32 output, 1 caller *
     - files/s
     - 3,919
     - 4,819
     - 3,782
     - 5,015
     - 5,000
     - 7,389
   * - WAV, float32 output, 16 callers * †
     - files/s
     - 11,038
     - 21,428
     - 10,918
     - 19,623
     - 42,276
     - 60,807

Image decoding by Python build
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: ../_static/data/benchmark_versions_pyver_image_cpu.png
   :width: 100%
   :alt: Images per second of v0.9.0 and v0.10.0 for JPEG, PNG and WebP decoding on the x86-64 CPU, on Python 3.12, Python 3.14 and Python 3.14t.

With 1 caller, the values of v0.10.0 are the same on all three builds within
3%. With 16 callers and the GIL off, JPEG 456x256 images decode 2.0 times as
fast, lossy WebP 456x256 images 1.9 times as fast, and PNG 456x256 images 1.3
times as fast as with the GIL on. The other tasks are the same within 2%.

.. list-table:: Image decoding on the CPU, x86-64 CPU, by Python version
   :header-rows: 1

   * - Task
     - Unit
     - Python 3.12, v0.9.0 (higher is better)
     - Python 3.12, v0.10.0 (higher is better)
     - Python 3.14, v0.9.0 (higher is better)
     - Python 3.14, v0.10.0 (higher is better)
     - Python 3.14t (GIL off), v0.9.0 (higher is better)
     - Python 3.14t (GIL off), v0.10.0 (higher is better)
   * - JPEG 456x256, 1 caller
     - images/s
     - 1,086
     - 2,174
     - 1,085
     - 2,179
     - 1,013
     - 2,153
   * - JPEG 456x256, 16 callers †
     - images/s
     - 6,618
     - 15,693
     - 6,448
     - 15,138
     - 15,157
     - 30,672
   * - JPEG 1920x1080, 1 caller
     - images/s
     - 106
     - 143
     - 108
     - 146
     - 109
     - 145
   * - JPEG 1920x1080, 16 callers
     - images/s
     - 1,299
     - 1,998
     - 1,342
     - 2,092
     - 1,518
     - 2,077
   * - PNG 456x256, 1 caller
     - images/s
     - 210
     - 1,218
     - 210
     - 1,231
     - 207
     - 1,205
   * - PNG 456x256, 16 callers
     - images/s
     - 3,247
     - 13,933
     - 3,268
     - 13,973
     - 3,290
     - 18,195
   * - PNG 1920x1080, 1 caller
     - images/s
     - 16.0
     - 91.0
     - 16.2
     - 93.0
     - 16.2
     - 92.9
   * - WebP lossy 456x256, 1 caller
     - images/s
     - 485
     - 1,025
     - 485
     - 1,031
     - 471
     - 1,018
   * - WebP lossy 456x256, 16 callers
     - images/s
     - 6,105
     - 8,034
     - 6,097
     - 8,220
     - 7,306
     - 15,537
   * - WebP lossless 456x256, 1 caller
     - images/s
     - 123
     - 237
     - 123
     - 237
     - 121
     - 234
   * - WebP lossless 456x256, 16 callers
     - images/s
     - 1,946
     - 3,680
     - 1,948
     - 3,664
     - 1,926
     - 3,667
   * - WebP lossy 1920x1080, 1 caller
     - images/s
     - 36.0
     - 74.0
     - 36.0
     - 74.7
     - 36.0
     - 74.8
   * - WebP lossy 1920x1080, 16 callers
     - images/s
     - 540
     - 1,089
     - 548
     - 1,119
     - 549
     - 1,128
   * - Batch of 16 JPEG, resize to 224x224
     - images/s
     - 728
     - 1,093
     - 727
     - 1,091
     - 717
     - 1,059

Pipeline overhead by Python build
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: ../_static/data/benchmark_versions_pyver_pipeline.png
   :width: 100%
   :alt: CPU time for each item, and the start and stop time of a process region, for v0.9.0 and v0.10.0 on Python 3.12, Python 3.14 and Python 3.14t. Lower values are better.

With the GIL off, the pipeline uses 20% to 25% more CPU time for each item
than with the GIL on (for example, 114.1 against 94.9 microseconds on the
x86-64 CPU with v0.10.0). The start and stop times of a process region are
within 0.07 seconds on all three builds.

.. list-table:: Pipeline overhead, by Python version
   :header-rows: 1

   * - Task
     - Unit
     - Python 3.12, v0.9.0 (lower is better)
     - Python 3.12, v0.10.0 (lower is better)
     - Python 3.14, v0.9.0 (lower is better)
     - Python 3.14, v0.10.0 (lower is better)
     - Python 3.14t (GIL off), v0.9.0 (lower is better)
     - Python 3.14t (GIL off), v0.10.0 (lower is better)
   * - Concurrency 64, x86-64
     - µs per item
     - 115
     - 93.2
     - 118
     - 94.9
     - 146
     - 114
   * - Concurrency 256, x86-64
     - µs per item
     - 117
     - 94.1
     - 119
     - 92.6
     - 147
     - 112
   * - Concurrency 64, Arm
     - µs per item
     - 103
     - 83.4
     - 100.0
     - 81.3
     - 129
     - 102
   * - Concurrency 256, Arm
     - µs per item
     - 106
     - 83.5
     - 99.9
     - 81.2
     - 130
     - 102
   * - Start of a process region, x86-64
     - seconds
     - 1.50
     - 0.44
     - 1.59
     - 0.47
     - 1.70
     - 0.40
   * - Start of a process region, Arm
     - seconds
     - 1.05
     - 0.28
     - 1.17
     - 0.30
     - 1.42
     - 0.26
   * - Stop of a process region, x86-64
     - seconds
     - 27.0
     - 0.39
     - 27.0
     - 0.44
     - 27.0
     - 0.46
   * - Stop of a process region, Arm
     - seconds
     - 27.0
     - 0.39
     - 27.0
     - 0.41
     - 27.0
     - 0.39
