Decoding Process Overview
==========================

This section explains how media data is processed internally in SPDL.
Understanding this multi-stage process will help you customize decoding effectively.

The Decoding Process
--------------------

Media decoding in SPDL follows a multi-stage process based on FFmpeg.
The decoding process consists of the following stages:

1. **Demuxing**: Extract packets from the source
2. **Decoding**: Decode packets into frames
3. **Filtering**: Apply transformations to frames (optional but commonly used)
4. **Buffer Conversion**: Merge frames into a contiguous array

The following diagram illustrates this process:

.. mermaid::

   flowchart TD
    subgraph Demuxing
      direction LR
      b(Byte String) --> |Demuxing| p1(Packet)
      p1 --> |Bitstream Filtering
      &#40Optional&#41| p2(Packet)
    end
    subgraph Decoding
      direction LR
      p3(Packet) --> |Decoding| f1(Frame)
      f1 --> |Filtering| f2(Frame)

    end
    subgraph c["Buffer Conversion"]
      subgraph ff[" "]
        f3(Frame)
        f4(Frame)
        f5(Frame)
      end
      ff  --> |Buffer Conversion| b2(Buffer)
    end
    Demuxing --> Decoding --> c

Low-Level Functions
~~~~~~~~~~~~~~~~~~~

While the high-level loading functions (:py:func:`spdl.io.load_audio`, :py:func:`spdl.io.load_video`, :py:func:`spdl.io.load_image`) provide a simple interface for common use cases, SPDL also exposes low-level functions that give you fine-grained control over each stage of the decoding process.

These low-level functions are:

1. **Demuxing functions**: Extract packets from the source

   - :py:func:`spdl.io.demux_audio`
   - :py:func:`spdl.io.demux_video`
   - :py:func:`spdl.io.demux_image`

2. **Decoding function**: Decode packets into frames

   - :py:func:`spdl.io.decode_packets`

3. **Buffer conversion function**: Convert frames into a contiguous buffer

   - :py:func:`spdl.io.convert_frames`

4. **Transfer function**: Transfer buffer to GPU (optional)

   - :py:func:`spdl.io.transfer_buffer`

The relationship between high-level and low-level functions can be expressed as:

.. code-block:: python

   # load_audio is equivalent to:
   packets = spdl.io.demux_audio(src, timestamp=timestamp, demux_config=demux_config)
   frames = spdl.io.decode_packets(packets, decode_config=decode_config, filter_desc=filter_desc)
   buffer = spdl.io.convert_frames(frames)
   # Optionally:
   buffer = spdl.io.transfer_buffer(buffer, device_config=device_config)

   # load_video is equivalent to:
   packets = spdl.io.demux_video(src, timestamp=timestamp, demux_config=demux_config)
   frames = spdl.io.decode_packets(packets, decode_config=decode_config, filter_desc=filter_desc)
   buffer = spdl.io.convert_frames(frames)
   # Optionally:
   buffer = spdl.io.transfer_buffer(buffer, device_config=device_config)

   # load_image is equivalent to:
   packets = spdl.io.demux_image(src, demux_config=demux_config)
   frames = spdl.io.decode_packets(packets, decode_config=decode_config, filter_desc=filter_desc)
   buffer = spdl.io.convert_frames(frames)
   # Optionally:
   buffer = spdl.io.transfer_buffer(buffer, device_config=device_config)

The output is the same, but the high-level functions are faster than this chain. They run
the steps in one native call and take the fast paths that :doc:`index` describes.

Using low-level functions is useful when you need to:

- Inspect or modify packets/frames between steps
- Apply custom processing logic
- Integrate with other libraries or custom decoders
- Debug decoding issues
- Reuse demuxed packets with different decoding parameters

Stage 1: Demuxing
------------------

`Demuxing <https://en.wikipedia.org/wiki/Demultiplexer_(media_file)>`_ (short for demultiplexing) is the process of splitting input data into smaller chunks called **packets**.

Media files typically contain multiple streams (e.g., one audio stream and one video stream) interleaved together.
Demuxing identifies the boundaries between these packets and extracts them one by one.

.. mermaid::

   block-beta
        columns 1
        b["0101010101100101...................................."]
        space
        block:demuxed
            p0[["Header"]]
            p1(["Audio 0"])
            p2["Video 0"]
            p3["Video 1"]
            p4["Video 2"]
            p5["Video 3"]
            p6(["Audio 1"])
            p7["Video 4"]
            p8["Video 5"]
        end
        b-- "demuxing" -->demuxed

**In SPDL:**

- :py:func:`spdl.io.demux_audio` - Demux audio packets
- :py:func:`spdl.io.demux_video` - Demux video packets
- :py:func:`spdl.io.demux_image` - Demux image packets

**Example:**

.. code-block:: python

   import spdl.io

   # Demux video packets from a file
   packets = spdl.io.demux_video("video.mp4")

   # Demux audio packets for a specific time window
   packets = spdl.io.demux_audio("audio.mp3", timestamp=(5.0, 10.0))

Finding the codec parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When SPDL opens a source, it must know the codec parameters of each stream,
such as the pixel format, the frame size and the color tags.
The container does not always store all of them.
Thus FFmpeg reads the first packets and decodes them to find the missing
parameters (``avformat_find_stream_info``).
This step is the *stream-info probe*.
It can take more time than the rest of the demuxing.

An H.264 stream in MP4 or MOV usually has its sequence and picture parameter
sets in the ``avcC`` box of the container.
These parameter sets contain the codec parameters that the probe finds.
When an MP4 or MOV source has one video stream, and the stream is H.264,
SPDL reads the parameters from the ``avcC`` box and does not run the probe.
The codec parameters, the timestamps and the frames are the same as with the probe.

SPDL runs the probe as usual in these conditions:

- The source is not MP4 or MOV, has more than one video stream, or the video
  stream is not H.264.
- The ``avcC`` box has more than one sequence or picture parameter set, or a
  value that SPDL cannot read with certainty (for example, interlaced frames,
  or a pixel format other than 8-bit or 10-bit 4:2:0, 4:2:2 and 4:4:4).
- The first sample of the stream has a parameter set that is different from
  the one in the ``avcC`` box, or a message that changes a codec parameter.

When you demux audio from such a source, SPDL runs the probe for the audio
stream at that time.

To run the probe for all sources, set the environment variable
``SPDL_SKIP_H264_PROBE=0`` before the first source is opened.

Stage 2: Decoding
------------------

Decoding is the process of decompressing packets to recover the original media data.
Media files are typically encoded (compressed) to reduce file size.
The decoder reverses this process to produce **frames**.

**Frames** contain the actual media samples:

- For audio: waveform samples
- For video/image: pixel data for each frame

**In SPDL:**

- :py:func:`spdl.io.decode_packets` - Decode packets into frames

**Example:**

.. code-block:: python

   import spdl.io

   # Demux and decode
   packets = spdl.io.demux_video("video.mp4")
   frames = spdl.io.decode_packets(packets)

Freeing the decoders
~~~~~~~~~~~~~~~~~~~~

A video decoder can decode with frame threads (the ``threads`` decoder option).
When SPDL frees such a decoder, it must wait for the frames that are still in
the threads, then stop the threads.
This takes a few milliseconds.
Thus SPDL frees the decoders on two background threads, and the decoding call
returns at once.
When eight decoders already wait for these threads, the decoding call frees
the decoder itself.
At exit, the background threads free the decoders that wait, and stop.

To free the decoders on the calling thread, set the environment variable
``SPDL_FREE_DECODERS_IN_BACKGROUND=0`` before the first decoding.

Stage 3: Filtering
-------------------

Filtering is a versatile stage that can apply various transformations to frames.
This is where format conversion, resizing, cropping, and other preprocessing operations occur.

FFmpeg provides a rich set of filters through its `filter graph system <https://ffmpeg.org/ffmpeg-filters.html>`_.
In SPDL, filtering is controlled by the ``filter_desc`` parameter.

**Common filtering operations:**

- **Format conversion**: Convert pixel format (e.g., YUV to RGB) or audio sample format
- **Resizing**: Scale video/image to different dimensions
- **Cropping**: Extract a region of interest
- **Frame rate adjustment**: Change video frame rate
- **Trimming**: Remove frames outside a specified time window
- **Augmentation**: Apply random transformations for data augmentation

**In SPDL:**

The ``filter_desc`` parameter in :py:func:`spdl.io.decode_packets` controls filtering.
Helper functions generate filter descriptions:

- :py:func:`spdl.io.get_audio_filter_desc`
- :py:func:`spdl.io.get_video_filter_desc`
- :py:func:`spdl.io.get_filter_desc`

**Example:**

.. code-block:: python

   import spdl.io

   packets = spdl.io.demux_video("video.mp4")

   # Create a filter description
   filter_desc = spdl.io.get_video_filter_desc(
       scale_width=256,
       scale_height=256,
       pix_fmt="rgb24"
   )

   # Decode with filtering
   frames = spdl.io.decode_packets(packets, filter_desc=filter_desc)

See :doc:`filtering` for detailed information about filter customization.

Stage 4: Buffer Conversion
---------------------------

Buffer conversion is the final stage where multiple frames are merged into a single contiguous memory region.
This creates an array-like buffer that can be easily converted to NumPy arrays, PyTorch tensors, or other array types.

**In SPDL:**

- :py:func:`spdl.io.convert_frames` - Convert frames to a buffer

**Example:**

.. code-block:: python

   import spdl.io

   packets = spdl.io.demux_video("video.mp4")
   frames = spdl.io.decode_packets(packets)
   buffer = spdl.io.convert_frames(frames)

   # Convert to PyTorch tensor
   tensor = spdl.io.to_torch(buffer)

Optional: Bitstream Filtering
------------------------------

Bitstream filtering is an optional stage that modifies packets before decoding.
This is less commonly used but necessary for certain scenarios.

**Common use cases:**

- Converting H.264/HEVC packets to Annex B format for hardware-accelerated decoding
- Extracting specific data from packets
- Modifying packet metadata

**In SPDL:**

- :py:class:`spdl.io.BSF` - Bitstream filter class
- :py:func:`spdl.io.apply_bsf` - Apply bitstream filtering to packets

**Example:**

.. code-block:: python

   import spdl.io

   # For hardware-accelerated video decoding, H.264 packets need conversion
   packets = spdl.io.demux_video("video.mp4")
   packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")

   # Now decode with hardware decoder
   frames = spdl.io.decode_packets_nvdec(
       packets,
       device_config=spdl.io.cuda_config(device_index=0)
   )

To decode many clips on the GPU, use :py:class:`~spdl.io.CudaVideoDecoders` instead
(see :doc:`gpu_decoding`).

Complete Example
----------------

Here's a complete example showing all stages:

.. code-block:: python

   import spdl.io

   # Source file
   src = "video.mp4"

   # Stage 1: Demuxing
   packets = spdl.io.demux_video(src, timestamp=(0.0, 5.0))
   print(f"Demuxed {len(packets)} packets")

   # Stage 2 & 3: Decoding with Filtering
   filter_desc = spdl.io.get_video_filter_desc(
       scale_width=224,
       scale_height=224,
       pix_fmt="rgb24",
       num_frames=30
   )
   frames = spdl.io.decode_packets(packets, filter_desc=filter_desc)
   print(f"Decoded {len(frames)} frames")

   # Stage 4: Buffer Conversion
   buffer = spdl.io.convert_frames(frames)

   # Convert to array
   tensor = spdl.io.to_torch(buffer)
   print(f"Tensor shape: {tensor.shape}")  # (30, 224, 224, 3)

.. note::

   The high-level :py:func:`spdl.io.load_video` function performs all four stages (demuxing, decoding,
   filtering, and buffer conversion) automatically. The equivalent call would be:

   .. code-block:: python

      import spdl.io

      buffer = spdl.io.load_video(
          "video.mp4",
          timestamp=(0.0, 5.0),
          filter_desc=spdl.io.get_video_filter_desc(
              scale_width=224,
              scale_height=224,
              pix_fmt="rgb24",
              num_frames=30
          )
      )
      tensor = spdl.io.to_torch(buffer)

   This performs stages 1-4 internally and returns the final buffer ready for conversion.

.. _rgb-conversion:

Conversion to RGB
-----------------

When the filter graph only converts the pixel format to RGB24 (the default of
:py:func:`~spdl.io.get_video_filter_desc`), and the frames are decoded into one buffer
(:py:func:`~spdl.io.load_video`, a fused ``convert_frames(decode_packets(...))`` or
``convert_frames(sample_decode_video(...))``, and streaming), SPDL converts 8-bit and 10-bit
planar YUV frames (4:2:0, 4:2:2 and 4:4:4, limited or full range, BT.601, BT.709 or BT.2020) to RGB
with its own kernel, straight into the buffer. Other formats, other filters and other paths use the
filter graph (FFmpeg's ``swscale``). 10-bit frames with an odd width (4:2:0 and 4:2:2) or an odd
height (4:2:0) also use the filter graph, because ``swscale`` scales their chroma.

The kernel has several implementations. They give the same bytes, which the tests check for
every implementation against a scalar reference, and every value is within 1 of the exact
floating-point conversion. Compared with the filter graph, an 8-bit value can differ by up to 3,
because ``swscale`` rounds less precisely.

JPEG images (8-bit 4:2:0 and 4:2:2, full range) are converted with the same kernel. By default
(``chroma_upsampling="bilinear"`` of :py:func:`~spdl.io.decode_config`), the kernel interpolates
their chroma linearly between the chroma samples, with the rounding and the color arithmetic of the
reference JPEG decoder (libjpeg). For the same decoded samples, the output is the same as the
default output of the reference decoder. FFmpeg's inverse DCT is different from the reference
decoder's, so the decoded samples, and then the RGB values, can still differ by a small amount.
With ``chroma_upsampling="nearest"``, each pixel takes the chroma of its block, as below. It is
faster, and good for computer-rendered frames.

For 8-bit 4:2:0 frames, the kernel uses the chroma of a 2x2 block for each of its pixels, as the
8-bit path of ``swscale`` does. For 10-bit 4:2:0 frames, the kernel interpolates the chroma rows,
as the filter graph of FFmpeg 5 and later does for them. Each chroma row is midway between its two
rows of pixels, and each row of pixels takes the 4 nearest chroma rows, with the weights of the
bicubic filter of ``swscale`` (B = 0, C = 0.6). In a row, two pixels side by side use the same
chroma.

Compared with the filter graph of FFmpeg 5 and later, a 10-bit value can differ by up to 13, and by
about 1 on average. The cause is in the filter graph: it rounds the 10-bit samples to 8 bits before
it applies the color matrix. The kernel keeps the 10 bits until the end, so its values are closer
to the exact conversion. To convert 10-bit frames with the filter graph instead, set the environment
variable ``SPDL_YUV_TO_RGB_10BIT=0`` before the first decoding in the process.

The scale filter of FFmpeg 4 uses the bilinear filter of ``swscale``, not the bicubic one. With
FFmpeg 4, a 10-bit 4:2:0 value of the kernel can differ from the filter graph's by more than 100
at the edges of colors.

When the decoder uses more than one thread, the kernel converts the frames on worker threads, while
the decoder works on the next frames. A decoding starts with one worker thread. When 8 frames wait
for conversion, it adds a thread, up to 4 threads, and the threads convert different frames at the
same time. The environment variable ``SPDL_YUV_TO_RGB_THREADS`` (1 to 16, read once per process)
sets the largest number of threads.

The fastest implementation that the CPU supports is chosen at run time:

.. list-table::
   :header-rows: 1

   * - Platform
     - Implementation
   * - x86-64 with AVX-512 (BW, VBMI)
     - AVX-512, about 0.2 ns per pixel per core
   * - x86-64 with AVX2
     - AVX2, about 0.3 to 0.4 ns per pixel
   * - AArch64 (Linux, macOS, Windows)
     - NEON, about 0.1 to 0.3 ns per pixel
   * - x86-64 without AVX2, other architectures
     - Portable C++, about 1 to 1.5 ns per pixel: 3 to 5 times slower than the SIMD
       implementations, and slower than ``swscale`` for 4:2:0 and 4:2:2

On Windows, MSVC builds include the AVX2, AVX-512 and NEON implementations too. MSVC does not
vectorize the portable C++ implementation, so there it is about 4 ns per pixel. The numbers are
for one core, 8-bit 4:2:0, and vary with the CPU. The interpolation of the chroma rows of 10-bit
4:2:0 frames makes the conversion up to two times slower.

.. _decoding-selected-frames:

Decoding Selected Frames
------------------------

When only some frames of a video are needed, give them to :py:func:`~spdl.io.sample_decode_video`
with ``sampling_config``, and it decodes only what they need. The argument says which frames to
output, the same way as ``sampling_config`` of :py:meth:`~spdl.io.CudaVideoDecoders.sample_decode` on
the GPU:

- :py:class:`~spdl.io.AllFrames`: every frame.
- :py:class:`~spdl.io.IndexSampling`, or a plain list of indices: the frames at these indices.
- :py:class:`~spdl.io.TimestampSampling`: the frame displayed at each time (in seconds).

The indices and times can be in any order and repeat. The frames are output in the order given, and
each frame is decoded once, in display order, so the order costs nothing in decoding.
- :py:class:`~spdl.io.ClipSampling`: ``num_clips`` clips of ``frames_per_clip`` frames each,
  placed at random (with a seed, for reproducible clips) or regularly, with frames ``step``
  frames apart.

.. code-block:: python

   packets = spdl.io.demux_video("video.mp4")
   frames = spdl.io.sample_decode_video(packets.clone(), sampling_config=[0, 30, 60])
   frames = spdl.io.sample_decode_video(
       packets.clone(), sampling_config=spdl.io.TimestampSampling([1.0, 2.5])
   )
   # 4 clips of 8 frames, 2 frames apart: 32 frames, clip by clip.
   frames = spdl.io.sample_decode_video(
       packets.clone(), sampling_config=spdl.io.ClipSampling(4, 8, step=2, seed=0)
   )

Each frame is decoded once, also when clips overlap; a frame output several times is a copy.

Resampling and trimming
~~~~~~~~~~~~~~~~~~~~~~~

Every config selects on a timeline, which these common options build:

- ``frame_rate``: ticks at this rate instead of the frames of the video. Frames are dropped or
  repeated to fill the ticks.
- ``frame_selection``: the frame of each tick. ``"displayed"`` (the default) is the frame displayed
  at the tick's time, as :py:class:`~spdl.io.TimestampSampling` selects. ``"nearest"`` is the frame
  that FFmpeg's ``fps`` filter outputs at the tick, so the frames are the same as with
  ``filter_desc="fps=..."``.
- ``start`` and ``end``: keep the frames (or ticks) whose time is at or after ``start`` and before
  ``end`` (seconds).

Indices then count the frames of the timeline, ``step`` counts them too, and with ``frame_rate`` a
time is snapped to the nearest tick. The timeline is computed from the timestamps of the packets,
so only the frames that the ticks use are decoded, and a frame on several ticks is decoded once.

The two values of ``frame_selection`` differ when the ticks fall between frames. For example, for
a video at 10 frames per second (frames at 0.0, 0.1, 0.2, ... seconds) and ``frame_rate=4``
(ticks at 0, 0.25 and 0.5 seconds):

.. list-table::
   :header-rows: 1

   * - Tick
     - ``"displayed"`` (default)
     - ``"nearest"`` (``fps`` filter)
   * - 0 s
     - frame at 0.0 s
     - frame at 0.1 s
   * - 0.25 s
     - frame at 0.2 s
     - frame at 0.3 s
   * - 0.5 s
     - frame at 0.5 s
     - frame at 0.6 s

.. code-block:: python

   # The video at 15 frames per second, the frame displayed at each tick.
   frames = spdl.io.sample_decode_video(
       packets.clone(), sampling_config=spdl.io.AllFrames(frame_rate=15)
   )
   # The same frames as decoding all the frames with filter_desc="fps=15",
   # but only the frames used are decoded and converted.
   frames = spdl.io.sample_decode_video(
       packets.clone(),
       sampling_config=spdl.io.AllFrames(frame_rate=15, frame_selection="nearest"),
   )
   # The frames between 2 and 5 seconds.
   frames = spdl.io.sample_decode_video(
       packets.clone(), sampling_config=spdl.io.AllFrames(start=2.0, end=5.0)
   )
   # 2 clips of 16 frames, 0.1 seconds apart (10 frames per second).
   frames = spdl.io.sample_decode_video(
       packets.clone(),
       sampling_config=spdl.io.ClipSampling(2, 16, policy="regular", frame_rate=10),
   )

Filters
~~~~~~~

Only the selected frames go through ``filter_desc``, each once, in display order. For a filter
that processes each frame on its own, this gives the same frames as filtering the whole video and
selecting. Other filters see only the selected frames, not the video, so their output differs.
They emit a ``UserWarning``, and then run on the selected frames:

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - Kind
     - Filters
     - With sample decoding
   * - Per frame
     - ``format``, ``scale``, ``crop``, ``pad``, ``transpose``, ``hflip``, ``vflip``, ``rotate``,
       ``colorspace``, ``eq``, ``lut*``, ``setsar``, ``setdar``, ``null``, ``copy``, ``setparams``;
       ``fade`` by time (``st``, ``d``) and ``drawtext`` without the frame number
     - Same frames as filtering all and selecting. No warning. The default filter and the
       resizing and cropping of :py:func:`~spdl.io.get_video_filter_desc` are per frame.
   * - Timing
     - ``fps``, ``framestep``, ``select``, ``thumbnail``, ``mpdecimate``, ``trim``, ``setpts``,
       ``minterpolate``, ``reverse``, ``loop``, ``tpad``, telecine
     - Warning. They count and time the selected frames: e.g. ``fps=5`` on frames one second apart
       repeats each about five times. Use ``frame_rate``, ``start`` and ``end`` instead. ``fade`` by
       frame number and ``drawtext`` with the frame number (``%{n}``) count the selected frames
       too.
   * - Temporal
     - Deinterlacing (``yadif``, ``bwdif``), temporal denoising (``hqdn3d``, ``atadenoise``),
       ``tmix``, stabilization (``deshake``)
     - Warning. Neighboring frames are the neighboring selected frames.
   * - Unknown
     - Any other filter
     - Warning, since it may be timing or temporal.

When a filter changes the number of frames, the output is the frames that it outputs, not one frame
per selected index: the frames of a selection with repeated indices or overlapping clips go
through the filter once each, in display order.

.. _sample-decoding-from-source:

Reading only the decoded groups
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Demuxing a video reads all of its packets into memory. For a few frames of a long video, most of
this is not used: one frame of a 5-minute 1080p video needs one group of pictures, but demuxing
reads the whole file (about 300 MB).

In a function fused with :py:func:`~spdl.io.fuse`, ``sample_decode_video(demux_video(src), ...)``
does not read the whole file. Demuxing reads only the metadata of the packets (their timestamps,
positions and sizes), and sample decoding reads only the payloads of the groups that it decodes.
The frames are the same as without fusion.

.. code-block:: python

   @spdl.io.fuse
   def sample(src):
       packets = spdl.io.demux_video(src)
       frames = spdl.io.sample_decode_video(packets, sampling_config=[0, 3000])
       return spdl.io.convert_frames(frames)

   # Reads the metadata, and the groups of frames 0 and 3000 only.
   buffer = sample("video.mp4")

This applies when the whole video stream is demuxed (no time window or bit-stream filter), the
demuxer is closed, and sample decoding is the only use of the packets other than their metadata
(e.g. ``codec``). Packets that other operations use (e.g. ``clone()`` or another decoding), or
whose values Python needs before sample decoding (e.g. ``len(packets)`` in a condition), are
demuxed in full.

Only MP4 and MOV files with a complete sample index skip the payloads. All other sources are
demuxed in full, as without fusion. These include other containers (e.g. MPEG-TS and Matroska),
fragmented MP4, edit lists that drop or repeat samples, encrypted samples, codecs for which
demuxing parses the payloads (other than H.264, HEVC and VP9), URLs, and local files on Windows.
For short videos, the difference is small, since most of the file is decoded anyway.

Deprecated arguments
~~~~~~~~~~~~~~~~~~~~

The positional ``indices`` of :py:func:`~spdl.io.sample_decode_video` still works, with a
``DeprecationWarning``: ``sample_decode_video(packets, indices)`` is
``sample_decode_video(packets, sampling_config=indices)``.

Decoding to Different Color Formats
------------------------------------

The ``spdl.io`` module supports decoding images and videos into various color formats beyond RGB,
including YUV420p, NV12, and other pixel formats supported by FFmpeg.

**Example: Decode to YUV420p:**

.. code-block:: python

   import spdl.io

   # Decode video in YUV420p format
   buffer = spdl.io.load_video(
       "video.mp4",
       filter_desc=spdl.io.get_video_filter_desc(
           scale_width=224,
           scale_height=224,
           pix_fmt="yuv420p"  # Keep in YUV420p format
       )
   )
   tensor = spdl.io.to_torch(buffer)
   # tensor.shape: (num_frames, 1, height * 3 // 2, width)
   # YUV420p has Y plane at full resolution and U/V planes at half resolution

**Example: Decode image to NV12:**

.. code-block:: python

   import spdl.io

   # Decode image in NV12 format
   buffer = spdl.io.load_image(
       "image.jpg",
       filter_desc=spdl.io.get_video_filter_desc(
           scale_width=224,
           scale_height=224,
           pix_fmt="nv12"  # NV12 format (Y plane + interleaved UV plane)
       )
   )
   array = spdl.io.to_numpy(buffer)
   # array.shape: (1, height * 3 // 2, width)

**Common pixel formats:**

- ``"rgb24"`` - RGB with 8 bits per channel (default for images/videos)
- ``"bgr24"`` - BGR with 8 bits per channel
- ``"yuv420p"`` - YUV 4:2:0 planar format
- ``"nv12"`` - YUV 4:2:0 with interleaved UV plane
- ``"gray"`` - Grayscale (single channel)

For a complete list of supported pixel formats, see the
`FFmpeg Pixel Formats documentation <https://ffmpeg.org/doxygen/trunk/pixfmt_8h.html>`_.

Performance Considerations
--------------------------

While this multi-stage design provides great flexibility and features, it comes with overhead due to the complexity of FFmpeg-based processing.
For certain formats, specialized libraries or direct byte manipulation can be significantly faster.

For example, WAV format stores raw audio samples without compression. Instead of going through the full demux-decode-filter-convert process,
it's more efficient to simply reinterpret the incoming bytes directly as an array.

**In SPDL:** :py:func:`spdl.io.load_wav` is optimized for this use case and bypasses the full FFmpeg-based process for better performance when working with WAV files.

When choosing between :py:func:`spdl.io.load_audio` and :py:func:`spdl.io.load_wav`:

- Use :py:func:`spdl.io.load_wav` for WAV files when you need maximum performance and don't require complex preprocessing
- Use :py:func:`spdl.io.load_audio` when you need:

  - Support for multiple formats (MP3, FLAC, AAC, etc.)
  - Complex filtering and preprocessing
  - Timestamp-based seeking
  - Consistent API across different formats
