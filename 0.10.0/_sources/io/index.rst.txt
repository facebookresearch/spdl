IO Module
=========

The ``spdl.io`` module is a stand-alone module that implements efficient loading of data into array formats.

It is mainly designed for AI training/inference running in the cloud.
It supports converting various data formats in byte strings (downloaded from remote storage)
into array format, and transferring it to GPU without interrupting the model computation on GPU.
The following diagram illustrates this workflow:

.. mermaid::

   flowchart
      subgraph C[Compute Node]
        direction LR
        b(Binary String&#10&#40video, audio, image, NumPy etc...&#41)
        c(CPU array)

        subgraph G[GPU]
            g(GPU array)
        end

        b e1@<==> |<b>Decoding</b>| c
        c e2@<==> |<b>Transfer</b>| g

        e1@{ animation: slow }
        e2@{ animation: slow }
      end

In the decoding step, the module can decode images and videos into various color formats
(RGB, YUV420p, NV12, etc.) to support different use cases and optimize memory usage for specific applications.
See :doc:`color_space` for the supported pixel formats and how to select them.

Which function to use
---------------------

For most tasks, one high-level function loads the data in one call. The
function reads the source (a file path or the data in memory), decodes it and
returns a buffer. A buffer is an object that holds the decoded data in one
block of memory. You can convert it to a NumPy array with
:py:func:`~spdl.io.to_numpy` or to a PyTorch tensor with
:py:func:`~spdl.io.to_torch`, without a copy. To move the tensors to the GPU,
use :py:func:`~spdl.io.transfer_tensor_h2d`. It copies the tensors on a
dedicated CUDA stream, so when you call it in a background thread, the copy
runs at the same time as the model computation.

The following table shows the function to use for each task.

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Task
     - Function
     - Guide
   * - Load an image on the CPU
     - :py:func:`~spdl.io.load_image`, or :py:func:`~spdl.io.load_image_batch`
       for a batch of images resized to one size
     - :doc:`basic`
   * - Decode JPEG images on an NVIDIA GPU
     - :py:func:`~spdl.io.cuda_jpeg_decoders`, or
       :py:func:`~spdl.io.load_image_batch_nvjpeg` for one batch
     - :doc:`gpu_decoding`
   * - Load audio
     - :py:func:`~spdl.io.load_audio`, or :py:func:`~spdl.io.load_wav` for WAV
       files
     - :doc:`basic`
   * - Load a video on the CPU
     - :py:func:`~spdl.io.load_video`, or
       :py:func:`~spdl.io.sample_decode_video` for selected frames
     - :doc:`basic`, :ref:`decoding-selected-frames`
   * - Decode video on an NVIDIA GPU
     - :py:func:`~spdl.io.cuda_video_decoders`, which creates a
       :py:class:`~spdl.io.CudaVideoDecoders`
     - :doc:`gpu_decoding`
   * - Decode video on an AMD GPU
     - :py:func:`~spdl.io.rocm_video_decoders`, which creates a
       :py:class:`~spdl.io.RocmVideoDecoders`
     - :py:func:`~spdl.io.rocm_video_decoders`
   * - Load NumPy arrays (NPY and NPZ)
     - :py:func:`~spdl.io.load_npy`, :py:func:`~spdl.io.load_npz`
     - :doc:`numpy_arrays`
   * - Read the files of a TAR archive
     - :py:func:`~spdl.io.iter_tarfile`
     - :py:func:`~spdl.io.iter_tarfile`
   * - Move tensors to the GPU in the background
     - :py:func:`~spdl.io.transfer_tensor_h2d`
     - :py:func:`~spdl.io.transfer_tensor_h2d`
   * - Decode into memory that you allocated
     - The ``storage`` argument of :py:func:`~spdl.io.load_image`,
       :py:func:`~spdl.io.load_image_batch`, :py:func:`~spdl.io.load_video`,
       :py:func:`~spdl.io.load_audio` and :py:func:`~spdl.io.load_wav`
     - :ref:`io-storage`

The high-level functions are also the fastest way to load data, because they
take fast paths that a chain of low-level calls does not take. Each call runs
as one native call, and the recorded program is cached, so the call waits for
the Python global interpreter lock (GIL) only once (see :doc:`fusion`). In
this native call, SPDL decodes images and video straight into the output
buffer, so it does not keep the decoded frames and then copy them.

In addition, the functions skip work that a single image or clip does not
need. How they do this depends on the format, and on the step of the work:

- When SPDL opens the source, it does not run the stream probe of FFmpeg for
  single JPEG and PNG images. It reads a single JPEG image or a FLAC file in
  memory as one packet.
- When SPDL decodes the data, each thread keeps its JPEG decoder and uses it
  again for the next image. SPDL decodes common PNG images with its own
  decoder, and WebP images with libwebp, when the output is the default RGB24.

The low-level functions also open the source in these ways, and also keep the
JPEG decoder. But the PNG decoder works only when SPDL decodes straight into
the output buffer, which needs a fused call, and only
:py:func:`~spdl.io.load_image` uses libwebp. So, use the low-level functions
for control, not for speed.

The pages in the first group show how to use the high-level functions:
loading on the CPU, decoding on the GPU, loading NumPy arrays, and fusing your
own loading functions.

.. toctree::
   :maxdepth: 2
   :caption: Using the high-level functions

   basic
   gpu_decoding
   numpy_arrays
   fusion

The pages in the second group are for the cases where you need that control.
They explain how decoding works, and the low-level functions that give the
control. Examples are custom filters, other pixel formats, decoding a long
video in parts, encoding, and the details of the hardware video decoder.

.. toctree::
   :maxdepth: 2
   :caption: Details

   decoding_overview
   packets_frames_concepts
   filtering
   color_space
   advanced_filtering
   streaming_decoding
   nvdec_details
   encoding
   ffmpeg_cheatsheet
