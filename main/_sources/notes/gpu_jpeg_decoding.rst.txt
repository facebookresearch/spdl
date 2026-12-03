GPU JPEG Decoding: ``CudaJpegDecoders``
=======================================

SPDL decodes JPEG images on the CPU, and when nvJPEG (the JPEG library of the CUDA toolkit) is available, it can also use nvJPEG for fast decoding on NVIDIA GPUs, which keeps the images on the GPU.
Some GPUs, such as A100, H100 and GB300, have hardware JPEG decoders. In this note, we call them *hardware engines*.
This note describes decoding with the hardware engines.

:py:func:`~spdl.io.cuda_jpeg_decoders` creates a :py:class:`~spdl.io.CudaJpegDecoders` object for one GPU.
Any number of threads can call its :py:meth:`~spdl.io.CudaJpegDecoders.decode` method at the same time.
This note explains the problem that the object solves, how it works, and how to use its output on other CUDA streams.

Two terms are used in the whole note.
A *decoder state* is the set of nvJPEG objects and buffers that one decoding call uses.
A *batched decode* is one nvJPEG call that decodes many images together.
A batched decode sends the images to the hardware engines.

.. note::

   On a GPU without hardware engines, for example T4 or a consumer GPU,
   :py:class:`~spdl.io.CudaJpegDecoders` decodes the images with the CUDA implementation of nvJPEG.
   The decoding runs as CUDA kernels on the GPU,
   and nvJPEG chooses whether the first step (Huffman decoding) runs on the CPU or on the GPU.
   The images are decoded one at a time (with ``nvjpegDecode``), which is slower than the hardware engines.
   The pool of decoder states and the stream rule work the same way.
   The :py:attr:`~spdl.io.CudaJpegDecoders.has_hardware` and :py:attr:`~spdl.io.CudaJpegDecoders.backend` properties tell which decoder is used.

The cost of a decoder state
---------------------------

To decode with the hardware engines, nvJPEG needs a decoder state.
SPDL makes these parts for a decoder state:

- a JPEG state for the hardware engines. When nvJPEG creates this state, it prepares the resources that it uses on the hardware engines;
- a parser, which reads the JPEG headers;
- the setup of the batched decode (``nvjpegDecodeBatchedInitialize``) for the batch size and the pixel format;
- for images that are resized, a decode buffer on the GPU (``cudaMalloc``).

We measured each step of the first call in a new thread with the previous implementation, which kept the decoder states in each thread (see the next section). We used a batch of 16 images of 456x256 without resize.
The values are the median of 9 runs, in ms (lower is better).

.. list-table::
   :header-rows: 1

   * - Step
     - H100: time (ms)
     - GB300: time (ms)
   * - Create the JPEG state for the hardware engines
     - 103.4
     - 89.9
   * - Create the parser
     - 0.002
     - 0.003
   * - Set up the batched decode
     - 0.002
     - 0.002
   * - Parse the 16 headers
     - 0.16
     - 0.12
   * - The first batched decode
     - 2.3
     - 2.3
   * - The whole first call
     - 106.3
     - 92.7
   * - A later call, for comparison
     - 0.80
     - 0.66
   * - Destroy the JPEG state when the thread stops
     - 57.9
     - 76.4

Almost all of the setup is the creation of the JPEG state for the hardware engines.
It does not depend on the image size: with 1920x1080 images, it takes 104.1 ms on H100 and 89.0 ms on GB300.
The decode buffer for resized images (5.6 MB for this batch) takes 0.09 ms to allocate.
The destruction of the JPEG state takes 58 to 77 ms more.
So one new thread costs 164 ms on H100 and 169 ms on GB300, against less than 1 ms for a later call on the same thread.

.. image:: ../_static/data/gpu_jpeg_decoding_setup_cost.png
   :width: 1410px
   :alt: Results of our benchmarks: the cost of the nvJPEG decoder state of one thread, with the previous implementation, a batch of 16 images of 456x256, median of 9 runs. On H100, one new thread costs 164 ms in total: 103 ms to create the decoder state at the first call, about 3 ms to decode the first batch, and 58 ms to destroy the decoder state when the thread stops. A later call on the same thread takes 0.8 ms. On GB300, one new thread costs 169 ms: 90 ms to create, about 3 ms for the first batch, and 76 ms to destroy. A later call takes 0.7 ms.

Separately, the nvJPEG library handle for the hardware engines takes about 530 ms (H100) and 540 ms (GB300) to create, one time for each process (see :ref:`gpu-jpeg-decoding-handle`).

Why the decoder states were kept in each thread
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the previous implementation, each thread created its decoder states at its first call, and kept them until the thread stopped.
SPDL pipelines use long-lived threads, so each thread paid the setup only one time.
After that, a call of 16 small images takes less than 1 ms.

Why this was not the best way
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The life of a decoder state followed the life of its thread. This had these effects:

- Each thread paid the setup one time, and again each time the pipeline or the user code started new threads, for example for a new epoch, a new thread pool, or an executor that replaces its threads. In our benchmark, a new thread for each 10 batches made the throughput 40 to 50 times lower (see :ref:`gpu-jpeg-decoding-results`).
- Each thread kept its own decoder states and buffers in GPU memory and in pinned host memory, also when the thread was idle.
- Threads that take turns could not share decoder states.
- When a thread stopped, its decoder states were destroyed on that thread, at a time that nobody controls. This took 58 to 77 ms.

How ``CudaJpegDecoders`` changes this
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:class:`~spdl.io.CudaJpegDecoders` keeps the decoder states in a pool for each GPU, not in the threads.
Any thread takes an idle decoder state from the pool.
So the number of decoder states follows the number of calls that run at the same time, not the number of threads.
``max_states`` sets a maximum.
Each decoder state is created one time, and destroyed at :py:meth:`~spdl.io.CudaJpegDecoders.shutdown`.

How the object works
--------------------

.. image:: ../_static/data/gpu_jpeg_decoding_architecture.png
   :width: 1240px
   :alt: Any number of caller threads take a decoder state from the pool of the CudaJpegDecoders object of the GPU, and return it at the end of the call; the most recently returned state is taken first. load_image_batch_nvjpeg and decode_image_nvjpeg use the shared object of each GPU. A decoder state has the batched state and its parser, the single-image states, the decode buffer and events. All states use the process-wide nvJPEG library handle. Before a batched decode, the host waits for the work already queued on the stream, and the lock of the GPU lets one batched decode start at a time. The hardware engines of the GPU decode the images into the output buffer, which is allocated with the device_config allocator on its stream.

One object serves one GPU.
It holds a pool of decoder states.
A decoder state has these parts:

- the state of the batched decode and its parser, which reads the JPEG headers;
- two states for the images that the hardware engines do not support, for example progressive JPEG. nvJPEG decodes these images one at a time. The states are created at the first such image;
- the decode buffer (see below);
- CUDA events that mark the end of its GPU work.

The pool
~~~~~~~~

Each call takes an idle decoder state from the pool, and returns it at the end of the call.
The call also returns it when an error occurs.
The call takes the state that was returned most recently.
This state is warm: its buffers already have the size that recent calls needed.
If no state is idle, the call creates a new one.
So the pool grows to the number of calls that run at the same time, and no more.
With ``max_states``, you can set a maximum. At the maximum, a call waits until a state is idle.

.. _gpu-jpeg-decoding-handle:

The library handle
~~~~~~~~~~~~~~~~~~

nvJPEG also has a library handle, which holds the global data of the library.
SPDL creates one handle for each GPU, and all objects of the process share it.
To create the handle for the hardware engines takes about 530 ms on H100 and 540 ms on GB300, one time for each process.
In our measurements, a handle for each object added 20 to 40 ms to the setup, and did not make decoding faster.

The lock for each GPU
~~~~~~~~~~~~~~~~~~~~~

When many threads start batched decodes on one GPU at the same time, they compete inside nvJPEG.
This costs CPU time and does not make decoding faster.
So SPDL lets only one batched decode start at a time on each GPU.
Without this lock, the CPU time per image was 1.6 to 4 times higher in our measurements, with 8 threads.

The wait before the batched decode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A CUDA stream is a queue of GPU work. Work on one stream runs in order.
The hardware engines do not always follow this order.
On H100 and GB300, we saw a hardware engine write the output before the earlier work on the same stream was complete.
This is a problem when the output memory comes from a caching allocator, because the allocator can give memory that earlier work on the stream still uses.

So before each batched decode, the host thread waits until the work that is already on the stream is complete.
The thread sleeps while it waits; it does not use the CPU.

The decode buffer
~~~~~~~~~~~~~~~~~

When you give an output size (``scale_width`` and ``scale_height``), the images that have another size are decoded first into the *decode buffer*. Then they are resized into the output.
The images that already have the output size are decoded directly into the output.
Without an output size, all the images are decoded directly into the output.

The decode buffer belongs to the decoder state.
It grows to the largest batch, in steps of 2 MiB, and does not become smaller before shutdown.
A call uses the buffer again only after the host waits for the event of the previous resize.
So two calls on two different streams can use one state one after the other.
With ``decode_buffer_bytes``, you can set a cap for each state.
A call that needs more memory than the cap uses a temporary buffer from the allocator of its ``device_config``.

The decode buffer does not use the user's allocator.
In our measurements, a buffer that the state keeps was 17% to 22% faster with the default allocator, and the same speed with a caching allocator.

The output
~~~~~~~~~~

The output of each call is allocated with the allocator of the call's ``device_config``, on the stream of the ``device_config``.
The default allocator frees memory with ``cudaFree``, which waits for all the work on the GPU.
A caching allocator, for example PyTorch's, gives better throughput.
With 8 threads and small images, it gave 64% to 84% more images per second in our measurements.

When the state records an event
-------------------------------

A batched decode writes its decoder state while the GPU works.
The next batched decode with the same state must wait until this work is complete.
For this, the state can record a CUDA event after the batched decode, and the next batched decode waits for the event on the host.

The event is necessary only when another batched decode can start before the stream is synchronized:

- between two parts of one call, when the call splits a long batch into parts of ``max_batch_size`` images;
- after the last part, when the call uses ``sync=False``. Then the call returns before the GPU work is complete, and another call can take the state.

With ``sync=True`` (the default), the call waits for the stream before it returns the state. Then no event is necessary after the last part, and the state records none.
This matters for speed. In our first version, the state recorded an event after every batched decode.
With 8 threads and small images on H100 and GB300, this event cost 9% of the throughput.

.. _gpu-jpeg-decoding-streams:

Using the output on another stream
----------------------------------

The output is ordered on the stream of the call's ``device_config``.
If you use the output on the same stream, no more work is necessary.

If you use the output on another stream, you must protect the output before it is freed.
A caching allocator knows only the stream that allocated the memory.
When the output is freed, the allocator can give the memory to the next allocation on that stream immediately, while the other stream still reads it.

There are two correct methods:

- Make the decoding stream wait for the work on the other stream before the output is freed, with ``wait_stream`` or with an event.
- Keep the output until the work on the other stream is complete, for example with ``synchronize`` on the host.

.. code-block:: python

   import spdl.io
   import torch

   decode_stream = torch.cuda.Stream()
   model_stream = torch.cuda.Stream()
   cfg = spdl.io.cuda_config(
       device_index=0,
       stream=decode_stream.cuda_stream,
       allocator=(
           torch.cuda.caching_allocator_alloc,
           torch.cuda.caching_allocator_delete,
       ),
   )
   decoders = spdl.io.cuda_jpeg_decoders(cfg)

   images = spdl.io.to_torch(decoders.decode(jpeg_bytes))
   model_stream.wait_stream(decode_stream)
   with torch.cuda.stream(model_stream):
       result = model(images.float())

   # Before the output is freed, make the decoding stream wait for the model.
   decode_stream.wait_stream(model_stream)
   del images

.. warning::

   ``tensor.record_stream(other_stream)`` does **not** protect an SPDL output.
   The output memory is external to PyTorch, also when it comes from PyTorch's caching allocator, so PyTorch does not track it.
   In our test, the memory went to the next decode while the other stream still read it, and the other stream read the wrong images.
   With ``wait_stream`` before the free, or with a host synchronization, the images were correct.

Use ``sync=False`` only when you use the output on the same stream, or when you follow the rule above.

Shutdown and fork
-----------------

:py:meth:`~spdl.io.CudaJpegDecoders.shutdown` frees the decoder states.
By default, it waits for the calls that run. With ``wait=False``, the states of the calls that run are freed when those calls complete.
Later calls raise ``RuntimeError``. A second ``shutdown`` does nothing.
The object is also a context manager, and an exit hook shuts down the objects that are still alive before the interpreter stops.

CUDA cannot be used in a child process that ``fork`` creates.
The object records the process that created it.
In a child process, its calls raise ``RuntimeError``, and its destructor does not call CUDA: it leaves the memory to the operating system.

The functions of the previous API
---------------------------------

:py:func:`~spdl.io.load_image_batch_nvjpeg` and :py:func:`~spdl.io.decode_image_nvjpeg` stay, and their output does not change.
They use an object that SPDL shares for each GPU.
SPDL creates this object at the first call, and does not free it before the process exits, because the CUDA runtime can be unloaded before.
So these functions also do no setup in new threads.

.. _gpu-jpeg-decoding-training:

Decoding during training
------------------------

When the images are decoded on the GPU that also trains the model, the decoding takes some of the GPU from the training.
We measured how much, on H100 and GB300.
A training workload ran on its own CUDA stream in one thread, and the decoders ran in other threads of the same process.
The training workloads were:

- **bf16 GEMM**: matrix multiplications of 8192x8192 matrices in bfloat16.
- **fp8 GEMM**: the same in float8 (``torch._scaled_mm``).
- **Transformer layer**: the forward and backward pass of PyTorch's ``TransformerEncoderLayer`` (1024 features, 16 heads, 4096 hidden features, batches of 32 sequences of 512 tokens), in bfloat16.

The images were JPEG images of 320x144 (quality 95, 4:4:4), decoded in batches of 512 by 2 threads.
"Max" means that the threads decode as fast as they can. This is the worst case for the training.
"2,000 images/s" means that the threads decode at that fixed rate, which is enough for many training jobs. The decoders kept this rate in all the measurements.
"2 SMs reserved" means that the training leaves 2 of the GPU's compute units (SMs) for other work, with ``torch._C._set_sm_carveout_experimental(2)``, an experimental PyTorch API.

The table shows the change of the training throughput, in % of the throughput without decoding (higher is better). Each value is the median of 3 runs of 30 seconds.
Without decoding, the training throughput changed between runs by up to 1.2% for the bf16 GEMM on H100, and by up to 0.7% for the others, so smaller differences are not significant.
A dash marks a value that we do not report, because it did not agree with the other measurements.

.. list-table:: Change of the training throughput while decoding JPEG images (%, higher is better)
   :header-rows: 1

   * - GPU
     - Training
     - No decoding, 2 SMs reserved
     - Hardware, max
     - Hardware, 2,000 images/s
     - Hardware, max, 2 SMs reserved
     - ``"gpu_hybrid"``, max
     - ``"gpu_hybrid"``, 2,000 images/s
   * - H100
     - bf16 GEMM
     - -0.9
     - -0.8
     - -0.7
     - -0.9
     - -26.7
     - -2.3
   * - H100
     - fp8 GEMM
     - +0.5
     - +0.5
     - +0.3
     - +0.9
     - -1.8
     - -
   * - H100
     - Transformer layer
     - -0.6
     - -5.7
     - -0.8
     - -4.8
     - -37.3
     - -2.9
   * - GB300
     - bf16 GEMM
     - -0.4
     - -1.0
     - -0.3
     - -1.1
     - -19.5
     - -1.7
   * - GB300
     - fp8 GEMM
     - 0.0
     - -1.6
     - -0.2
     - -1.3
     - -18.5
     - -1.5
   * - GB300
     - Transformer layer
     - -0.3
     - -10.3
     - -0.6
     - -10.3
     - -51.5
     - -2.9

The decoding rate at "max", in images per second (higher is better), in the same runs:

.. list-table:: Decoding rate while training (images/s, higher is better)
   :header-rows: 1

   * - GPU
     - Training
     - Hardware
     - Hardware, 2 SMs reserved
     - ``"gpu_hybrid"``
   * - H100
     - bf16 GEMM
     - 3,743
     - 13,962
     - 27,949
   * - H100
     - fp8 GEMM
     - 2,415
     - 7,083
     - 21,297
   * - H100
     - Transformer layer
     - 12,816
     - 14,347
     - 28,107
   * - GB300
     - bf16 GEMM
     - 11,948
     - 11,957
     - 31,830
   * - GB300
     - fp8 GEMM
     - 21,031
     - 21,019
     - 29,791
   * - GB300
     - Transformer layer
     - 44,178
     - 44,104
     - 44,169

What these numbers show:

- Use the hardware backend during training. At 2,000 images/s, it took at most 0.8% of the training throughput. The ``"gpu_hybrid"`` backend took 1.5% to 2.9% at the same rate, and up to 52% at its maximum rate, because it decodes with the compute units.
- On H100, the hardware decoding is slow while a GEMM runs (3,743 images/s with the bf16 GEMM).
  Each image needs a little work on the compute units, and the GEMM kernels keep all of them until they complete.
  Reserve 2 SMs on the training side: then the hardware decoding was 3.7 times faster with the bf16 GEMM (13,962 images/s) and 2.9 times faster with the fp8 GEMM (7,083 images/s), and the training throughput changed by about the same amount as with the reservation alone (-0.9% and +0.9%), which is within the noise.
- On GB300, the hardware decoding is not slowed down this way, and reserving SMs does not change it.
- Decoding at the maximum rate costs more training throughput than decoding at the rate that the training needs. If the decoding is faster than the training needs, limit the rate, for example with the number of decoding threads or of batches in flight.

.. _gpu-jpeg-decoding-results:

Results of our benchmarks
-------------------------

We compared the previous implementation (decoder states in each thread) with :py:class:`~spdl.io.CudaJpegDecoders` (the pool).
The setup:

- Synthetic baseline JPEG images (4:2:0, quality 90), batches of 16 images, no resize.
- 8 threads call :py:func:`~spdl.io.load_image_batch_nvjpeg` with a caching allocator.
- "Long-lived threads" live for the whole measurement. "New threads" start a new thread for each 10 batches.
- On each GPU, the two implementations ran one after the other on the same machine. Median of 3 rounds of 5 seconds.
- The two implementations give the same output, bit for bit.

The two GPUs differ in generation and in their hardware engines, so compare the implementations on one GPU, not the GPUs.

.. image:: ../_static/data/gpu_jpeg_decoding_benchmark.png
   :width: 1000px
   :alt: Results of our benchmarks, in images per second, with 8 threads, batches of 16 images and a caching allocator. With long-lived threads, the previous implementation and CudaJpegDecoders have the same throughput on H100 and GB300, at 456x256 and 1920x1080. With a new thread for each pass, the previous implementation falls to 728 to 840 images per second, and CudaJpegDecoders keeps its throughput: 33,774 (H100) and 40,985 (GB300) at 456x256, 2,619 (H100) and 3,232 (GB300) at 1920x1080.

H100:

.. list-table::
   :header-rows: 1

   * - Image size
     - Threads
     - Previous: images/s (higher is better)
     - ``CudaJpegDecoders``: images/s (higher is better)
   * - 456x256
     - Long-lived threads
     - 34,093
     - 33,574
   * - 456x256
     - New threads
     - 840
     - 33,774
   * - 1920x1080
     - Long-lived threads
     - 2,618
     - 2,617
   * - 1920x1080
     - New threads
     - 728
     - 2,619

GB300:

.. list-table::
   :header-rows: 1

   * - Image size
     - Threads
     - Previous: images/s (higher is better)
     - ``CudaJpegDecoders``: images/s (higher is better)
   * - 456x256
     - Long-lived threads
     - 41,368
     - 41,427
   * - 456x256
     - New threads
     - 826
     - 40,985
   * - 1920x1080
     - Long-lived threads
     - 3,231
     - 3,226
   * - 1920x1080
     - New threads
     - 764
     - 3,232

With long-lived threads, the two implementations have the same speed.
With new threads, the previous implementation spends most of its time on setup, and the pool does not.
The first call in a new thread took 91 to 122 ms with the previous implementation, and 0.9 to 8.9 ms with the pool, the same as a later call.
