Installation
============

From PyPI
---------

.. code-block::

   pip install spdl

The `spdl` package is the top-level package for installing the component libraries.
You can install the component libraries separately.

- `pip install spdl-core` for pipeline constructions. This is a pure-Python package.
- `pip install spdl-io` for I/O processing. This package contains extension modules written in C++.

From source
-----------

To install SPDL, you need ``uv``.
Please check out `the official documentation <https://docs.astral.sh/uv>`_
for the installation instruction.

The following command will build and install ``spdl`` Python package.

.. code-block::

   uv pip install . -v

.. note::

   Make sure to use ``-v`` to see the log from the actual build process.
   The build front end by default hides the log of build process.

The build process first downloads/builds/installs some third-party
dependencies, then it builds SPDL and its binding code.

Build can be customized through the environment variables;

- ``SPDL_USE_CUDA=1``: Enable CUDA integration, such as background data transfer.
- ``SPDL_USE_NVCODEC=1``: Enable
  `NVIDIA VIDEO CODEC <https://developer.nvidia.com/video-codec-sdk>`_
  integration, i.e. GPU video decoder and direct CUDA memory placement
- ``SPDL_USE_NVJPEG=1``: Enable GPU JPEG decoding with nvJPEG. It needs the
  headers of nvJPEG at build time. It is used by the separate libraries
  ``libspdl_nvjpeg`` and ``_spdl_nvjpeg``
  (see :ref:`GPU JPEG decoding <installation-nvjpeg>`).
- ``SPDL_LINK_STATIC_NVJPEG=1``: Link nvJPEG statically on Linux
  (``libnvjpeg_static.a`` and ``libculibos.a`` of the CUDA Toolkit). Then
  ``libspdl_nvjpeg`` does not need the nvJPEG library at run time, and it does
  not export the symbols of nvJPEG. The Linux CUDA wheels are built with it.
- ``SPDL_USE_ROCM=1``: Enable the AMD GPU video decoder
  (:py:func:`spdl.io.rocm_video_decoders`). It needs the HIP SDK and rocDecode's
  headers at build time (ROCm, or TheRock's ``rocm-sdk-devel``), and links the
  HIP runtime; rocDecode, libva and Mesa's VA-API driver are loaded at run
  time. Build it for the ROCm major version of the PyTorch it is used with.
- ``SPDL_USE_WEBP=0``: Build without
  `libwebp <https://developers.google.com/speed/webp>`_. By default, the build
  downloads libwebp and links its decoder and encoder statically into the
  separate library ``libspdl_webp``. SPDL decodes still WebP images with it
  instead of FFmpeg's WebP decoder, and :py:func:`spdl.io.encode_webp_image` and
  :py:func:`spdl.io.save_webp_image` encode with it. Without libwebp, these two
  functions raise ``RuntimeError``.
- ``SPDL_USE_SYSTEM_LIBWEBP=1``: With ``SPDL_USE_WEBP``, link the libwebp of
  the environment (for example, conda-forge ``libwebp``) instead of building it.
- ``SPDL_USE_TRACING=1``: Enable `Perfetto <https://perfetto.dev/>`_
  integration for performance profiling.
- ``SPDL_USE_FFMPEG_VERSION``: Specify the version of FFmpeg you want to use
  to reduce the build time. By default, SPDL compiles against FFmpeg 4, 5, 6 and 7,
  and pick available one at run time.

See `setup.py <https://github.com/facebookresearch/spdl/blob/main/packaging/spdl_io/setup.py>`_
for the up-to-date available options.

To rebuild the extension module of SPDL IO, you can do the following.

.. code-block::

   uv pip uninstall spdl_io
   uv pip install -v --no-cache --refresh --upgrade .

Requirements
------------

* Supported OS: Linux (aarch64, x64), macOS, Windows

* Build requirements
    - C++20 compiler with `std::format` support (Tested on GCC 14 and Clang 17)
    - CMake, Ninja
    - (Optional) CUDA Toolkit
    - (Optional) ROCm SDK, for the AMD GPU video decoder (Linux x64)

* Runtime Requirements and dependencies
    - Python 3.11+
    - (Optional) FFmpeg 4 to 9, visible to the dynamic linker. Media decoding
      and encoding need it, including the GPU decoders; some functions work
      without it.
    - NumPy, for ``spdl-io`` (``spdl-core`` has no dependencies)
    - (Optional) PyTorch, Numba, JAX: imported only when you call the
      functions that use them
    - (Optional) CUDA runtime
    - (Optional) nvJPEG, for GPU JPEG decoding (see
      :ref:`GPU JPEG decoding <installation-nvjpeg>`)
    - (Optional) HIP runtime, rocDecode, libva and Mesa's VA-API driver, for
      the AMD GPU video decoder (see :ref:`AMD GPUs <installation-amd-gpus>`)

.. _installation-nvjpeg:

GPU JPEG decoding (nvJPEG)
--------------------------

:py:func:`spdl.io.decode_image_nvjpeg`, :py:func:`spdl.io.load_image_batch_nvjpeg`
and :py:func:`spdl.io.cuda_jpeg_decoders` decode JPEG images on NVIDIA GPUs with
nvJPEG.

* The Linux CUDA wheels include nvJPEG (linked statically). Nothing more is
  necessary.
* The Windows CUDA wheels do not include nvJPEG. It is used only by the
  extension module ``_spdl_nvjpeg``, which SPDL imports when it decodes the
  first image. So the other functions of SPDL work without it.
* On Windows, or for a build from source without ``SPDL_LINK_STATIC_NVJPEG``,
  install nvJPEG of the CUDA major version of SPDL:
  ``pip install "nvidia-nvjpeg==13.*"`` for CUDA 13, or
  ``pip install nvidia-nvjpeg-cu12`` for CUDA 12.
  SPDL finds the library of this package in the same ``site-packages``
  directory. The library of the CUDA Toolkit also works, if it is in the
  search path of the dynamic linker (for example, ``LD_LIBRARY_PATH``).
* On Windows, the pip package installs ``nvjpeg64_13.dll`` in
  ``site-packages\nvidia\cu13\bin\x86_64`` (CUDA 13), and
  ``nvidia-nvjpeg-cu12`` installs ``nvjpeg64_12.dll`` in
  ``site-packages\nvidia\nvjpeg\bin`` (CUDA 12). The CUDA Toolkit has the DLL
  in ``%CUDA_PATH%\bin\x64`` (CUDA 13) or ``%CUDA_PATH%\bin`` (CUDA 12).
  Windows does not use ``PATH`` to find the DLLs of Python extension modules,
  so SPDL adds these directories to the DLL search path
  (``os.add_dll_directory``) before it imports ``_spdl_nvjpeg``.
  To use the DLL in another directory, set ``SPDL_NVJPEG_DLL_DIR`` to that
  directory. Then SPDL adds only that directory.
* If the library is not found, the nvJPEG functions raise ``RuntimeError``
  with the name of the package to install.

.. _installation-amd-gpus:

AMD GPUs (ROCm)
---------------

:py:func:`spdl.io.rocm_video_decoders` decodes H.264, HEVC, VP9 and AV1 video
(8- and 10-bit 4:2:0) on the video decode engines of AMD GPUs, on Linux x64.
It was tested on AMD Instinct MI300X.

* Build: set ``SPDL_USE_ROCM=1`` and make the ROCm SDK (HIP, and the headers of
  rocDecode) visible to CMake, for example with ``ROCM_PATH`` and
  ``CMAKE_PREFIX_PATH``. The SDK can be a ROCm installation or TheRock's
  ``rocm[devel]`` Python package (``rocm-sdk path --root`` prints its root).
  Like PyTorch's ROCm wheels, a build is for one ROCm major version: build
  for the ROCm version of the PyTorch you use it with.
* Run time: install the ROCm runtime from AMD's package index, TheRock's
  ``rocm`` package. The Linux x64 wheels of SPDL are built for ROCm 10.2.

  For example, with Python and FFmpeg from conda-forge:

  .. code-block:: shell

     conda create -n spdl -c conda-forge python=3.14 "ffmpeg=7"
     conda activate spdl
     pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm==10.2.*"
     pip install spdl-io
     export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib"  # for FFmpeg

  The decoder loads the HIP runtime, rocDecode's bitstream parser, libva and
  Mesa's VA-API driver for AMD GPUs from this package (``rocm-sdk-core``),
  else from the system's library paths. If the process has loaded a HIP
  runtime already, for example AMD's ROCm build of PyTorch imported first, the
  decoder uses that one. ``LIBVA_DRIVERS_PATH`` overrides where the VA-API
  driver is looked up.
* :py:func:`spdl.io.utils.built_with_rocm` tells whether the installed SPDL was
  built with the decoder. It loads no GPU runtime.

Dependencies
------------

The libspdl uses the following third party libraries, which are fetched and built automatically during the build process.

* `zlib <https://www.zlib.net/>`_ (`Zlib <https://www.zlib.net/zlib_license.html>`_)
* `nanobind <https://github.com/wjakob/nanobind>`_ (`BSD-3 <https://github.com/wjakob/nanobind/blob/v2.0.0/LICENSE>`_) and its dependency `robin-map <https://github.com/Tessil/robin-map/>`_ (`MIT <https://github.com/Tessil/robin-map/blob/v1.3.0/LICENSE>`_)
* `FFmpeg <https://github.com/FFmpeg/FFmpeg>`_ (`LGPL <https://github.com/FFmpeg/FFmpeg/blob/master/COPYING.LGPLv2.1>`_ †)

.. note::

   **†** FFmpeg is a dual-licensed software. One can choose LGPL or GPL.

   When building ``libspdl``, pre-built LGPL version of FFmpeg library files are
   downloaded and linked against ``libspdl``.
   These FFmpeg library files are compiled in a way that no GPL component is used
   and runtime search path is not hard-coded.
   Therefore, the resulting ``libspdl`` is not obliged to be GPL, and
   users can (need to) provide own FFmpeg library files.

   Users are free to dynamically link GPL or non-distributable version of
   FFmpeg libraries. However, please note that linking a non-LGPL binary might
   change the condition for redistribution of your application.


Optional Dependencies
---------------------

* `libwebp <https://github.com/webmproject/libwebp>`_ (`BSD-3 <https://github.com/webmproject/libwebp/blob/v1.6.0/COPYING>`_,
  with an `additional patent grant <https://github.com/webmproject/libwebp/blob/v1.6.0/PATENTS>`_)

  The decoder and the encoder of libwebp are fetched, built and linked
  statically when SPDL is built with ``SPDL_USE_WEBP`` (the default). The wheels
  include them, and the license files of libwebp are installed with SPDL.
* `Perfetto <https://perfetto.dev/docs/instrumentation/tracing-sdk>`_ (`Apache 2.0 <https://github.com/google/perfetto/blob/v41.0/LICENSE>`_)
* `CUDA Toolkit <https://developer.nvidia.com/cuda-toolkit>`_ †† (`CUDA Toolkit EULA <https://docs.nvidia.com/cuda/eula/index.html>`_) and the following family of libraries covered by the same EULA
    * `nvJPEG <https://docs.nvidia.com/cuda/nvjpeg/index.html>`_
* The header files of `Video Codec SDK <https://gitlab.com/nvidia/video/video-codec-sdk>`_ ††

  The header files of video codec SDK (``nvcuvid.h`` and ``cuviddec.h``),
  which are distributed under MIT license, is used when compiling SPDL with
  hardware video decoder enabled.
* The header files of `rocDecode <https://github.com/ROCm/rocDecode>`_ (`MIT <https://github.com/ROCm/rocDecode/blob/develop/LICENSE>`_) and `libva <https://github.com/intel/libva>`_ (`MIT <https://github.com/intel/libva/blob/master/COPYING>`_)

  They are used when compiling SPDL with the AMD GPU video decoder enabled
  (``SPDL_USE_ROCM``). At run time, the decoder loads rocDecode's bitstream
  parser, libva and Mesa's VA-API driver from ROCm's Python packages or the
  system; they are not distributed with SPDL.

.. raw:: html

   <ul style="list-style-type: '†† ';">
   <li>This software contains source code provided by NVIDIA Corporation.</li>
   </ul>


Building with Free-Threaded Python
----------------------------------

To build SPDL with Free-Threaded Python, the following manual changes are required.
We intend to incorporate these changes in build process, once Python 3.13 and
FT-aware nanobind is released.

1. Add ``FREE_THREADED`` to ``nanobind_add_module``. Please refer to `the doc <https://nanobind.readthedocs.io/en/latest/free_threaded.html>`_.
