# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Implement mechanism to load extension module `libspdl`.

It abstracts away the selection of FFmpeg version, and provide
lazy access to the module so that the module won't be loaded until
it's used by user code.
"""

import copyreg
import hashlib
import importlib
import importlib.resources
import importlib.util
import logging
import os
import pkgutil
import shutil
import stat
import sys
import tempfile
import threading
from collections.abc import Callable
from functools import wraps
from types import ModuleType

_LG: logging.Logger = logging.getLogger(__name__)

__all__ = [
    "_libspdl",
    "_libspdl_cuda",
    "_libspdl_nvjpeg",
    "_libspdl_rocm",
    "_archive",
    "_spdl_core",
    "_wav",
]


def __dir__() -> list[str]:
    return sorted(__all__)


def __getattr__(name: str) -> ModuleType:
    if name == "_libspdl":
        from spdl.io._internal.import_utils import _LazilyImportedModule

        return _LazilyImportedModule(name, _import_libspdl)

    if name == "_libspdl_cuda":
        from spdl.io._internal.import_utils import _LazilyImportedModule

        return _LazilyImportedModule(name, _import_libspdl_cuda)

    if name == "_libspdl_nvjpeg":
        from spdl.io._internal.import_utils import _LazilyImportedModule

        return _LazilyImportedModule(name, _import_libspdl_nvjpeg)

    if name == "_libspdl_rocm":
        from spdl.io._internal.import_utils import _LazilyImportedModule

        return _LazilyImportedModule(name, _import_libspdl_rocm)

    if name == "_archive":
        import spdl.io.lib._archive

        return spdl.io.lib._archive

    if name == "_spdl_core":
        return importlib.import_module(f"{__package__}._spdl_core")

    if name == "_wav":
        import spdl.io.lib._wav

        return spdl.io.lib._wav

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _load_once(load: Callable[[], ModuleType]) -> Callable[[], ModuleType]:
    """Cache the module ``load`` returns, like ``functools.cache``, across threads.

    Threads that call it before the first load completes wait for that load
    instead of loading again. Once loaded, calls return the module without
    taking the lock. A failed load is not cached: the next call loads again.
    """
    lock = threading.Lock()
    loaded: list[ModuleType] = []

    @wraps(load)
    def wrapper() -> ModuleType:
        if loaded:
            return loaded[0]
        with lock:
            if not loaded:
                loaded.append(load())
        return loaded[0]

    return wrapper


# The FFmpeg major versions an extension can be built for (``_spdl_ffmpeg<N>``),
# newest first, then the build for a single FFmpeg (``_spdl_ffmpeg``).
_FFMPEG_EXTENSIONS: tuple[str, ...] = (
    *(f"_spdl_ffmpeg{v}" for v in range(9, 3, -1)),
    "_spdl_ffmpeg",
)


def _find_ffmpeg_extensions() -> list[str]:
    # `importlib.util.find_spec` asks the importers, without listing the
    # package's resources: in a zip archive, listing them parses the
    # archive's whole central directory.
    libs = []
    for name in _FFMPEG_EXTENSIONS:
        lib = f"{__package__}.{name}"
        try:
            if importlib.util.find_spec(lib) is not None:
                libs.append(lib)
        except (ImportError, ValueError):
            continue
    return libs


@_load_once
def _import_libspdl() -> ModuleType:
    # Newer FFmpeg first
    libs = _find_ffmpeg_extensions()
    err_msgs = {}
    for lib in libs:
        _LG.debug("Importing %s", lib)
        try:
            ext = importlib.import_module(lib)
        except Exception as err:
            _LG.debug("Failed to import %s.", lib, exc_info=True)
            err_msgs[lib] = str(err)
            continue

        try:
            ext.init_glog(sys.argv[0])
        except Exception:
            _LG.debug("Failed to initialize Google logging.", exc_info=True)

        try:
            ext.set_ffmpeg_log_level(8)
        except Exception:
            _LG.debug("Failed to set FFmpeg log level.", exc_info=True)

        try:
            ext.register_avdevices()
        except Exception:
            _LG.debug("Failed to register avdevices.", exc_info=True)

        _register_pickle(ext)
        return ext

    msg = ", ".join(f'"{k}: {v}"' for k, v in err_msgs.items())
    msg = (
        f"Failed to import libspdl. {msg} "
        "Enable DEBUG logging to see details about the failure. "
    )
    raise RuntimeError(msg)


# These thin module-level functions are the targets the copyreg reducers below
# pickle by reference (a nanobind static method is not itself picklable by
# reference, so the reducer cannot point at it directly). They delegate to the
# public ``Packets.deserialize`` static method, the single deserialization entry
# point shared with the memory-arena offload path.
def _deserialize_audio_packets(data: bytes):  # type: ignore[no-untyped-def]
    return _import_libspdl().AudioPackets.deserialize(data)


def _deserialize_video_packets(data: bytes):  # type: ignore[no-untyped-def]
    return _import_libspdl().VideoPackets.deserialize(data)


def _deserialize_image_packets(data: bytes):  # type: ignore[no-untyped-def]
    return _import_libspdl().ImagePackets.deserialize(data)


def _register_pickle(ext: ModuleType) -> None:
    def _reduce_audio(obj):  # type: ignore[no-untyped-def]
        return _deserialize_audio_packets, (obj.__getstate__(),)

    def _reduce_video(obj):  # type: ignore[no-untyped-def]
        return _deserialize_video_packets, (obj.__getstate__(),)

    def _reduce_image(obj):  # type: ignore[no-untyped-def]
        return _deserialize_image_packets, (obj.__getstate__(),)

    copyreg.pickle(ext.AudioPackets, _reduce_audio)
    copyreg.pickle(ext.VideoPackets, _reduce_video)
    copyreg.pickle(ext.ImagePackets, _reduce_image)


@_load_once
def _import_libspdl_cuda() -> ModuleType:
    # The CUDA extension does not depend on FFmpeg, so there is one build.
    lib = f"{__package__}._spdl_cuda"
    _LG.debug("Importing %s", lib)
    try:
        ext = importlib.import_module(lib)
    except Exception as err:
        _LG.debug("Failed to import %s.", lib, exc_info=True)
        raise RuntimeError(
            f'Failed to import libspdl_cuda. "{lib}: {err}" '
            "Enable DEBUG logging to see details about the failure. "
        ) from err

    try:
        ext.init()
    except Exception:
        _LG.debug("Failed to initialize.", exc_info=True)

    return ext


@_load_once
def _import_libspdl_nvjpeg() -> ModuleType:
    # Without nvJPEG support, `_spdl_nvjpeg` is not built. Tell it, instead of
    # telling to install nvJPEG.
    if not importlib.import_module(f"{__package__}._spdl_core").built_with_nvjpeg():
        raise RuntimeError("SPDL is not built with NVJPEG support.")
    # The nvJPEG extension uses the CUDA types of `_spdl_cuda`.
    _import_libspdl_cuda()
    lib = f"{__package__}._spdl_nvjpeg"
    _LG.debug("Importing %s", lib)
    try:
        return importlib.import_module(lib)
    except Exception as err:
        _LG.debug("Failed to import %s.", lib, exc_info=True)
        raise RuntimeError(
            f'Failed to import libspdl_nvjpeg. "{lib}: {err}" '
            "GPU JPEG decoding needs nvJPEG and NPP of the CUDA major version "
            'of SPDL: `pip install "nvidia-nvjpeg==13.*" "nvidia-npp==13.*"` '
            "for CUDA 13 (`nvidia-nvjpeg-cu12 nvidia-npp-cu12` for CUDA 12), "
            "or the CUDA Toolkit in the search path of the dynamic linker."
        ) from err


def _package_dir(name: str) -> str | None:
    # Locates a package without importing it.
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if spec.origin is None:
        # A namespace package, e.g. one of only resources.
        locations = list(spec.submodule_search_locations or [])
        return locations[0] if locations else None
    return os.path.dirname(spec.origin)


def _package_root(name: str) -> str | None:
    """The directory of a package of runtime files. A package imported from a
    zip archive (e.g. a zip-style PAR) is first copied out of it, keeping its
    layout, since the dynamic linker loads only files."""
    d = _package_dir(name)
    if d is None or os.path.isdir(d):
        return d
    try:
        return _extract(importlib.resources.files(name), d)
    except (OSError, ModuleNotFoundError):
        _LG.debug("Failed to extract %s.", name, exc_info=True)
        return None


def _check_private(path: str) -> None:
    """Raise unless ``path`` is a directory (not a symlink) of this user that
    no one else can write: the libraries in it are loaded."""
    st = os.lstat(path)
    if (
        not stat.S_ISDIR(st.st_mode)
        or st.st_uid != os.getuid()
        or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    ):
        raise OSError(f"{path} is not a private directory of this user.")


def _extract(root: "importlib.resources.abc.Traversable", origin: str) -> str:
    # Keyed by the archive file, so that a rebuilt archive is extracted again.
    archive = origin
    while not os.path.isfile(archive):
        parent = os.path.dirname(archive)
        if parent == archive:
            raise OSError(f"No archive contains {origin}.")
        archive = parent
    st = os.stat(archive)
    ident = f"{origin}:{st.st_size}:{st.st_mtime_ns}"
    key = hashlib.sha256(ident.encode()).hexdigest()[:16]
    base = os.path.join(tempfile.gettempdir(), f"spdl-{os.getuid()}")
    try:
        os.mkdir(base, 0o700)
    except FileExistsError:
        pass
    _check_private(base)
    dst = os.path.join(base, key)
    if os.path.lexists(dst):
        _check_private(dst)
        return dst
    tmp = tempfile.mkdtemp(dir=base)

    def copy(src: "importlib.resources.abc.Traversable", out: str) -> None:
        for entry in src.iterdir():
            path = os.path.join(out, entry.name)
            if entry.is_dir():
                os.makedirs(path, exist_ok=True)
                copy(entry, path)
            elif not entry.name.startswith("__init__."):
                with open(path, "wb") as f:
                    f.write(entry.read_bytes())
                os.chmod(path, 0o700)

    try:
        copy(root, tmp)
        os.rename(tmp, dst)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if not os.path.lexists(dst):
            raise
        # Another process extracted it first.
        _check_private(dst)
    return dst


def _rocm_runtime_dirs() -> tuple[list[str], list[str]]:
    """Where to look for libva and rocDecode before the system: packages that
    ship TheRock's runtime in its layout (``lib/``, ``lib/rocm_sysdeps/lib/``):
    TheRock's ``rocm-sdk-core`` (``_rocm_sdk_core*``), or the fbcode build's
    ``therock_rocdecode``."""
    # The package name may carry a suffix (``_rocm_sdk_core*``).
    names = sorted(
        m.name for m in pkgutil.iter_modules() if m.name.startswith("_rocm_sdk_core")
    )
    names.append("therock_rocdecode")
    roots = [d for d in map(_package_root, names) if d is not None]
    va = [os.path.join(r, "lib", "rocm_sysdeps", "lib") for r in roots]
    rocdecode = [os.path.join(r, "lib") for r in roots]
    return va, rocdecode


@_load_once
def _import_libspdl_rocm() -> ModuleType:
    # The ROCm extension does not depend on FFmpeg, so there is one build
    # (for the ROCm major version of the HIP runtime it links).
    lib = f"{__package__}._spdl_rocm"
    _LG.debug("Importing %s", lib)
    try:
        ext = importlib.import_module(lib)
    except Exception as err:
        _LG.debug("Failed to import %s.", lib, exc_info=True)
        raise RuntimeError(
            f'Failed to import libspdl_rocm. "{lib}: {err}" '
            "Enable DEBUG logging to see details about the failure. "
        ) from err

    ext.init(*_rocm_runtime_dirs())
    return ext
