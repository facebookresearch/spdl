# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Implement :py:func:`fuse`, which executes SPDL IO functions in one native call.

While the fused function runs, sources (paths and byte buffers) are
symbolic values, and SPDL IO calls and attribute accesses on their results
are recorded as operations of a native program (:py:class:`_Graph`).
The program is executed when Python needs its results (:py:class:`_LazyGraph`),
which is usually only when the function returns. When a call ran as one
native call, the next call with the same argument structure traces the
function, and the traced program (:py:class:`_Program`) is reused afterwards
without executing the function.
"""

__all__ = [
    "fuse",
    "_active_graph",
    "_actual",
    "_fallback",
    "_is_symbol",
    "_record_open_source",
    "_suspend",
    "_unwrap_frames",
    "_unwrap_materialized",
    "_is_traced",
    "_packets_info",
    "_record_open",
    "_record_bsf",
    "_record_decode",
    "_record_sample_decode",
    "_record_convert",
    "_record_cuda",
    "_record_external",
    "_record_post",
]

import atexit
import contextlib
import contextvars
import dataclasses
import functools
import inspect
import itertools
import logging
import operator
import os
import sys
import threading
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from typing import (
    Any,
    NamedTuple,
    NoReturn,
    overload,
    ParamSpec,
    TYPE_CHECKING,
    TypeGuard,
    TypeVar,
)

from ._common import _as_storage, _check_no_overlap, _resolve_src
from .lib import _libspdl

if TYPE_CHECKING:
    _Frames = _libspdl.AudioFrames | _libspdl.VideoFrames | _libspdl.ImageFrames

try:
    from .fb import _is_fusion_disabled  # type: ignore[import-not-found]
except ImportError:

    def _is_fusion_disabled(name: str) -> bool:
        """Whether fusion is disabled for the function ``name``.

        Builds with internal extensions provide a switch to turn off fusion
        without changing code. It is read once, when the function is
        decorated. Without the extensions, fusion is always enabled.
        """
        return False


_LG: logging.Logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")

_SOURCE_KEY = object()

# How an attribute of a traced value is exposed: as a property or a method,
# and what kind of value it produces.
_PROP = "prop"
_METHOD = "method"
_AttrSpec = tuple[str, str, str | None]


def _meta(*names: str) -> dict[str, _AttrSpec]:
    return {n: (_PROP, "meta", None) for n in names}


def _meta_methods(*names: str) -> dict[str, _AttrSpec]:
    return {n: (_METHOD, "meta", None) for n in names}


# The attributes of `FramesMetadata` that are recorded, so that reading them
# does not execute the function.
_FRAMES_METADATA_ATTRS = ("pts", "timestamps", "time_base", "tags")


def _frames_metadata() -> dict[str, _AttrSpec]:
    return {"metadata": (_PROP, "meta", "frames_metadata")}


# The deprecated members of the frames, by media.
_DEPRECATED_FRAMES_MEMBERS = {
    "video": ("VideoFrames", ("get_pts", "get_timestamps", "time_base")),
    "image": ("ImageFrames", ("pts",)),
}
_DEPRECATED_DICT_DUNDERS = ("__getitem__", "__len__", "__iter__", "__contains__")


def _warn_if_deprecated(sym: "_Symbol", name: str, stacklevel: int = 4) -> None:
    """Warn like the native class does, attributed to the user's line: recorded
    attributes skip the native warning, and the native warning of a metadata
    dunder called from here would point at this module."""
    if sym._media == "frames_metadata" and name in _DEPRECATED_DICT_DUNDERS:
        message = (
            f"`FramesMetadata.{name}` (dictionary access to the tags) is "
            "deprecated. Use `FramesMetadata.tags` instead."
        )
    elif (
        sym._kind == "frames"
        and sym._media in _DEPRECATED_FRAMES_MEMBERS
        and name in _DEPRECATED_FRAMES_MEMBERS[sym._media][1]
    ):
        cls = _DEPRECATED_FRAMES_MEMBERS[sym._media][0]
        message = (
            f"`{cls}.{name}` is deprecated. Use `{cls}.metadata` "
            "(`FramesMetadata`) instead."
        )
    else:
        return
    # Default 4: caller -> `_Symbol.__getattr__` -> `_Graph.attr` -> here.
    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel)


def _codec(attr: str, media: str) -> dict[str, _AttrSpec]:
    return {attr: (_PROP, "codec", media)}


def _get_attr_specs() -> dict[tuple[str, str | None], dict[str, _AttrSpec]]:
    return {
        ("demuxer", None): {
            **_meta_methods("has_audio"),
            **_meta("audio_stream_index", "video_stream_index"),
            **_codec("audio_codec", "audio"),
            **_codec("video_codec", "video"),
            **_codec("image_codec", "image"),
        },
        ("packets", "audio"): {
            **_meta("timestamp", "sample_rate", "num_channels"),
            **_codec("codec", "audio"),
        },
        ("packets", "video"): {
            **_meta("timestamp", "pix_fmt", "width", "height", "frame_rate"),
            **_meta_methods("get_timestamps"),
            **_codec("codec", "video"),
        },
        ("packets", "image"): {
            **_meta("pix_fmt", "width", "height"),
            **_codec("codec", "image"),
        },
        ("frames", "audio"): _meta(
            "num_frames", "sample_rate", "num_channels", "sample_fmt"
        ),
        ("frames", "video"): {
            **_meta(
                "num_frames",
                "num_planes",
                "width",
                "height",
                "pix_fmt",
                "time_base",
            ),
            **_frames_metadata(),
            **_meta_methods("get_timestamps", "get_pts"),
        },
        ("frames", "image"): {
            **_meta("num_planes", "width", "height", "pix_fmt", "pts"),
            **_frames_metadata(),
        },
        ("meta", "frames_metadata"): _meta(*_FRAMES_METADATA_ATTRS),
        ("codec", "audio"): _meta(
            "name",
            "sample_rate",
            "num_channels",
            "sample_fmt",
            "time_base",
            "channel_layout",
        ),
        ("codec", "video"): _meta(
            "name",
            "width",
            "height",
            "pix_fmt",
            "frame_rate",
            "time_base",
            "sample_aspect_ratio",
        ),
        ("codec", "image"): _meta(
            "name", "width", "height", "pix_fmt", "time_base", "sample_aspect_ratio"
        ),
    }


_OUTPUT_KINDS = ("buffer", "cuda_buffer", "packets", "frames", "codec", "meta")

# Attributes through which other libraries read the content of a buffer.
_ARRAY_PROTOCOLS = (
    "__array_interface__",
    "__cuda_array_interface__",
    "__array__",
    "__dlpack__",
    "__dlpack_device__",
)

_CONSTANT_TYPES = (type(None), bool, int, float, str, bytes)

# Kinds of values that are moved out of the native registers when Python
# needs them. (Metadata and codecs are copied.)
_MOVED_KINDS = ("buffer", "cuda_buffer", "packets", "frames")


class _GraphBreak(BaseException):
    """Raised during tracing when Python code needs a value of the execution.

    Derived from ``BaseException`` so that ``except Exception`` in user code
    does not swallow it.
    """


class _UsageError(Exception):
    """An error in the use of SPDL IO that is raised without ``fuse`` as well.

    Raised as is while recording, rather than as a failure of fusion.
    """


class _UsageTypeError(_UsageError, TypeError):
    pass


class _UsageValueError(_UsageError, ValueError):
    pass


class _ConsumedError(_UsageError, TypeError, ValueError):
    """A use of a value that an operation consumed, e.g. frames after
    ``convert_frames``.

    Without ``fuse``, the native function rejects the consumed object with
    ``TypeError``. Fused functions raised ``ValueError`` for consumed packets
    before, so it is both.
    """


class _FusionError(BaseException):
    """Raised when recording a call fails, as opposed to executing it.

    Derived from ``BaseException`` so that ``except Exception`` in user code
    does not swallow it. The fused function then runs without recording.
    """

    def __init__(self, error: Exception) -> None:
        super().__init__(f"{type(error).__name__}: {error}")
        self.error = error


def _recording(fn: Callable[P, T]) -> Callable[P, T]:
    """Raise errors of recording a call while a fused function runs as ``_FusionError``.

    Errors of executing the recorded operations (e.g. when recording needs a
    value of the execution) and errors while tracing are raised as they are.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return fn(*args, **kwargs)
        except _UsageError:
            raise
        except Exception as e:
            g = _ACTIVE.get()
            if isinstance(g, _LazyGraph) and not g.failed:
                raise _FusionError(e) from e
            raise

    return wrapper


def _unwrap(obj: object) -> object:
    return obj._graph.concrete(obj) if isinstance(obj, _Symbol) else obj


class _Symbol:
    """A symbolic value produced while tracing a fused function."""

    __slots__ = (
        "_graph",
        "_reg",
        "_kind",
        "_media",
        "_timestamp",
        "_consumed",
        "__weakref__",
    )

    def __init__(
        self,
        graph: "_Graph",
        reg: int,
        kind: str,
        media: str | None = None,
        timestamp: tuple[float, float] | None = None,
    ) -> None:
        self._graph = graph
        self._reg = reg
        self._kind = kind
        self._media = media
        self._timestamp = timestamp
        self._consumed: str | None = None

    def __repr__(self) -> str:
        media = f"{self._media}, " if self._media else ""
        return f"Symbol<{self._kind}, {media}%{self._reg}>"

    def __getattr__(self, name: str) -> Any:
        if self._kind in ("buffer", "cuda_buffer") and name in _ARRAY_PROTOCOLS:
            return getattr(self._graph.concrete(self), name)
        if name.startswith("__"):
            raise AttributeError(name)
        return self._graph.attr(self, name)

    def __getitem__(self, key: object) -> Any:
        return self._graph.slice(self, key)

    def __len__(self) -> int:
        return self._graph.length(self)

    def __bool__(self) -> bool:
        if self._kind in ("packets", "frames") and self._media != "image":
            return len(self) > 0
        return True

    def __iter__(self) -> NoReturn:
        raise TypeError(f"{self!r} is not iterable.")

    __hash__ = object.__hash__


class _MetaSymbol(_Symbol):
    """Metadata, which is only known when the fused function runs.

    Using it in Python makes the fused function execute up to this point.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if self._media == "frames_metadata" and name in _FRAMES_METADATA_ATTRS:
            return self._graph.meta_attr(self, name)
        return getattr(self._graph.concrete(self), name)

    def __getitem__(self, key: object) -> Any:
        _warn_if_deprecated(self, "__getitem__", stacklevel=3)
        return self._graph.concrete(self)[key]

    def __len__(self) -> int:
        _warn_if_deprecated(self, "__len__", stacklevel=3)
        return len(self._graph.concrete(self))

    def __bool__(self) -> bool:
        return bool(self._graph.concrete(self))

    def __iter__(self) -> Any:
        _warn_if_deprecated(self, "__iter__", stacklevel=3)
        return iter(self._graph.concrete(self))

    def __contains__(self, item: object) -> bool:
        _warn_if_deprecated(self, "__contains__", stacklevel=3)
        return _unwrap(item) in self._graph.concrete(self)

    def __index__(self) -> int:
        return operator.index(self._graph.concrete(self))

    def __int__(self) -> int:
        return int(self._graph.concrete(self))

    def __float__(self) -> float:
        return float(self._graph.concrete(self))

    def __str__(self) -> str:
        return str(self._graph.concrete(self))

    def __format__(self, spec: str) -> str:
        return format(self._graph.concrete(self), spec)

    def __round__(self, ndigits: int | None = None) -> Any:
        return round(self._graph.concrete(self), ndigits)

    def __neg__(self) -> Any:
        return -self._graph.concrete(self)

    def __abs__(self) -> Any:
        return abs(self._graph.concrete(self))

    def __hash__(self) -> int:
        return hash(self._graph.concrete(self))


def _forward(fn: Callable[[Any, Any], Any]) -> Callable[[_Symbol, object], Any]:
    def forward(self: _Symbol, other: object) -> Any:
        return fn(self._graph.concrete(self), _unwrap(other))

    return forward


def _reflect(fn: Callable[[Any, Any], Any]) -> Callable[[_Symbol, object], Any]:
    def reflect(self: _Symbol, other: object) -> Any:
        return fn(_unwrap(other), self._graph.concrete(self))

    return reflect


def _install_binary_operators() -> None:
    for name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow"):
        fn = getattr(operator, name)
        setattr(_MetaSymbol, f"__{name}__", _forward(fn))
        setattr(_MetaSymbol, f"__r{name}__", _reflect(fn))
    for name in ("eq", "ne", "lt", "le", "gt", "ge"):
        setattr(_MetaSymbol, f"__{name}__", _forward(getattr(operator, name)))


_install_binary_operators()


def _source_used(self: "_SourceSymbol", *_: object, **__: object) -> NoReturn:
    raise _GraphBreak(f"{self!r} is used other than as a source of SPDL IO.")


class _SourceSymbol(_Symbol):
    """A source argument of a function traced with ``cache=True``.

    An argument is classified as a source by its type (``str``, ``bytes``
    and other buffer objects), which can be wrong. If Python code uses it in
    any way other than passing it to SPDL IO functions, the function is not
    cached, because the value would be baked into the cached program.
    """

    __slots__ = ()

    __getattr__ = _source_used
    __getitem__ = _source_used
    __len__ = _source_used
    __iter__ = _source_used
    __bool__ = _source_used
    __str__ = _source_used
    __format__ = _source_used
    __fspath__ = _source_used
    __buffer__ = _source_used
    __index__ = _source_used
    __int__ = _source_used
    __float__ = _source_used
    __eq__ = _source_used
    __ne__ = _source_used
    __add__ = _source_used
    __radd__ = _source_used
    __truediv__ = _source_used
    __rtruediv__ = _source_used
    __mod__ = _source_used
    __contains__ = _source_used

    __hash__ = object.__hash__


class _DemuxerSymbol(_Symbol):
    """Implements the interface of the native demuxer used by :py:class:`Demuxer`."""

    __slots__ = ("_source", "_eager")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The source, demux config and name, when the source is concrete.
        self._source: tuple[Any, Any, str | None] | None = None
        # The native demuxer opened for operations that cannot be recorded.
        self._eager: Any = None

    @_recording
    def demux_audio(
        self,
        window: tuple[tuple[int, int], tuple[int, int]] | None = None,
        bsf: str | None = None,
    ) -> Any:
        return self._graph.demux(self, "audio", window, bsf)

    @_recording
    def demux_video(
        self,
        window: tuple[tuple[int, int], tuple[int, int]] | None = None,
        bsf: str | None = None,
    ) -> Any:
        return self._graph.demux(self, "video", window, bsf)

    @_recording
    def demux_image(self, bsf: str | None = None) -> Any:
        return self._graph.demux(self, "image", None, bsf)

    def streaming_demux(
        self, indices: set[int], *, num_packets: int, duration: float
    ) -> Any:
        return self._graph.streaming_demux(self, indices, num_packets, duration)

    def _drop(self) -> None:
        self._graph.use(self, "demuxer", consume="closing the demuxer")


class _PostSymbol(_Symbol):
    """A buffer to be converted to an array after execution."""

    __slots__ = ("_base", "_fn")

    def __init__(self, base: _Symbol, fn: Callable[[Any], Any]) -> None:
        super().__init__(base._graph, base._reg, "post")
        self._base = base
        self._fn = fn

    def __getattr__(self, name: str) -> NoReturn:
        raise _GraphBreak(f"`{name}` of the result of `{self._fn.__name__}`")


class _FramesListSymbol(_Symbol):
    """The list of frames of sample decoding when the number of frames is
    known only from the packets (:py:class:`~spdl.io.AllFrames`).

    The frames are recorded as one video frames value. Converting the list
    with :py:func:`~spdl.io.convert_frames`, its length and indexing it with
    an integer are recorded. Other uses (e.g. iterating) execute the function
    up to this point, and use the actual list.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._graph.concrete(self), name)

    def __getitem__(self, key: object) -> Any:
        if _is_int(key):
            return self._graph.slice(self, key)
        return self._graph.concrete(self)[key]

    def __iter__(self) -> Any:
        return iter(self._graph.concrete(self))


def _image_list(frames: Any) -> list[Any]:
    """The value of a :py:class:`_FramesListSymbol` from its video frames, as
    `sample_decode_video` returns it."""
    return [frames[i] for i in range(len(frames))]


class _Graph:
    def __init__(self) -> None:
        self.num_registers = 0
        self.inputs: list[_Symbol] = []
        # (operation, arguments, used registers, defined registers)
        self.ops: list[tuple[str, dict[str, Any], list[int], list[int]]] = []
        self._attr_specs: dict[tuple[str, str | None], dict[str, _AttrSpec]] = (
            _get_attr_specs()
        )
        # Register -> symbol, to find the values that are no longer used.
        self.symbols: dict[int, weakref.ref[_Symbol]] = {}
        # Registers of the sources passed to SPDL IO functions.
        self.opened: set[int] = set()
        # Registers of the arguments passed as `storage` (destination inputs).
        self.dests: set[int] = set()
        # Registers of `_FramesListSymbol`.
        self.frames_lists: set[int] = set()
        # Whether executing recorded operations failed.
        self.failed = False
        # The number of operations already executed (lazy execution).
        self._flushed = 0

    def _new(
        self,
        kind: str,
        media: str | None = None,
        timestamp: tuple[float, float] | None = None,
        cls: type[_Symbol] | None = None,
    ) -> _Symbol:
        if cls is None:
            cls = _MetaSymbol if kind == "meta" else _Symbol
        sym = cls(self, self.num_registers, kind, media, timestamp)
        self.num_registers += 1
        self.symbols[sym._reg] = weakref.ref(sym)
        return sym

    def concrete(self, sym: _Symbol) -> Any:
        raise _GraphBreak(repr(sym))

    def is_materialized(self, sym: _Symbol) -> bool:
        return False

    def open_source(
        self, src: object, demux_config: object, name: str | None
    ) -> _Symbol:
        raise _GraphBreak("a source that is not an argument")

    def streaming_demux(
        self, demuxer: _Symbol, indices: set[int], num_packets: int, duration: float
    ) -> Any:
        raise _GraphBreak("streaming demuxing")

    def length(self, sym: _Symbol) -> int:
        if self.is_materialized(sym):
            return len(self.concrete(sym))
        self.use(sym, "packets", "frames")
        if sym._media == "image":
            raise TypeError(f"{sym!r} has no len().")
        return self.concrete(self.query(sym, "__len__", "meta", None))

    def _emit(
        self, operation: str, uses: list[int], defs: list[int], **kwargs: Any
    ) -> None:
        self.ops.append((operation, kwargs, uses, defs))

    def source(self) -> _Symbol:
        sym = self._new("source", cls=_SourceSymbol)
        self.inputs.append(sym)
        return sym

    def use(
        self, sym: object, *kinds: str, media: str | None = None, consume: str = ""
    ) -> _Symbol:
        if not isinstance(sym, _Symbol):
            raise TypeError(f"Expected a traced value, but found {type(sym)}.")
        if sym._graph is not self:
            raise ValueError(f"{sym!r} belongs to a different fused function.")
        if sym._kind not in kinds:
            raise _UsageTypeError(f"Expected {' or '.join(kinds)}, but found {sym!r}.")
        if media is not None and sym._media != media:
            raise _UsageTypeError(f"Expected {media} {sym._kind}, but found {sym!r}.")
        if sym._consumed:
            raise _ConsumedError(
                f"{sym!r} is used after {sym._consumed}, which consumed it. "
                "To use it after that, use a clone made before: "
                f"`{sym._kind}.clone()`."
            )
        if consume:
            sym._consumed = consume
        return sym

    ############################################################################
    # Demuxing
    ############################################################################
    def open(
        self,
        src: _Symbol,
        demux_config: object,
        name: str | None,
    ) -> _Symbol:
        self.use(src, "source")
        if src._reg in self.dests:
            raise _UsageValueError("One argument cannot be a source and a storage.")
        self.opened.add(src._reg)
        out = self._new("demuxer", cls=_DemuxerSymbol)
        self._emit(
            "open",
            [src._reg],
            [out._reg],
            src=src._reg,
            out=out._reg,
            demux_config=demux_config,
            name=name,
            for_sampling=False,
        )
        return out

    def demux(
        self,
        demuxer: _Symbol,
        media: str,
        window: tuple[tuple[int, int], tuple[int, int]] | None,
        bsf: str | None,
    ) -> _Symbol:
        self.use(demuxer, "demuxer")
        # The default filter trims with `packets.timestamp`, which is the window
        # after the native rational reduction. Compute it the same way.
        timestamp = (
            None
            if window is None
            else _libspdl.FusedPlan.window_to_timestamp(  # pyrefly: ignore[missing-attribute]
                window
            )
        )
        out = self._new("packets", media, timestamp)
        self._emit(
            "demux",
            [demuxer._reg],
            [out._reg],
            media=media,
            src=demuxer._reg,
            out=out._reg,
            window=window,
            bsf=bsf,
            for_sampling=False,
        )
        return out

    def bsf(self, packets: _Symbol, bsf: str) -> _Symbol:
        self.use(packets, "packets", consume="bit stream filtering")
        out = self._new("packets", packets._media, packets._timestamp)
        self._emit(
            "bsf",
            [packets._reg],
            [out._reg],
            media=packets._media,
            src=packets._reg,
            out=out._reg,
            bsf=bsf,
        )
        return out

    ############################################################################
    # Decoding
    ############################################################################
    def decode(
        self,
        packets: _Symbol,
        resolve_filter: Callable[[str, tuple[float, float] | None], str | None],
        decode_config: object,
        num_frames: int,
    ) -> _Symbol:
        self.use(packets, "packets", consume="decoding")
        media = packets._media
        assert media is not None
        out = self._new("frames", media)
        self._emit(
            "decode",
            [packets._reg],
            [out._reg],
            media=media,
            src=packets._reg,
            out=out._reg,
            filter_desc=resolve_filter(media, packets._timestamp),
            decode_config=decode_config,
            num_frames=num_frames,
        )
        return out

    def sample_decode(
        self,
        packets: _Symbol,
        selection: dict[str, object],
        num_frames: int | None,
        filter_desc: str | None,
        decode_config: object,
        optimized: bool,
    ) -> list[_Symbol] | _Symbol:
        """One image frames per selected frame, or with ``num_frames=None``
        (the number of frames is known only from the packets), the list of
        all of them (:py:class:`_FramesListSymbol`)."""
        self.use(packets, "packets", media="video", consume="sample decoding")
        if optimized:
            self._demux_for_sampling(packets)
        if num_frames is None:
            outs = [self._new("frames", "video", cls=_FramesListSymbol)]
            self.frames_lists.add(outs[0]._reg)
        else:
            outs = [self._new("frames", "image") for _ in range(num_frames)]
        self._emit(
            "sample_decode",
            [packets._reg],
            [o._reg for o in outs],
            src=packets._reg,
            outs=[o._reg for o in outs],
            **selection,
            filter_desc=filter_desc,
            decode_config=decode_config,
            optimized=optimized,
            as_video=num_frames is None,
        )
        return outs[0] if num_frames is None else outs

    def _demux_for_sampling(self, packets: _Symbol) -> None:
        """Demux ``packets`` for sampling, if only sample decoding uses them.

        The pattern is ``sample_decode_video(demux_video(src), ...)``: the
        open and the demux of the whole video stream are not executed yet,
        the demuxer has no other use and is closed, and the packets have no
        other use than metadata queries. Then demuxing reads only the
        metadata of the packets (MP4 and MOV with a complete index), and
        sample decoding reads only the payloads of the groups that it
        decodes. Other sources are demuxed in full. The frames are the same.
        """
        pending = self.ops[self._flushed :]
        demux = next(
            (o for o in pending if o[0] == "demux" and o[3] == [packets._reg]), None
        )
        if demux is None:
            return
        kwargs = demux[1]
        if kwargs["media"] != "video" or kwargs["window"] is not None or kwargs["bsf"]:
            return
        # Metadata queries do not use the payloads.
        if any(packets._reg in u for op, _, u, _ in pending if op != "query"):
            return
        reg = kwargs["src"]
        open_ = next((o for o in pending if o[0] == "open" and o[3] == [reg]), None)
        if open_ is None or sum(reg in uses for _, _, uses, _ in pending) != 1:
            return
        ref = self.symbols.get(reg)
        demuxer = None if ref is None else ref()
        if demuxer is not None and not demuxer._consumed:
            return
        open_[1]["for_sampling"] = True
        kwargs["for_sampling"] = True

    ############################################################################
    # Conversion
    ############################################################################
    def storage(self, storage: object) -> tuple[object, int | None]:
        """The storage of a conversion: a concrete storage, or the register of
        a destination input (an argument of the function)."""
        if storage is None:
            return None, None
        if isinstance(storage, _Symbol):
            self.use(storage, "source")
            if storage._reg in self.opened:
                raise _UsageValueError("One argument cannot be a source and a storage.")
            self.dests.add(storage._reg)
            return None, storage._reg
        # A storage made in the function is a different object on each call.
        raise _GraphBreak("a storage that is not an argument")

    def convert(self, frames: object, storage: object) -> _Symbol:
        storage, dest = self.storage(storage)
        dest_regs = [] if dest is None else [dest]
        if isinstance(frames, _FramesListSymbol):
            # The list of images is one video frames value.
            sym = self.use(frames, "frames", consume="conversion")
            out = self._new("buffer")
            self._emit(
                "convert",
                [sym._reg, *dest_regs],
                [out._reg],
                media="video",
                srcs=[sym._reg],
                out=out._reg,
                batch=False,
                storage=storage,
                dest=dest,
                per_frame_metadata=True,
            )
            return out
        batch = not isinstance(frames, _Symbol)
        items: list[object] = (
            [frames] if isinstance(frames, _Symbol) else list(_as_sequence(frames))
        )
        if not items:
            raise _UsageValueError("`frames` must not be empty.")
        syms = [self.use(f, "frames", consume="conversion") for f in items]
        if len({s._media for s in syms}) != 1:
            raise _UsageTypeError("All the frames must be the same media type.")
        out = self._new("buffer")
        regs = [s._reg for s in syms]
        self._emit(
            "convert",
            [*regs, *dest_regs],
            [out._reg],
            media=syms[0]._media,
            srcs=regs,
            out=out._reg,
            batch=batch,
            storage=storage,
            dest=dest,
            per_frame_metadata=False,
        )
        return out

    def external(
        self,
        sym: _Symbol,
        op: object,
        kind: str,
        media: str | None,
        consume: str,
    ) -> _Symbol:
        self.use(sym, kind, media=media, consume=consume)
        out = self._new("cuda_buffer")
        self._emit(
            "external",
            [sym._reg],
            [out._reg],
            op=op,
            srcs=[sym._reg],
            out=out._reg,
        )
        return out

    def post(self, buffer: _Symbol, fn: Callable[[Any], Any]) -> _Symbol:
        self.use(buffer, "buffer", "cuda_buffer", consume=f"`{fn.__name__}`")
        return _PostSymbol(buffer, fn)

    ############################################################################
    # Metadata, clone and slice
    ############################################################################
    def attr(self, sym: _Symbol, name: str) -> Any:
        _warn_if_deprecated(sym, name)
        if self.is_materialized(sym):
            return getattr(self.concrete(sym), name)
        if name == "clone" and sym._kind in ("packets", "frames"):
            return functools.partial(self.clone, sym)
        spec = self._attr_specs.get((sym._kind, sym._media), {}).get(name)
        if spec is None:
            if sym._kind not in _MOVED_KINDS:
                raise AttributeError(f"{sym!r} has no attribute `{name}`.")
            # Not recordable. Execute up to here and use the actual value.
            return getattr(self.concrete(sym), name)
        form, kind, media = spec
        if form == _PROP:
            return self.query(sym, name, kind, media)

        def method(*, raw: bool = False) -> _Symbol:
            return self.query(sym, name, kind, media, raw=raw)

        return method

    def meta_attr(self, sym: _Symbol, name: str) -> Any:
        """An attribute of metadata (e.g. ``frames.metadata.pts``), recorded."""
        spec = self._attr_specs[("meta", sym._media)][name]
        return self.query(sym, name, spec[1], spec[2])

    def query(
        self,
        sym: _Symbol,
        name: str,
        kind: str,
        media: str | None,
        raw: bool = False,
    ) -> _Symbol:
        self.use(sym, sym._kind)
        out = self._new(kind, media)
        self._emit(
            "query",
            [sym._reg],
            [out._reg],
            src=sym._reg,
            out=out._reg,
            name=name,
            raw=raw,
        )
        return out

    def clone(self, sym: _Symbol) -> _Symbol:
        self.use(sym, "packets", "frames")
        out = self._new(sym._kind, sym._media, sym._timestamp)
        self._emit("clone", [sym._reg], [out._reg], src=sym._reg, out=out._reg)
        return out

    def slice(self, sym: _Symbol, key: object) -> Any:
        if self.is_materialized(sym):
            return self.concrete(sym)[key]
        self.use(sym, "frames", media="video")
        regs = {"src": sym._reg}
        if isinstance(key, int) and not isinstance(key, bool):
            out = self._new("frames", "image")
            self._emit(
                "slice_index", [sym._reg], [out._reg], out=out._reg, index=key, **regs
            )
            return out
        out = self._new("frames", "video")
        if isinstance(key, slice):
            parts = (key.start, key.stop, key.step)
            if not all(v is None or _is_int(v) for v in parts):
                raise TypeError(f"Slice must consist of integers. Found: {key}")
            start, stop, step = parts
            self._emit(
                "slice_range",
                [sym._reg],
                [out._reg],
                out=out._reg,
                start=start,
                stop=stop,
                step=step,
                **regs,
            )
            return out
        if isinstance(key, Sequence) and all(_is_int(v) for v in key):
            self._emit(
                "slice_indices",
                [sym._reg],
                [out._reg],
                out=out._reg,
                indices=list(key),
                **regs,
            )
            return out
        raise TypeError(
            "Traced frames can be indexed with an integer, a slice or "
            f"a list of integers known at trace time. Found: {key!r}"
        )


class _LazyGraph(_Graph):
    """Executes recorded operations whenever Python code needs their results."""

    def __init__(self, state: Any) -> None:
        super().__init__()
        self._state = state
        self._flushed = 0
        self.num_executions = 0
        # Executions to convert buffers to arrays (`to_numpy` etc.).
        # A traced program records them as the conversion of the outputs, so
        # they do not prevent tracing with `cache=True`.
        self.num_post_executions = 0
        self.values: dict[int, Any] = {}
        self._pending_meta: list[int] = []
        # Sources bound to the native registers, which must outlive them.
        self._sources: list[object] = []
        # Registers whose values are released.
        self._dropped: set[int] = set()

    def bind_source(self, sym: _Symbol, src: object) -> None:
        self._state.bind([sym._reg], [src])
        self._sources.append(src)

    def storage(self, storage: object) -> tuple[object, int | None]:
        if isinstance(storage, _Symbol):
            raise _UsageTypeError("`storage` must be a `CPUStorage` or a `memoryview`.")
        # Raised as without `fuse`, without running the function again.
        try:
            _check_no_overlap(self._sources, storage)
            return _as_storage(storage), None
        except ValueError as e:
            raise _UsageValueError(str(e)) from None
        except TypeError as e:
            raise _UsageTypeError(str(e)) from None

    def open_source(
        self, src: object, demux_config: object, name: str | None
    ) -> _Symbol:
        resolved = _resolve_src(src)
        sym = self._new("source")
        self.bind_source(sym, resolved)
        demuxer = self.open(sym, demux_config, name)
        assert isinstance(demuxer, _DemuxerSymbol)
        demuxer._source = (resolved, demux_config, name)
        return demuxer

    def streaming_demux(
        self, demuxer: _Symbol, indices: set[int], num_packets: int, duration: float
    ) -> Any:
        assert isinstance(demuxer, _DemuxerSymbol)
        self.use(demuxer, "demuxer")
        if demuxer._source is None:
            raise NotImplementedError("The source of the demuxer is not available.")
        if demuxer._eager is None:
            src, demux_config, name = demuxer._source
            demuxer._eager = (
                _libspdl.make_demuxer(  # pyrefly: ignore[missing-attribute]
                    src, demux_config=demux_config, name=name
                )
            )
        return demuxer._eager.streaming_demux(
            {_actual(i) for i in indices}, num_packets=num_packets, duration=duration
        )

    def is_materialized(self, sym: _Symbol) -> bool:
        return sym._kind in _MOVED_KINDS and sym._reg in self.values

    def meta_attr(self, sym: _Symbol, name: str) -> Any:
        if sym._reg in self.values:
            return getattr(self.values[sym._reg], name)
        return super().meta_attr(sym, name)

    def _new(
        self,
        kind: str,
        media: str | None = None,
        timestamp: tuple[float, float] | None = None,
        cls: type[_Symbol] | None = None,
    ) -> _Symbol:
        sym = super()._new(kind, media, timestamp, cls)
        if kind == "meta":
            self._pending_meta.append(sym._reg)
        return sym

    def flush(self, exports: list[int]) -> list[Any]:
        if not exports and self._flushed == len(self.ops):
            return []
        return self._execute(exports)

    def _execute(self, exports: list[int]) -> list[Any]:
        self.num_executions += 1
        try:
            plan = self._build(exports)
        except Exception as e:
            raise _FusionError(e) from e
        try:
            return plan.run_on(self._state, exports)
        except Exception:
            self.failed = True
            raise

    def _build(self, exports: list[int]) -> Any:
        """Build the native plan of the operations recorded since the last execution."""
        plan = _libspdl.FusedPlan(  # pyrefly: ignore[missing-attribute]
            self.num_registers, [], []
        )
        dead = self._dead_registers(exports)
        for op, kwargs, _, _ in _decode_to_buffer(self.ops[self._flushed :], set(dead)):
            getattr(plan, f"add_{op}")(**kwargs)
        self._flushed = len(self.ops)
        if dead:
            # Release the values in the same native call, without the GIL.
            plan.add_drop(dead)
            self._dropped.update(dead)
        return plan

    def _dead_registers(self, exports: list[int]) -> list[int]:
        """Registers that no operation recorded from now on can use.

        These are the registers of the symbols that are garbage collected or
        consumed (e.g. a closed demuxer). Releasing them after the pending
        operations is safe, since operations are recorded through symbols.
        """
        keep = set(exports) | self._dropped
        return [
            reg
            for reg, ref in self.symbols.items()
            if reg not in keep and ((sym := ref()) is None or sym._consumed)
        ]

    def concrete(self, sym: _Symbol) -> Any:
        if sym._reg not in self.values:
            self.materialize([sym])
        return self.values[sym._reg]

    def materialize(self, syms: list[_Symbol]) -> None:
        """Execute pending operations, and fetch the values of ``syms``.

        Pending metadata queries are fetched together.
        """
        for sym in syms:
            self.use(sym, *_OUTPUT_KINDS)
        exports = [r for r in self._pending_meta if r not in self.values]
        exports += [s._reg for s in syms if s._reg not in exports]
        self._pending_meta = []
        for reg, value in zip(exports, self.flush(exports), strict=True):
            self.values[reg] = _image_list(value) if reg in self.frames_lists else value

    def finish(self, result: object) -> object:
        """Execute the remaining operations and return the result of the function.

        The values in lists, tuples, namedtuples, dicts and in the fields of
        dataclass instances are replaced with the actual values. Other symbols
        that are still referenced (e.g. as attributes of other objects) are
        materialized, so that they keep working.
        """
        leaves: list[Any] = []
        tree = _flatten(result, leaves)
        pending: dict[int, _Symbol] = {}
        for o in leaves:
            if isinstance(o, _Symbol) and o._reg not in self.values:
                if o._graph is not self:
                    raise ValueError(f"{o!r} belongs to a different fused function.")
                pending[o._reg] = o
        for ref in self.symbols.values():
            sym = ref()
            if (
                sym is not None
                and sym._reg not in pending
                and sym._reg not in self.values
                and sym._kind in _OUTPUT_KINDS
                and not sym._consumed
            ):
                pending[sym._reg] = sym
        self.materialize(list(pending.values()))
        visited: set[int] = set()
        results = [self._replace(o, visited) for o in leaves]
        return _unflatten(tree, iter(results))

    def _replace(self, obj: object, visited: set[int]) -> object:
        """Replace placeholders with their actual values.

        In dataclass instances, the fields are replaced in place, so the
        instance keeps its identity (and the same instance referenced from
        elsewhere sees the actual values).
        """
        if isinstance(obj, _Symbol):
            return self.values[obj._reg] if obj._reg in self.values else obj
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            if id(obj) not in visited:
                visited.add(id(obj))
                for field in dataclasses.fields(obj):
                    value = getattr(obj, field.name)
                    replaced = self._replace_tree(value, visited)
                    if replaced is not value:
                        # `object.__setattr__` also works for frozen dataclasses.
                        object.__setattr__(obj, field.name, replaced)
            return obj
        return obj

    def _replace_tree(self, obj: object, visited: set[int]) -> object:
        leaves: list[Any] = []
        tree = _flatten(obj, leaves)
        if tree is None:
            return self._replace(obj, visited)
        replaced = [self._replace(o, visited) for o in leaves]
        if all(r is o for r, o in zip(replaced, leaves, strict=True)):
            return obj
        return _unflatten(tree, iter(replaced))

    def post(self, buffer: _Symbol, fn: Callable[[Any], Any]) -> Any:
        before = self.num_executions
        value = self.concrete(buffer)
        self.num_post_executions += self.num_executions - before
        return fn(value)


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _as_sequence(obj: object) -> Sequence[object]:
    if not isinstance(obj, Sequence):
        raise _UsageTypeError(
            f"Expected frames or a sequence of frames. Found: {type(obj)}"
        )
    return obj


################################################################################
# Entry points for the public functions when they receive a traced value
################################################################################


_ACTIVE: contextvars.ContextVar["_Graph | None"] = contextvars.ContextVar(
    "spdl_io_fuse_active_graph", default=None
)


def _active_graph() -> "_Graph | None":
    """The graph recording the fused function running in this context."""
    return _ACTIVE.get()


@contextlib.contextmanager
def _suspend() -> Iterator[None]:
    """Execute SPDL IO functions eagerly, even in a fused function."""
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


@contextlib.contextmanager
def _activate(g: "_Graph") -> Iterator[None]:
    token = _ACTIVE.set(g)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _is_symbol(obj: object) -> TypeGuard[_Symbol]:
    """Whether ``obj`` is a recorded value whose operations can be recorded."""
    return isinstance(obj, _Symbol) and not obj._graph.is_materialized(obj)


def _unwrap_materialized(obj: T) -> T:
    """Replace a symbol, which Python already needed, with its value."""
    if isinstance(obj, _Symbol) and obj._graph.is_materialized(obj):
        return obj._graph.concrete(obj)
    return obj


def _unwrap_frames(
    frames: "_Frames | Sequence[_Frames]",
) -> "_Frames | Sequence[_Frames]":
    """:py:func:`_unwrap_materialized` for (a sequence of) frames.

    If only a part of the frames are materialized, all of them are.
    """
    if isinstance(frames, _Symbol) or not isinstance(frames, Sequence):
        return _unwrap_materialized(frames)
    syms = [f for f in frames if isinstance(f, _Symbol)]
    if syms and not all(_is_symbol(f) for f in syms):
        return [_unwrap(f) for f in frames]  # type: ignore[misc]
    return frames


def _actual(obj: T, *, unrecorded: bool = False) -> T:
    """The actual value of ``obj``, for operations that cannot be recorded.

    ``unrecorded`` stops cache tracing before an eager operation can consume a
    concrete non-source argument. Lazy execution still uses the eager path.
    """
    if (
        unrecorded
        and (g := _ACTIVE.get()) is not None
        and not isinstance(g, _LazyGraph)
    ):
        raise _GraphBreak("an operation on a concrete input that cannot be recorded")
    return obj._graph.concrete(obj) if isinstance(obj, _Symbol) else obj


@_recording
def _record_open_source(
    src: object, *, demux_config: object, name: str | None, kwargs: dict[str, Any]
) -> Any:
    """Record opening a concrete source, if a fused function is running."""
    if kwargs or (g := _ACTIVE.get()) is None:
        return None
    return g.open_source(src, demux_config, name)


def _fallback(feature: str) -> NoReturn:
    """Stop tracing, as ``feature`` needs the actual values."""
    raise _GraphBreak(feature)


def _is_traced(obj: object) -> bool:
    if _is_symbol(obj):
        return True
    return isinstance(obj, Sequence) and any(_is_symbol(o) for o in obj)


def _packets_info(packets: _Symbol) -> tuple[str, tuple[float, float] | None]:
    """The media type and the timestamp of traced packets, known while tracing."""
    packets._graph.use(packets, "packets")
    assert packets._media is not None
    return packets._media, packets._timestamp


@_recording
def _record_open(
    src: _Symbol, *, demux_config: object, name: str | None, kwargs: dict[str, Any]
) -> Any:
    if kwargs:
        raise TypeError(f"Unsupported arguments in fused function: {sorted(kwargs)}")
    return src._graph.open(src, demux_config, name)


@_recording
def _record_bsf(packets: _Symbol, bsf: str) -> Any:
    return packets._graph.bsf(packets, bsf)


@_recording
def _record_decode(
    packets: _Symbol,
    resolve_filter: Callable[[str, tuple[float, float] | None], str | None],
    *,
    decode_config: object,
    num_frames: int,
) -> Any:
    return packets._graph.decode(packets, resolve_filter, decode_config, num_frames)


@_recording
def _record_sample_decode(
    packets: _Symbol,
    selection: dict[str, object],
    num_frames: int | None,
    *,
    filter_desc: str | None,
    decode_config: object,
    optimized: bool,
) -> Any:
    """Record `sample_decode_video`. ``selection`` is the native selection
    (`spdl.io._sampling._native_args`), resolved when the packets are known,
    and ``num_frames`` the number of frames it selects (``None`` if it is
    known only from the packets: the frames are one list symbol)."""
    return packets._graph.sample_decode(
        packets, selection, num_frames, filter_desc, decode_config, optimized
    )


@_recording
def _record_convert(frames: object, storage: object) -> Any:
    first = frames if isinstance(frames, _Symbol) else _as_sequence(frames)[0]
    if not isinstance(first, _Symbol):
        raise TypeError("Traced and concrete frames cannot be mixed.")
    return first._graph.convert(frames, storage)


@_recording
def _record_cuda(
    sym: _Symbol,
    op: object,
    kind: str,
    *,
    media: str | None = None,
    consume: str = "",
) -> Any:
    """Record an operation supplied by the optional CUDA extension."""
    return sym._graph.external(sym, op, kind, media, consume)


@_recording
def _record_external(sym: _Symbol, op: object, kind: str) -> Any:
    """Record a native operation of another SPDL extension on ``sym``.

    ``op`` is the capsule of a ``spdl::fused::ExternalOp``. The operation
    reads its input and does not consume it.
    """
    return sym._graph.external(sym, op, kind, None, "")


@_recording
def _record_post(buffer: _Symbol, fn: Callable[[Any], Any]) -> Any:
    return buffer._graph.post(buffer, fn)


################################################################################
# Argument handling
################################################################################

# A tree definition is `None` for a leaf, `(list|tuple, children)` or
# `(dict, keys, children)`.
_TreeDef = Any


def _flatten(obj: object, leaves: list[Any]) -> _TreeDef:
    """Flatten lists, tuples, namedtuples and dicts into ``leaves``.

    Only these exact types are flattened, and they are rebuilt as the same
    type. Other objects, including subclasses of these types, are leaves, so
    that they are not rebuilt as a different type.
    """
    if isinstance(obj, (list, tuple)) and (
        type(obj) in (list, tuple) or _is_namedtuple(type(obj))
    ):
        return (type(obj), tuple([_flatten(o, leaves) for o in obj]))
    if isinstance(obj, dict) and type(obj) is dict:
        keys = tuple(obj)
        return (dict, keys, tuple([_flatten(obj[k], leaves) for k in keys]))
    leaves.append(obj)
    return None


def _is_namedtuple(typ: type) -> bool:
    return hasattr(typ, "_fields")


def _unflatten(tree: _TreeDef, leaves: Any) -> Any:
    if tree is None:
        return next(leaves)
    if tree[0] is dict:
        _, keys, children = tree
        return {k: _unflatten(c, leaves) for k, c in zip(keys, children, strict=True)}
    typ, children = tree
    values = [_unflatten(c, leaves) for c in children]
    return typ(*values) if _is_namedtuple(typ) else typ(values)


def _is_storage(obj: object) -> bool:
    return isinstance(obj, _libspdl.CPUStorage)


def _is_source(obj: object) -> bool:
    """Whether an argument of a fused function is an input of the program: a
    source, or a storage (a ``memoryview`` is either)."""
    if isinstance(obj, (str, bytes, bytearray, memoryview, os.PathLike)):
        return True
    if _is_storage(obj):
        return True
    if hasattr(obj, "numpy"):  # torch tensor
        return True
    try:
        memoryview(obj)  # type: ignore[arg-type]
    except TypeError:
        return False
    return True


def _const_key(obj: object) -> object:
    try:
        hash(obj)
    except TypeError as e:
        raise TypeError(
            f"Non-source arguments of a fused function must be hashable. Found: {type(obj)}"
        ) from e
    return (type(obj), obj)


################################################################################
# Tracing
################################################################################


# The types of a source that `_is_source` accepts without a further check.
_SINGLE_SOURCE_TYPES = frozenset({bytes, bytearray, memoryview, str})


def _source_shape(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[object, ...] | None:
    """The types and keywords of a call whose arguments are each one source
    or storage, or ``None``. Such calls of one shape flatten the same."""
    for value in itertools.chain(args, kwargs.values()):
        if type(value) not in _SINGLE_SOURCE_TYPES and not _is_storage(value):
            return None
    return (
        tuple([type(a) for a in args]),
        tuple(kwargs),
        tuple([type(v) for v in kwargs.values()]),
    )


_LAZY = object()
_TRACE = object()
# Another thread is tracing. Run without the cache meanwhile.
_TRACING = object()
_CACHE_SIZE = 128


class _ProgramCache:
    """A wrapper's LRU and the keys being traced outside its lock."""

    def __init__(self) -> None:
        self.entries: OrderedDict[object, object] = OrderedDict()
        self.tracing: set[object] = set()
        self.lock = threading.Lock()
        self.generation = 0
        # The program of a call with only a source, as bytes (e.g.
        # `load_image(data)`), and the generation it belongs to. Such a call
        # runs it without the lock and the LRU.
        self.single: tuple[int, _Program] | None = None

    def clear(self) -> None:
        with self.lock:
            self.entries.clear()
            self.generation += 1
            self.single = None


_CACHE_REGISTRY: weakref.WeakSet[_ProgramCache] = weakref.WeakSet()
_CACHE_REGISTRY_LOCK = threading.Lock()


def _clear_caches() -> None:
    """Reset the live program caches, between tests and at exit."""
    with _CACHE_REGISTRY_LOCK:
        caches = list(_CACHE_REGISTRY)
    for cache in caches:
        cache.clear()


# Objects that outlive the interpreter (for example the overload registry of
# `typing` when PyTorch is imported) can keep the fused functions alive. The
# native plans must be released before the extension module is torn down.
atexit.register(_clear_caches)


# How each output of a fused function is produced: from an output of the
# plan (optionally converted by a function), or a constant.
_OutSlot = tuple[str, Any]


class _Program:
    def __init__(
        self,
        plan: Any,
        slots: list[_OutSlot],
        out_tree: _TreeDef,
        dests: list[int] | None = None,
    ) -> None:
        self.plan = plan
        self.slots = slots
        self.out_tree = out_tree
        # The function of the only output (`None` if it is returned as is),
        # when the result is one output of the plan, as for `load_image`.
        self.single: tuple[Callable[[Any], Any] | None] | None = (
            (slots[0][1][1],)
            if out_tree is None and len(slots) == 1 and slots[0][0] == "out"
            else None
        )
        # The positions of the destination inputs (`storage`) among the sources.
        self.dests: list[int] = dests or []

    def prepare(self, srcs: list[Any]) -> None:
        """Check the destination inputs, and make their storages, in place.
        Raises the errors of an invalid storage as without ``fuse``."""
        if not self.dests:
            return
        sources = [s for i, s in enumerate(srcs) if i not in self.dests]
        for i in self.dests:
            _check_no_overlap(sources, srcs[i])
            srcs[i] = _as_storage(srcs[i])

    def run(self, srcs: list[Any]) -> Any:
        values = self.plan.run(srcs)
        if self.single is not None:
            (fn,) = self.single
            return values[0] if fn is None else fn(values[0])
        results = []
        for kind, value in self.slots:
            if kind == "const":
                results.append(value)
            elif kind == "same":
                results.append(results[value])
            else:
                i, fn = value
                results.append(values[i] if fn is None else fn(values[i]))
        return _unflatten(self.out_tree, iter(results))


def _check_output(g: _Graph, o: object) -> _Symbol:
    if not isinstance(o, _Symbol) or o._graph is not g:
        raise TypeError(
            "A fused function must return values produced by SPDL IO functions, "
            f"constants, or a list/tuple/dict of them. Found: {o!r}"
        )
    return g.use(o, *_OUTPUT_KINDS)


def _resolve_outputs(g: _Graph, outputs: list[Any]) -> tuple[list[int], list[_OutSlot]]:
    """Map the leaves of the result to the outputs of the plan.

    An object that appears more than once in the result is produced once,
    and the same object is returned at each position, as without ``fuse``.
    """
    regs: list[int] = []
    slots: list[_OutSlot] = []
    first: dict[int, int] = {}
    for o in outputs:
        if isinstance(o, _CONSTANT_TYPES):
            slots.append(("const", o))
        elif not isinstance(o, _Symbol):
            # A Python object, which must be created on every call.
            raise _GraphBreak(f"returning {type(o)}")
        elif id(o) in first:
            slots.append(("same", first[id(o)]))
        else:
            first[id(o)] = len(slots)
            if isinstance(o, _PostSymbol):
                reg, fn = o._base._reg, o._fn
            else:
                reg = _check_output(g, o)._reg
                fn = _image_list if reg in g.frames_lists else None
            if reg in regs:
                # E.g. a buffer and its conversion: the buffer is consumed.
                raise _GraphBreak("returning a value and its conversion")
            regs.append(reg)
            slots.append(("out", (len(regs) - 1, fn)))
    return regs, slots


_Op = tuple[str, dict[str, Any], list[int], list[int]]


def _decode_to_buffer(ops: list[_Op], dead: set[int]) -> list[_Op]:
    """Merge the decoding of audio, video (all frames, or the selected ones) or
    of an image and the conversion of its frames, when nothing else uses the
    frames: the frames
    are then written into the buffer as they are decoded
    (`decode_packets_to_buffer`, `decode_frames_at_to_buffer`), which saves
    keeping them and copying them afterwards. The frames of sample decoding
    merge when one batch conversion converts all of them, in order (or the
    conversion of the list of all of them, `_FramesListSymbol`). The buffer is
    in the storage of the conversion, if any.

    ``dead``: the registers that no operation after ``ops`` uses."""
    uses: dict[int, int] = {}
    for _, _, u, _ in ops:
        for r in u:
            uses[r] = uses.get(r, 0) + 1
    # The frames registers of each decoding, with the conversion of all of
    # them: (batch, media, per-frame metadata).
    decoded: dict[tuple[int, ...], tuple[bool, str, bool]] = {}
    for op, kwargs, _, _ in ops:
        if op == "decode" and kwargs["media"] in ("audio", "video", "image"):
            decoded[(kwargs["out"],)] = (False, kwargs["media"], False)
        elif op == "sample_decode":
            decoded[tuple(kwargs["outs"])] = (
                (False, "video", True)
                if kwargs.get("as_video")
                else (True, "image", False)
            )
    # The frames registers to the buffer register, the storage and the
    # destination input.
    merged: dict[tuple[int, ...], tuple[int, object, int | None]] = {}
    for op, kwargs, _, _ in ops:
        srcs = tuple(kwargs.get("srcs", ()))
        if (
            op == "convert"
            and decoded.get(srcs)
            == (
                kwargs["batch"],
                kwargs["media"],
                kwargs.get("per_frame_metadata", False),
            )
            and all(src in dead and uses.get(src) == 1 for src in srcs)
        ):
            merged[srcs] = (kwargs["out"], kwargs["storage"], kwargs.get("dest"))
    ret: list[_Op] = []
    for op, kwargs, u, d in ops:
        if op == "decode" and (kwargs["out"],) in merged:
            out, storage, dest = merged[(kwargs["out"],)]
            ret.append(
                (
                    op,
                    {
                        **kwargs,
                        "out": out,
                        "to_buffer": True,
                        "storage": storage,
                        "dest": dest,
                    },
                    u if dest is None else [*u, dest],
                    [out],
                )
            )
        elif op == "sample_decode" and tuple(kwargs["outs"]) in merged:
            outs = kwargs["outs"]
            out, storage, dest = merged[tuple(outs)]
            ret.append(
                (
                    op,
                    {
                        **kwargs,
                        "outs": [out],
                        "to_buffer": True,
                        "num_frames": 0 if kwargs.get("as_video") else len(outs),
                        "storage": storage,
                        "dest": dest,
                    },
                    u if dest is None else [*u, dest],
                    [out],
                )
            )
        elif not (op == "convert" and tuple(kwargs["srcs"]) in merged):
            ret.append((op, kwargs, u, d))
    return ret


def _build_plan(g: _Graph, out_regs: list[int]) -> Any:
    keep = set(out_regs) | {s._reg for s in g.inputs}
    ops = _decode_to_buffer(
        g.ops,
        {r for _, _, u, d in g.ops for r in u + d if r not in keep},
    )
    last_use: dict[int, int] = {}
    for i, (_, _, uses, defs) in enumerate(ops):
        for r in uses + defs:
            last_use[r] = i

    plan = _libspdl.FusedPlan(  # pyrefly: ignore[missing-attribute]
        g.num_registers, [s._reg for s in g.inputs], out_regs
    )
    for i, (op, kwargs, uses, defs) in enumerate(ops):
        getattr(plan, f"add_{op}")(**kwargs)
        if dead := sorted(
            {r for r in uses + defs if last_use[r] == i and r not in keep}
        ):
            plan.add_drop(dead)
    return plan


def _make_args(
    g: _Graph, tree: _TreeDef, leaves: list[Any], is_src: list[bool]
) -> tuple[list[Any], dict[str, Any]]:
    traced = [
        g.source() if src else leaf for leaf, src in zip(leaves, is_src, strict=True)
    ]
    return _unflatten(tree, iter(traced))


def _trace(
    fn: Callable[..., Any], tree: _TreeDef, leaves: list[Any], is_src: list[bool]
) -> _Program:
    g = _Graph()
    args, kwargs = _make_args(g, tree, leaves, is_src)
    with _activate(g):
        result = fn(*args, **kwargs)
    if unused := [s for s in g.inputs if s._reg not in g.opened | g.dests]:
        # The argument might not be a source. Its value must not be ignored.
        raise _GraphBreak(f"{unused} are not used as sources of SPDL IO.")
    outputs: list[Any] = []
    out_tree = _flatten(result, outputs)
    out_regs, slots = _resolve_outputs(g, outputs)
    dests = [i for i, s in enumerate(g.inputs) if s._reg in g.dests]
    return _Program(_build_plan(g, out_regs), slots, out_tree, dests)


def _run(
    fn: Callable[..., T], args: Any, kwargs: Any, switch: "_Switch"
) -> tuple[T, bool | None]:
    """Run ``fn`` while recording SPDL IO functions.

    If executing the recorded operations fails, ``fn`` is executed again
    without recording, so that the error is raised where the SPDL IO function
    is called, and the function handles it as it does without ``fuse``.

    If recording fails (fusion, as opposed to an operation, fails), fusion
    is disabled for the function with ``switch``, and ``fn`` is executed
    again without recording.

    Also returns whether the recorded operations were executed as one
    native call at the end. (``None`` when it is not known.)
    """
    state = _libspdl.FusedState()  # pyrefly: ignore[missing-attribute]
    g = _LazyGraph(state)
    try:
        with _activate(g):
            result = fn(*args, **kwargs)
            straight = g.num_executions == g.num_post_executions
            try:
                result = g.finish(result)  # type: ignore[assignment]
            except Exception as e:
                if g.failed:
                    raise
                raise _FusionError(e) from e
        if not g.failed:
            return result, straight  # pyrefly: ignore[bad-return]
    except _FusionError as e:
        switch.disable(e.error)
    except Exception:
        if not g.failed:
            raise
    finally:
        state.close()
    return fn(*args, **kwargs), None


_IS_GIL_ENABLED: Callable[[], bool] | None = getattr(sys, "_is_gil_enabled", None)


def _gil_enabled() -> bool:
    """Whether the GIL is enabled.

    Checked on every call, because free-threaded Python re-enables the GIL
    when it imports an extension module that does not support running
    without it.
    """
    return True if _IS_GIL_ENABLED is None else _IS_GIL_ENABLED()


def _try_trace(
    fn: Callable[..., Any], tree: _TreeDef, leaves: list[Any], is_src: list[bool]
) -> object:
    """Trace ``fn``, or return ``_LAZY`` if it cannot be traced.

    Any error while tracing means that the function cannot be traced (e.g.
    an argument classified as a source is not a source), so the function
    runs without the cache. A genuine error is raised again when it runs.
    """
    try:
        return _trace(fn, tree, leaves, is_src)
    except (_GraphBreak, Exception):
        return _LAZY


def _qualified_name(fn: Callable[..., Any]) -> str:
    module = getattr(fn, "__module__", None) or "<unknown>"
    qualname = getattr(fn, "__qualname__", None) or repr(fn)
    return f"{module}.{qualname}"


class _Switch:
    """Whether fusion is disabled for a fused function.

    Initialized with the switch read when the function is decorated. Fusion
    is also disabled, for the rest of the process, when recording a call of
    the function fails.
    """

    __slots__ = ("name", "disabled")

    def __init__(self, name: str) -> None:
        self.name = name
        self.disabled: bool = _is_fusion_disabled(name)

    def disable(self, error: Exception) -> None:
        if not self.disabled:
            self.disabled = True
            _LG.warning(
                "Fusion failed for `%s`, so it runs without fusion from now on.",
                self.name,
                exc_info=error,
            )


def _run_eagerly(switch: _Switch) -> bool:
    """Whether a fused function must run as if it was not decorated."""
    return switch.disabled or _ACTIVE.get() is not None or not _gil_enabled()


class _Params(NamedTuple):
    """The parameters of a fused function, by how arguments bind to them."""

    positional: tuple[str, ...]
    var_args: str | None
    var_kwargs: str | None
    names: frozenset[str]


def _get_params(sig: inspect.Signature) -> _Params:
    params = list(sig.parameters.values())
    return _Params(
        positional=tuple(
            p.name
            for p in params
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ),
        var_args=next((p.name for p in params if p.kind == p.VAR_POSITIONAL), None),
        var_kwargs=next((p.name for p in params if p.kind == p.VAR_KEYWORD), None),
        names=frozenset(sig.parameters),
    )


def _flatten_args(
    params: _Params,
    sources: frozenset[str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[_TreeDef, list[Any], list[bool]]:
    """``_flatten((args, kwargs), leaves)``, and whether each leaf is a source.

    A leaf is a source if it belongs to a parameter in ``sources``, and its
    type is a source type.
    """
    leaves: list[Any] = []
    mask: list[bool] = []

    def add(name: str | None, value: object) -> _TreeDef:
        start = len(leaves)
        tree = _flatten(value, leaves)
        if name in sources:
            mask.extend([_is_source(leaf) for leaf in leaves[start:]])
        else:
            mask.extend([False] * (len(leaves) - start))
        return tree

    positional = params.positional
    arg_trees = tuple(
        [
            add(positional[i] if i < len(positional) else params.var_args, value)
            for i, value in enumerate(args)
        ]
    )
    keys = tuple(kwargs)
    kwarg_trees = tuple(
        [
            add(key if key in params.names else params.var_kwargs, kwargs[key])
            for key in keys
        ]
    )
    tree = (tuple, ((tuple, arg_trees), (dict, keys, kwarg_trees)))
    return tree, leaves, mask


def _cached(
    fn: Callable[P, T],
    sources: Sequence[str] | None,
    run_eagerly_if: Callable[[object], bool] | None = None,
) -> Callable[P, T]:
    """``fuse(fn, cache=True, sources=sources)``. With ``run_eagerly_if``, a
    call whose first source makes it return ``True`` runs ``fn`` without
    fusion (for example, a source that another decoder than FFmpeg decodes).
    """
    # Argument structure -> how to run. `_TRACE` means trace on the next call.
    state = _ProgramCache()
    with _CACHE_REGISTRY_LOCK:
        _CACHE_REGISTRY.add(state)
    cache, lock, tracing = state.entries, state.lock, state.tracing
    name = _qualified_name(fn)
    switch = _Switch(name)
    sig = inspect.signature(fn)
    params = _get_params(sig)
    declared = None if sources is None else frozenset(sources)
    if declared is not None and (unknown := declared - set(sig.parameters)):
        raise ValueError(f"`sources` must be parameters of {name}. Found: {unknown}")
    # The argument structure of the most common call: only a source, as the
    # first positional argument (e.g. `load_image(data)`). The key of such a
    # call is the same for all the sources, so it is computed once.
    single = None
    if (
        declared is not None
        and params.positional[:1]
        and params.positional[0] in declared
    ):
        single_tree, _, single_src = _flatten_args(params, declared, (b"",), {})
        single = (single_tree, (_SOURCE_KEY,)), single_tree, single_src
    # The argument structures of other calls whose arguments are all sources
    # or storages (e.g. `load_image(data, storage=buffer)`), by their types
    # and keywords (see `_source_shape`).
    shapes: dict[tuple[object, ...], tuple[Any, _TreeDef, list[bool]]] = {}
    # The source that `run_eagerly_if` checks: the first parameter, when it
    # is a source.
    first_source = (
        params.positional[0]
        if declared is not None
        and params.positional[:1]
        and params.positional[0] in declared
        else None
    )

    def keep_single(key: object, program: object, generation: int) -> None:
        # Called with the lock held, for the program of the cache entry, so
        # that the fast path never runs a program that the cache evicted.
        if (
            single is not None
            and key == single[0]
            and isinstance(program, _Program)
            and not program.dests
        ):
            state.single = (generation, program)

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        fast = state.single
        if (
            fast is not None
            and not kwargs
            and len(args) == 1
            and type(args[0]) is bytes
            and fast[0] == state.generation
            and not _run_eagerly(switch)
            and (run_eagerly_if is None or not run_eagerly_if(args[0]))
        ):
            try:
                return fast[1].run([memoryview(args[0])])
            except Exception:
                # Raise and handle the error as without `fuse`.
                return fn(*args, **kwargs)
        if _run_eagerly(switch) or (
            run_eagerly_if is not None
            and first_source is not None
            and (args or first_source in kwargs)
            and run_eagerly_if(args[0] if args else kwargs[first_source])
        ):
            return fn(*args, **kwargs)
        if (
            single is not None
            and not kwargs
            and len(args) == 1
            and type(args[0]) in _SINGLE_SOURCE_TYPES
        ):
            key, tree, is_src = single
            leaves: list[Any] = list(args)
        elif (
            declared is not None
            and (shape := _source_shape(args, kwargs)) is not None
            and shape in shapes
        ):
            key, tree, is_src = shapes[shape]
            leaves = [*args, *kwargs.values()]
        else:
            if declared is None:
                leaves = []
                tree = _flatten((args, kwargs), leaves)
                is_src = [_is_source(leaf) for leaf in leaves]
            else:
                tree, leaves, is_src = _flatten_args(params, declared, args, kwargs)
            try:
                key = (
                    tree,
                    tuple(
                        [
                            _SOURCE_KEY if src else _const_key(leaf)
                            for leaf, src in zip(leaves, is_src, strict=True)
                        ]
                    ),
                )
            except TypeError:
                return _run(fn, args, kwargs, switch)[0]
            if (
                declared is not None
                and all(is_src)
                and len(leaves) == len(args) + len(kwargs)
                and len(shapes) < _CACHE_SIZE
                and (shape := _source_shape(args, kwargs)) is not None
            ):
                shapes[shape] = (key, tree, is_src)
        with lock:
            generation = state.generation
            program = cache.get(key)
            if isinstance(program, _Program):
                cache.move_to_end(key)
                keep_single(key, program, generation)
            elif key in tracing:
                program = _TRACING
            elif program is _TRACE:
                tracing.add(key)
        if program is _TRACE:
            traced = _TRACE
            try:
                traced = program = _try_trace(fn, tree, leaves, is_src)
            finally:
                with lock:
                    tracing.remove(key)
                    if generation == state.generation and key in cache:
                        cache[key] = traced
                        cache.move_to_end(key)
                        keep_single(key, traced, generation)
        if isinstance(program, _Program):
            srcs = [
                leaf if _is_storage(leaf) else _resolve_src(leaf)
                for leaf, src in zip(leaves, is_src, strict=True)
                if src
            ]
            program.prepare(srcs)
            try:
                return program.run(srcs)
            except Exception:
                # Raise and handle the error as without `fuse`.
                return fn(*args, **kwargs)
        result, straight = _run(fn, args, kwargs, switch)
        if program is None and straight is not None:
            with lock:
                if (
                    generation == state.generation
                    and key not in cache
                    and key not in tracing
                ):
                    cache[key] = _TRACE if straight else _LAZY
                    if len(cache) > _CACHE_SIZE:
                        evicted, _ = cache.popitem(last=False)
                        if single is not None and evicted == single[0]:
                            state.single = None
        return result

    return wrapper


def _fuse(fn: Callable[P, T]) -> Callable[P, T]:
    switch = _Switch(_qualified_name(fn))

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        if _run_eagerly(switch):
            return fn(*args, **kwargs)
        return _run(fn, args, kwargs, switch)[0]

    return wrapper


@overload
def fuse(
    fn: Callable[P, T],
    /,
    *,
    cache: bool = False,
    sources: Sequence[str] | None = None,
) -> Callable[P, T]: ...


@overload
def fuse(
    *,
    cache: bool = False,
    sources: Sequence[str] | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]: ...


def fuse(
    fn: Callable[P, T] | None = None,
    /,
    *,
    cache: bool = False,
    sources: Sequence[str] | None = None,
) -> Callable[P, T] | Callable[[Callable[P, T]], Callable[P, T]]:
    """**[Experimental]** Execute SPDL IO functions in a function with fewer native calls.

    Each SPDL IO function call crosses the boundary between Python and C++,
    and releases and re-acquires the GIL. When a sample is loaded with
    multiple calls (demuxing, decoding and conversion, possibly repeated in
    a loop), re-acquiring the GIL can wait for other Python threads, which
    dominates the loading time in a busy process. ``fuse`` records the
    SPDL IO function calls in the decorated function, and executes them in C++
    with one boundary crossing when the function returns.

    The function runs as usual, except that SPDL IO functions return
    placeholders of their results (packets, frames, buffers and their
    metadata). When Python code needs an actual value (e.g.
    ``if frames.num_frames == 0``, a filter computed from ``packets.width``,
    or tensor operations on the result of :py:func:`~spdl.io.to_torch`), the
    operations recorded so far are executed in one native call. Operations
    that cannot be recorded (e.g. streaming demuxing and decoding) run as
    usual with the actual values. The placeholders
    in the returned value (in lists, tuples, namedtuples, dicts and fields of
    dataclass instances) are replaced with the actual values.

    The recorded functions are :py:class:`~spdl.io.Demuxer`,
    :py:func:`~spdl.io.demux_audio`, :py:func:`~spdl.io.demux_video`,
    :py:func:`~spdl.io.demux_image`, :py:func:`~spdl.io.apply_bsf`,
    :py:func:`~spdl.io.decode_packets`,
    :py:func:`~spdl.io.sample_decode_video`,
    :py:func:`~spdl.io.convert_frames`, :py:func:`~spdl.io.load_audio`,
    :py:func:`~spdl.io.load_video`, :py:func:`~spdl.io.load_image`,
    :py:func:`~spdl.io.load_image_batch`, :py:func:`~spdl.io.get_filter_desc`,
    :py:func:`~spdl.io.transfer_buffer`, :py:func:`~spdl.io.decode_packets_nvdec`,
    :py:func:`~spdl.io.nv12_to_rgb` and :py:func:`~spdl.io.nv12_to_bgr`.
    CUDA operations are recorded when their input is recorded and the CUDA
    extension supports fusion. CUDA buffer attributes materialize the buffer.
    Python allocator callbacks still acquire the GIL when allocating or freeing.
    Metadata of demuxers, codecs, packets and frames, ``clone()`` and
    indexing of video frames are recorded as well.

    ``sample_decode_video(demux_video(src), ...)``, with no other use of the
    packets, reads only the groups of pictures that sample decoding decodes
    (MP4 and MOV with a complete index). See
    :ref:`sample-decoding-from-source`.

    **When the GIL is disabled (free-threaded Python), fuse does nothing**,
    and the function runs eagerly. Without the GIL, a native call does not
    wait for other threads, so recording does not save time.

    If executing the recorded operations fails (e.g. a source is corrupted),
    the function is executed again without recording, so that the error is
    raised where the SPDL IO function is called, and the function handles it
    (or not) as it does without ``fuse``.

    If recording fails instead (fusion fails, e.g. the function uses SPDL IO
    in a way that ``fuse`` does not support), the function is executed again
    without recording, and fusion is disabled for the function for the rest
    of the process. A warning with the cause is logged once.

    .. note::

       In both cases, Python code in the function runs twice. Avoid side
       effects that must not be repeated, such as consuming an iterator or
       modifying an argument.

    The following figure and table show the time per call of decoding 32 PNG
    images and batching them, demuxing 4 windows of a video and decoding them,
    :py:func:`~spdl.io.load_audio`, and a function that computes the filter
    from ``packets.width``, which cannot be cached, as GIL contention grows
    from 0% to 100% (Python 3.14 and its free-threaded build 3.14t, mean and
    95% confidence interval of 10 trials, in milliseconds). GIL contention is
    the share of time another Python thread runs Python code. Without fusion,
    every native call has to re-acquire the GIL, so the time grows quickly with
    the contention. With fusion, a call re-acquires the GIL about once, so its
    time grows much more slowly. Without the GIL, the time does not change.
    Without ``cache=True``, each call records the function again, which holds
    the GIL. When many threads call the function at a high rate, use
    ``cache=True`` to not record each call. Use it only for functions without
    side effects whose non-source arguments are hashable. The dotted line in
    the figure is the time without contention, and its y-axis is in log
    scale.

    .. image:: /_static/data/fuse_benchmark.png
       :alt: Time per call of the functions without fusion, with fuse, with
             fuse(cache=True), and without fusion on the free-threaded
             build, as GIL contention grows from 0% to 100%.

    =============  ==========  ==============  ============  ============  ===========
    Function       Contention  Eager           fuse          cache=True    3.14t eager
    =============  ==========  ==============  ============  ============  ===========
    32 PNG images  0%          5.05 ± 0.03     4.59 ± 0.02   3.92 ± 0.02   5.20 ± 0.06
    32 PNG images  10%         5.59 ± 0.03     4.79 ± 0.12   4.03 ± 0.02   5.14 ± 0.02
    32 PNG images  25%         6.95 ± 0.06     5.00 ± 0.04   5.00 ± 0.03   5.17 ± 0.06
    32 PNG images  50%         10.65 ± 0.12    5.36 ± 0.33   5.01 ± 0.02   5.18 ± 0.06
    32 PNG images  75%         22.34 ± 0.53    9.87 ± 0.16   7.98 ± 0.09   5.20 ± 0.05
    32 PNG images  90%         63.56 ± 3.25    9.88 ± 0.13   8.51 ± 0.13   5.16 ± 0.06
    32 PNG images  100%        839.74 ± 24.37  10.03 ± 0.04  9.32 ± 0.03   5.10 ± 0.02
    video windows  0%          3.39 ± 0.01     3.46 ± 0.02   3.24 ± 0.02   3.46 ± 0.01
    video windows  10%         3.64 ± 0.03     3.48 ± 0.02   3.29 ± 0.04   3.45 ± 0.01
    video windows  25%         4.54 ± 0.07     3.69 ± 0.10   3.34 ± 0.02   3.48 ± 0.03
    video windows  50%         6.93 ± 0.08     5.05 ± 0.03   5.02 ± 0.02   3.48 ± 0.04
    video windows  75%         12.44 ± 0.46    7.40 ± 0.11   6.76 ± 0.12   3.44 ± 0.03
    video windows  90%         29.96 ± 1.71    7.60 ± 0.10   7.12 ± 0.23   3.42 ± 0.03
    video windows  100%        81.04 ± 4.39    8.91 ± 0.03   8.63 ± 0.05   3.42 ± 0.03
    load_audio     0%          1.62 ± 0.01     1.72 ± 0.01   1.59 ± 0.01   1.64 ± 0.01
    load_audio     10%         1.71 ± 0.03     1.75 ± 0.03   1.65 ± 0.01   1.64 ± 0.01
    load_audio     25%         2.11 ± 0.08     2.05 ± 0.05   2.01 ± 0.03   1.65 ± 0.02
    load_audio     50%         3.29 ± 0.11     3.40 ± 0.06   2.99 ± 0.18   1.64 ± 0.01
    load_audio     75%         6.55 ± 0.05     3.92 ± 0.07   3.50 ± 0.12   1.63 ± 0.01
    load_audio     90%         16.04 ± 1.49    5.03 ± 0.00   5.03 ± 0.00   1.66 ± 0.02
    load_audio     100%        36.86 ± 1.63    7.15 ± 0.08   6.98 ± 0.06   1.63 ± 0.01
    metadata used  0%          2.45 ± 0.01     2.61 ± 0.01   2.61 ± 0.01   2.48 ± 0.02
    metadata used  10%         2.52 ± 0.03     2.70 ± 0.02   2.71 ± 0.02   2.47 ± 0.04
    metadata used  25%         3.08 ± 0.07     3.36 ± 0.05   3.35 ± 0.05   2.46 ± 0.03
    metadata used  50%         4.91 ± 0.10     5.09 ± 0.08   5.04 ± 0.02   2.46 ± 0.02
    metadata used  75%         9.62 ± 0.22     10.01 ± 0.04  10.04 ± 0.03  2.46 ± 0.02
    metadata used  90%         15.33 ± 2.09    10.07 ± 0.00  10.07 ± 0.00  2.46 ± 0.02
    metadata used  100%        33.72 ± 0.98    18.69 ± 0.09  18.67 ± 0.07  2.47 ± 0.04
    =============  ==========  ==============  ============  ============  ===========

    See :doc:`../io/fusion` for the details and guidelines.

    .. versionadded:: 0.9.0

    .. versionchanged:: 0.10.0
       With ``cache=True``, a storage argument is an input of the program,
       not a constant. A storage that is not an argument prevents caching.

    Args:
        fn: A function that loads media with SPDL IO functions.
        cache: *Optional:* If ``True``, after a call executed the recorded
            operations as one native call, the next call with the same
            argument structure records the program by replacing the source
            arguments (``str``, ``bytes`` and other buffer objects) with
            placeholders. The program is used for the subsequent calls with
            the same argument structure, without executing the function.
            The argument structure is the nesting of lists, tuples,
            namedtuples and dicts (exact types), and the values of non-source
            arguments. The programs for the last
            128 argument structures are kept. This saves the cost of
            executing the function in Python, but it is only correct if
            the function depends only on its arguments. (If an argument
            classified as a source is used in other ways, e.g. formatted
            into a string, the function is not cached.)

            A ``memoryview`` or a :py:class:`~spdl.io.CPUStorage` argument
            passed as ``storage`` is an input of the program too, so each
            call writes into the storage of its arguments. A storage that the
            function makes, or that it does not take as an argument, is a
            different object on each call, so the function is not cached.

            Compared to the gain of fusing itself, the difference that
            ``cache=True`` makes is marginal (see the table above). At 100% GIL
            contention, fusing saves 15 to 830 ms per call, and the cache saves
            a further 0.2 to 0.7 ms. Without contention, the cache saves 0.1 to
            0.7 ms.

        sources: *Optional:* The names of the parameters that receive the
            media to load (paths, URLs or encoded bytes). Used only with
            ``cache=True``.

            A cached program takes the media as its inputs, and fixes every
            other argument (e.g. a filter description), so each value of
            such an argument gets its own program. ``fuse`` has to tell the
            two kinds of arguments apart. By default, it guesses from the
            type: ``str``, ``bytes`` and other buffers are taken as media.
            So a ``str`` option such as ``filter_desc`` is taken as media
            too, and since it is not used as media, the call is not cached.
            Name the media parameters to avoid the guess:

            .. code-block:: python

               @spdl.io.fuse(cache=True, sources=("src",))
               def load(src: bytes, filter_desc: str) -> spdl.io.CPUBuffer:
                   return spdl.io.load_image(src, filter_desc=filter_desc)

            Here ``src`` is always an input of the program, and each
            ``filter_desc`` value gets its own cached program.

            .. versionadded:: 0.10.0

    Returns:
        A function with the same signature as ``fn``.
        (If ``fn`` is omitted, a decorator.)

    .. admonition:: Example

       .. code-block::

          @spdl.io.fuse
          def load_batch(srcs: list[bytes]) -> spdl.io.CPUBuffer:
              frames = [
                  spdl.io.decode_packets(spdl.io.demux_image(src))
                  for src in srcs
              ]
              return spdl.io.convert_frames(frames)

          buffer = load_batch([data1, data2])  # One call into C++
    """
    if sources is not None and not cache:
        raise ValueError("`sources` can be used only with `cache=True`.")
    wrap = functools.partial(_cached, sources=sources) if cache else _fuse
    return wrap if fn is None else wrap(fn)  # pyrefly: ignore[bad-return]
