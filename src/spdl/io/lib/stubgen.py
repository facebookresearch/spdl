#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""
Script to generate type stubs for spdl.io.lib nanobind extensions.

This script uses nanobind.stubgen to generate .pyi files for the C++ extension
modules in spdl.io.lib.

Usage:
    python stubgen.py --output-dir /path/to/output
"""

import argparse
import importlib
import re
from pathlib import Path
from types import ModuleType
from typing import cast

from nanobind.stubgen import ReplacePattern, StubGen
from spdl.io._internal.import_utils import _LazilyImportedModule
from spdl.io.lib import (  # pyre-ignore[21]
    _archive,
    _libspdl,
    _libspdl_cuda,
    _libspdl_nvjpeg,
    _libspdl_rocm,
    _wav,
)

# Deprecated members of the native classes (class -> member names). They keep
# working, with a warning, but type checkers and editors do not offer them.
# Each must carry a `.. deprecated::` directive in its docstring.
DEPRECATED_MEMBERS: dict[str, tuple[str, ...]] = {
    "VideoFrames": ("get_pts", "get_timestamps", "time_base"),
    "ImageFrames": ("pts",),
    # Dictionary access to the tags (`ImageFrames.metadata` was a `dict`).
    "FramesMetadata": (
        "__getitem__",
        "get",
        "keys",
        "items",
        "values",
        "__contains__",
        "__iter__",
        "__len__",
        "__eq__",
    ),
}


def _deprecated_patterns() -> list[ReplacePattern]:
    """Patterns that leave the deprecated members out of the stubs.

    A nanobind stubgen pattern with no replacement lines removes the matching
    entry. Deprecated members keep working at run time, but type checkers and
    editors do not offer them.
    """
    return [
        ReplacePattern(query=re.compile(rf"\.{cls}\.{name}$"), lines=[], matches=0)
        for cls, names in DEPRECATED_MEMBERS.items()
        for name in names
    ]


def _buffer_protocol_patterns() -> list[ReplacePattern]:
    """Patterns that leave the buffer protocol methods out of the stubs.

    The buffer protocol of a native class is a C-level slot. Python 3.12 and
    newer expose it as `__buffer__` and `__release_buffer__` methods, which
    stubgen emits only there. Leaving them out keeps the stubs the same on all
    supported Python versions.
    """
    return [
        ReplacePattern(
            query=re.compile(r"\.__(release_)?buffer__$"), lines=[], matches=0
        )
    ]


# Native classes with the buffer protocol. Python 3.12 and newer show the
# C-level slot as `__buffer__`, which the stubs leave out (see
# `_buffer_protocol_patterns`), so the stubs declare it for these classes on all
# Python versions. Then type checkers accept them where a `Buffer` is expected,
# for example in `numpy.frombuffer`.
BUFFER_PROTOCOL_CLASSES: tuple[str, ...] = ("ChainedBuffer",)


def _add_buffer_protocol(stub_content: str, found: set[str]) -> str:
    """Declare `__buffer__` in the classes of `BUFFER_PROTOCOL_CLASSES`."""
    lines = stub_content.split("\n")
    for cls in BUFFER_PROTOCOL_CLASSES:
        starts = [i for i, ln in enumerate(lines) if re.match(rf"class {cls}\b", ln)]
        if not starts:
            continue
        found.add(cls)
        i = starts[0] + 1
        # After the docstring, if there is one.
        if lines[i].strip().startswith('"""'):
            if not (len(lines[i].strip()) > 3 and lines[i].rstrip().endswith('"""')):
                i += 1
                while lines[i].strip() != '"""':
                    i += 1
            i += 1
        lines[i:i] = ["", "    def __buffer__(self, flags: int, /) -> memoryview: ..."]
    return "\n".join(lines)


def _check_deprecated(
    modules: list[ModuleType], patterns: list[ReplacePattern]
) -> None:
    """Check that each deprecated member exists, is marked, and was left out."""
    for cls, names in DEPRECATED_MEMBERS.items():
        # A module can re-export a class of another module: count it once.
        owners = list(
            {id(o): o for m in modules if (o := getattr(m, cls, None))}.values()
        )
        if len(owners) != 1:
            raise RuntimeError(f"Expected one class `{cls}`, found {len(owners)}.")
        for name in names:
            doc = getattr(getattr(owners[0], name), "__doc__", None) or ""
            if ".. deprecated::" not in doc:
                raise RuntimeError(
                    f"`{cls}.{name}` is listed as deprecated, but its docstring "
                    "has no `.. deprecated::` directive."
                )
    for pattern in patterns:
        # An overloaded method (e.g. `__eq__`) matches once per overload.
        if pattern.matches == 0:
            raise RuntimeError(
                f"The deprecated member `{pattern.query.pattern}` matched no "
                "entry in the stubs."
            )


def generate_stub_content(
    module: ModuleType,
    patterns: list[ReplacePattern] | None = None,
    private_functions: bool = False,
) -> str:
    """Generate stub content for a given module.

    Args:
        module_name: Fully qualified module name (e.g., 'spdl.io.lib._spdl_ffmpeg')
        patterns: nanobind stubgen patterns, e.g. to leave entries out.
        private_functions: Also include the private native functions, which
            the Python modules call.

    Returns:
        Generated stub content as a string
    """
    print(f"Generating stub for module: {module.__name__}")

    sg = StubGen(module, patterns=patterns or [])
    sg.put(module)
    sg.include_private = True
    for name, value in vars(module).items():
        # Private native entry points that the Python modules call.
        if name.startswith(("_fused_", "_rocm_", "_Rocm", "_CompletionQueue")) or (
            private_functions and _is_private_function(name, value)
        ):
            sg.put(value, name=name)
    stub_content = sg.get()

    return stub_content


def _is_private_function(name: str, value: object) -> bool:
    """Whether `value` is a private native function, e.g. `_decode_frames_at`."""
    return (
        name.startswith("_")
        and not name.startswith("__")
        and type(value).__name__ == "nb_func"
    )


def write_stub_file(stub_content: str, output_dir: Path, output_name: str) -> None:
    """Write stub content to a .pyi file.

    Args:
        stub_content: Generated stub content
        output_dir: Directory where the .pyi file should be written
        output_name: Base name for the output file (without .pyi extension)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{output_name}.pyi"

    header = "\n".join(
        [
            "# Copyright (c) Meta Platforms, Inc. and affiliates.",
            "# All rights reserved.",
            "#",
            "# This source code is licensed under the BSD-style license found in the",
            "# LICENSE file in the root directory of this source tree.",
            "#",
            "# pyre-ignore-all-errors",
            "#",
            "# @"  # intentionally no comma here
            "generated",
            "# This file is generated by stubgen.py",
            "# and should not be edited manually.",
            "# Use spdl/io/lib/stubgen.py to generate stubs.\n\n\n",
        ]
    )

    with open(output_file, "w") as f:
        f.write(header)
        f.write(stub_content)

    print(f"Successfully generated stub: {output_file}")


def run(output_dir: Path) -> None:
    print(f"Output directory: {output_dir}")

    core = cast(_LazilyImportedModule, _libspdl)
    core._import_once()
    assert core.module is not None

    modules = [(core.module, "_libspdl")]
    # The GPU extensions are built only for their GPU (the fbcode AMD GPU build
    # has no `_spdl_cuda`), and the ROCm library needs the HIP runtime.
    for ext, output_name in [
        (_libspdl_cuda, "_libspdl_cuda"),
        (_libspdl_nvjpeg, "_libspdl_nvjpeg"),
        (_libspdl_rocm, "_libspdl_rocm"),
    ]:
        gpu = cast(_LazilyImportedModule, ext)
        try:
            gpu._import_once()
        except RuntimeError as e:
            print(f"Skipping {output_name}: {e}")
        else:
            assert gpu.module is not None
            modules.append((gpu.module, output_name))
    modules += [
        (importlib.import_module("spdl.io.lib._spdl_core"), "_spdl_core"),
        (_archive, "_archive"),
        (_wav, "_wav"),
    ]
    # The WebP extension is built with libwebp only (`SPDL_USE_WEBP`).
    try:
        modules.append(
            (importlib.import_module("spdl.io.lib._spdl_webp"), "_spdl_webp")
        )
    except ImportError as e:
        print(f"Skipping _spdl_webp: {e}")

    patterns = _deprecated_patterns()
    buffer_classes: set[str] = set()
    for module, output_name in modules:
        stub_content = generate_stub_content(
            module,
            patterns + _buffer_protocol_patterns(),
            private_functions=output_name == "_libspdl",
        )
        stub_content = re.sub(r"_spdl_ffmpeg\d?", "_libspdl", stub_content)
        # `_spdl_nvjpeg` uses the CUDA types of `_spdl_cuda`, whose stub is
        # `_libspdl_cuda`.
        stub_content = stub_content.replace(
            "spdl.io.lib._spdl_cuda.", "spdl.io.lib._libspdl_cuda."
        ).replace(
            "import spdl.io.lib._spdl_cuda\n", "import spdl.io.lib._libspdl_cuda\n"
        )
        # Nanobind emits C++ names for internal/unregistered types with no Python
        # equivalent. Preserve those annotations and mark their type-precision gap.
        stub_content = re.sub(
            r'(?m)^(def make_(?:demuxer|decoder)\(.*"spdl::core::[^"]+".*)$',
            r"\1  # type: ignore[valid-type]",
            stub_content,
        )
        # TAR's object annotation overlaps memoryview, with different parser
        # return types. Preserve the existing overloads and mark that overlap.
        stub_content = re.sub(
            r"(?m)^(def parse_tar\(arg: memoryview, /\) -> InMemoryTarParser: \.\.\.)$",
            r"\1  # type: ignore[overload-overlap]",
            stub_content,
        )
        stub_content = _add_buffer_protocol(stub_content, buffer_classes)
        write_stub_file(stub_content, output_dir, output_name)

    _check_deprecated([m for m, _ in modules], patterns)
    if missing := set(BUFFER_PROTOCOL_CLASSES) - buffer_classes:
        raise RuntimeError(f"No class in the stubs for {sorted(missing)}.")
    print("All stubs generated successfully!")


def main(args_: list[str] | None = None) -> None:
    """Main entry point for the stub generation script."""
    parser = argparse.ArgumentParser(
        description="Generate type stubs for spdl.io.lib nanobind extensions."
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        help="Output directory for generated stubs",
        required=True,
        type=Path,
    )

    args = parser.parse_args(args_)
    run(args.output_dir)


if __name__ == "__main__":
    main()
