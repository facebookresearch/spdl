#!/usr/bin/env bash

# Used by Windows CI build jobs.
set -e

source .github/scripts/helper.sh
check_wheel_artifacts ./package

# `spdl_nvjpeg.dll` links the nvJPEG DLL, which the wheel does not include.
# It links the CUDA runtime statically, like the other SPDL libraries.
# `dumpbin` is from the MSVC environment.
if [[ "${SPDL_USE_NVJPEG:-0}" == 1 ]]; then
    wheels=(./package/spdl_io-*.whl)
    dir="$(mktemp -d)"
    python -m zipfile -e "${wheels[0]}" "${dir}"
    lib="${dir}/spdl/io/lib"
    ls "${lib}"/spdl_nvjpeg.dll "${lib}"/_spdl_nvjpeg.*.pyd
    if find "${dir}" -iname 'nvjpeg64_*.dll' | grep .; then
        echo "The wheel must not include the nvJPEG DLL." >&2
        exit 1
    fi
    deps="$(dumpbin -nologo -dependents "${lib}/spdl_nvjpeg.dll")"
    echo "${deps}"
    if ! grep -qi 'nvjpeg64_[0-9]*\.dll' <<< "${deps}"; then
        echo "spdl_nvjpeg.dll must link the nvJPEG DLL." >&2
        exit 1
    fi
    if grep -qi 'cudart64_' <<< "${deps}"; then
        echo "spdl_nvjpeg.dll must not link the CUDA runtime DLL." >&2
        exit 1
    fi
    rm -rf "${dir}"
fi
