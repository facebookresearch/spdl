#!/usr/bin/env bash

set -eux

plat="${1}"
input_dir="${2}"
output_dir="${3}"

mkdir -p "${output_dir}"

for whl in "${input_dir}"/*.whl; do
    if ! auditwheel show "${whl}"; then
        cp "${whl}" "${output_dir}"
    else
        auditwheel repair                       \
                   "${whl}"                     \
                   --plat "${plat}"             \
                   --wheel-dir "${output_dir}"  \
                   --exclude libavcodec.so.58   \
                   --exclude libavcodec.so.59   \
                   --exclude libavcodec.so.60   \
                   --exclude libavcodec.so.61   \
                   --exclude libavcodec.so.62   \
                   --exclude libavcodec.so.63   \
                   --exclude libavfilter.so.7   \
                   --exclude libavfilter.so.8   \
                   --exclude libavfilter.so.9   \
                   --exclude libavfilter.so.10  \
                   --exclude libavfilter.so.11  \
                   --exclude libavfilter.so.12  \
                   --exclude libavdevice.so.58  \
                   --exclude libavdevice.so.59  \
                   --exclude libavdevice.so.60  \
                   --exclude libavdevice.so.61  \
                   --exclude libavdevice.so.62  \
                   --exclude libavdevice.so.63  \
                   --exclude libavformat.so.58  \
                   --exclude libavformat.so.59  \
                   --exclude libavformat.so.60  \
                   --exclude libavformat.so.61  \
                   --exclude libavformat.so.62  \
                   --exclude libavformat.so.63  \
                   --exclude libavutil.so.56    \
                   --exclude libavutil.so.57    \
                   --exclude libavutil.so.58    \
                   --exclude libavutil.so.59    \
                   --exclude libavutil.so.60    \
                   --exclude libavutil.so.61    \
                   --exclude libcuda.so.1       \
                   --exclude libnvcuvid.so      \
                   --exclude libcudart.so.11.0  \
                   --exclude libcudart.so.12    \
                   --exclude libcudart.so.13    \
                   --exclude libnvjpeg.so.12    \
                   --exclude libnvjpeg.so.13    \
                   --exclude libnppc.so.12      \
                   --exclude libnppig.so.12     \
                   --exclude libnppc.so.13      \
                   --exclude libnppig.so.13     \
                   --exclude libamdhip64.so.7
    fi
done
