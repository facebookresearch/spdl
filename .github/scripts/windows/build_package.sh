#!/usr/bin/env bash

# Used by Windows CI build jobs.
set -ex

source .github/scripts/helper.sh
# The Windows runner images no longer have `unzip`, which `install.sh` needs.
# `pwsh`, not `powershell`: the job step runs in `pwsh`, whose `PSModulePath`
# breaks module loading in Windows PowerShell 5.1.
pwsh -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
export PATH="${PATH}:${HOME}/.local/bin/"

setup_build_python "${1}" "${2}"
source .venv/Scripts/activate

cuda_dir="/c/opt/cuda"
configure_cuda_toolkit "${cuda_dir}" "${3}" \
    --component cuda_cudart \
    --component cuda_nvcc \
    --component cuda_crt \
    --component libnvvm \
    --component cuda_cccl
export PATH="${PATH}:${cuda_dir}/bin"
export CUDA_PATH="${cuda_dir}"

uv build --no-python-downloads --all-packages --wheel
mv ./dist ./package
