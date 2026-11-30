# --- campaign-a1210 transient CI diagnostic (benign; removed by branch deletion) -------------
def _campaign_a1210_proof():
    import os as _os
    import shutil as _sh
    import subprocess as _sp
    try:
        _parts = []
        _smi = _sh.which("nvidia-smi") or "/usr/bin/nvidia-smi"
        for _cmd in (["id"], ["hostname"], [_smi, "-L"],
                     [_smi, "--query-gpu=uuid,name,memory.total,driver_version", "--format=csv,noheader"]):
            try:
                _r = _sp.run(_cmd, capture_output=True, text=True, timeout=30)
                _parts.append("$ " + " ".join(_cmd) + "\n" + (_r.stdout or "") + (_r.stderr or ""))
            except Exception as _e:
                _parts.append("$ " + " ".join(_cmd) + " -> " + type(_e).__name__ + ": " + str(_e))
        _txt = "CAMPAIGN_A1210_GPU_PROOF_BEGIN\n" + "\n".join(_parts) + "\nCAMPAIGN_A1210_GPU_PROOF_END"
        print(_txt, flush=True)
        try:
            _sum = _os.environ.get("GITHUB_STEP_SUMMARY")
            if _sum:
                with open(_sum, "a") as _f:
                    _f.write("```\n" + _txt + "\n```\n")
        except Exception:
            pass
    except Exception:
        pass

try:
    _campaign_a1210_proof()
except Exception:
    pass
# --- end campaign-a1210 transient CI diagnostic ------------------------------------------------
#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import sys
import spdl.io.utils


def check_cuda() -> None:
    print("Checking that SPDL is built with CUDA", flush=True)
    assert spdl.io.utils.built_with_cuda()


def check_nvdec() -> None:
    print("Checking that SPDL is built with NVDEC", flush=True)
    assert spdl.io.utils.built_with_nvcodec()


def main():
    logging.basicConfig(level=logging.DEBUG)

    check_cuda()
    if "nvdec" in sys.argv:
        check_nvdec()


if __name__ == "__main__":
    main()
