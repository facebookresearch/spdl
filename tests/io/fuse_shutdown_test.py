# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The cached programs of the ``load_*`` functions are released at exit.

The extension module reports its objects that are still alive when the
interpreter shuts down, so the check runs in a subprocess.
"""

import os
import subprocess
import sys
import textwrap
import unittest

from ..fixture import FFMPEG_CLI, get_sample

# Importing PyTorch first keeps the overload registry of `typing` alive
# after shutdown. It references the module that defines the `load_*`
# functions, and so their program caches.
# The first call records, the second call traces and caches the program,
# and the third call runs the cached program.
_SCRIPT = textwrap.dedent("""
    import sys

    import torch
    import spdl.io

    with open(sys.argv[1], "rb") as f:
        data = f.read()
    for _ in range(3):
        spdl.io.to_numpy(spdl.io.load_image(data))
    print("LOADED")
""")


class FuseShutdownTest(unittest.TestCase):
    def test_no_leak_at_exit(self) -> None:
        """Exiting after a cached ``load_image`` call reports no leak."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=32x24 "
            "-frames:v 1 sample.png"
        )
        result = subprocess.run(
            [sys.executable, "-c", _SCRIPT, sample.path],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("LOADED", result.stdout)
        self.assertNotIn("leaked", result.stderr)
