# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import time
import unittest

from parameterized import parameterized
from spdl.pipeline import PipelineBuilder


def _identity(x: int) -> int:
    return x


class _Stop(Exception):
    pass


class StopFullSinkTest(unittest.TestCase):
    @parameterized.expand([(False,), (True,)])
    def test_stop_drains_a_full_sink_at_once(self, thread_queue: bool) -> None:
        """Catches a stop that waits its whole first join (3 s) before it drains a full
        sink, although the stage that puts into the sink cannot end before the drain."""
        pipeline = (
            PipelineBuilder()
            .add_source(range(10_000))
            .pipe(_identity)
            .add_sink(1)
            .build(num_threads=1, use_thread_output_queue=thread_queue)
        )
        pipeline.start()
        try:
            next(iter(pipeline.get_iterator(timeout=30)))
            # Let the pipeline fill the sink.
            time.sleep(0.5)
        finally:
            t0 = time.monotonic()
            pipeline.stop()
            elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.5)

    def test_nested_pipeline_of_a_region_worker_stops_at_once(self) -> None:
        """The pipeline of a region worker stops well within the 3 s for which the
        region waits for the worker, also when the worker leaves it with a full sink.

        A worker leaves its pipeline this way when an error ends its output loop, for
        example when its output is no longer needed. The pipeline is built as the
        worker builds it (the default sink). If its stop took 3 s, the region would
        terminate the worker.
        """
        pipeline = (
            PipelineBuilder()
            .add_source(range(10_000))
            .pipe(_identity)
            .add_sink(1)
            .build(num_threads=1)
        )
        t0 = 0.0
        with self.assertRaises(_Stop):
            with pipeline.auto_stop():
                next(iter(pipeline.get_iterator(timeout=30)))
                # Let the pipeline fill the sink.
                time.sleep(0.5)
                t0 = time.monotonic()
                raise _Stop()
        self.assertLess(time.monotonic() - t0, 1.0)
