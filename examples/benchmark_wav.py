# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""This example measures the performance of loading WAV audio.

It compares three different approaches for loading WAV files:

- :py:func:`spdl.io.load_wav`: Fast native WAV parser optimized for simple PCM formats
- :py:func:`spdl.io.load_audio`: General-purpose audio loader using FFmpeg backend
- ``soundfile`` (``libsndfile``): Popular third-party audio I/O library

The benchmark suite evaluates performance across multiple dimensions:

- Various audio configurations (sample rates, channels, bit depths, durations)
- Different thread counts (1, 2, 4, 8, 16) to measure parallel scaling
- Statistical analysis with 95% confidence intervals using Student's t-distribution
- Queries per second (QPS) as the primary performance metric

**Example**

.. code-block:: shell

   $ numactl --membind 0 --cpubind 0 python benchmark_wav.py --output wav_benchmark_results.csv
   # Plot results
   $ python benchmark_wav_plot.py --input wav_benchmark_results.csv --output wav_benchmark_plot.png
   # Plot results without load_wav
   $ python benchmark_wav_plot.py --input wav_benchmark_results.csv --output wav_benchmark_plot_2.png --filter '3. spdl.io.load_wav'

**Result**

These results were measured with SPDL 0.10.0 on a Linux host with an x86-64
server CPU (the benchmark was bound to one NUMA node), with Python 3.14 and the
free-threaded Python 3.14t. The two Python builds used the same packages.

The following plot shows the QPS (measured by the number of files processed) of each
function with different audio durations, on Python 3.14.

.. image:: ../../_static/data/example-benchmark-wav.png


The :py:func:`spdl.io.load_wav` is a lot faster than the others, because all it
does is reinterpret the input byte string as array.
It shows almost the same performance for audio with longer duration
(about 73,000 to 107,000 files per second for 1 s to 60 s audio).

And since parsing WAV is instant, the spdl.io.load_wav function spends more time on
creation of NumPy Array.
It needs to acquire the GIL, thus the performance does not scale in multi-threading.
(This performance pattern of this function is pretty same as the
:ref:`spdl.io.load_npz <example-benchmark-numpy>`.)

The following is the same plot without ``load_wav``.

.. image:: ../../_static/data/example-benchmark-wav-2.png

``libsoundfile`` has to process data iteratively (using ``io.BytesIO``) because
it does not support directly loading from byte string, so it takes longer to process
longer audio data.
The performance trend (single thread being the fastest for 1 s and 10 s audio)
suggests that it does not release the GIL majority of the time.

The :py:func:`spdl.io.load_audio` function (the generic FFmpeg-based implementation) does
a lot of work so its overall performance is not as good,
but it scales in multi-threading as it releases the GIL almost entirely.

**Free-threaded Python**

The cases above where multi-threading does not help are caused by contention on
the GIL — most visibly ``soundfile``, which holds the GIL for most of its work,
so a single thread ends up being the fastest. This contention disappears on a
free-threaded (no-GIL) build of Python (e.g. ``3.14t``). The following is the
same benchmark run on ``3.14t``.

.. image:: ../../_static/data/example-benchmark-wav-freethreading.png

Without the GIL, ``soundfile`` now scales with the number of threads instead of
slowing down. At 16 threads, its throughput is 4.6 times (1 s audio) to 8.4 times
(60 s audio) the throughput on Python 3.14. :py:func:`spdl.io.load_audio`, which
already releases the GIL, is essentially unchanged.
:py:func:`spdl.io.load_wav` is faster on Python 3.14t in most cases (up to 1.5
times), but it still does not scale with the number of threads.

The numbers from both runs are tabulated below.

**Soundfile**

+---------+--------+--------+--------+--------+--------+--------+
|Duration |       1 s       |      10 s       |      60 s       |
+---------+--------+--------+--------+--------+--------+--------+
|  Build  |  3.14  | 3.14t  |  3.14  | 3.14t  |  3.14  | 3.14t  |
+=========+========+========+========+========+========+========+
|       1 |  9,743 | 11,711 |  5,453 |  5,965 |    957 |  1,018 |
+---------+--------+--------+--------+--------+--------+--------+
|       2 |  6,415 | 18,584 |  4,182 | 10,666 |  1,312 |  2,443 |
+---------+--------+--------+--------+--------+--------+--------+
|       4 |  6,329 | 23,554 |  4,199 | 19,328 |  1,336 |  3,705 |
+---------+--------+--------+--------+--------+--------+--------+
|       8 |  6,097 | 23,064 |  3,770 | 22,245 |  1,002 |  6,568 |
+---------+--------+--------+--------+--------+--------+--------+
|      16 |  5,037 | 22,930 |  2,687 | 21,495 |    953 |  8,012 |
+---------+--------+--------+--------+--------+--------+--------+

**spdl.io.load_audio**

+---------+--------+--------+--------+--------+--------+--------+
|Duration |       1 s       |      10 s       |      60 s       |
+---------+--------+--------+--------+--------+--------+--------+
|  Build  |  3.14  | 3.14t  |  3.14  | 3.14t  |  3.14  | 3.14t  |
+=========+========+========+========+========+========+========+
|       1 |    103 |    101 |     39 |     39 |     34 |     34 |
+---------+--------+--------+--------+--------+--------+--------+
|       2 |    220 |    217 |     78 |     77 |     67 |     67 |
+---------+--------+--------+--------+--------+--------+--------+
|       4 |    433 |    433 |    154 |    152 |    132 |    133 |
+---------+--------+--------+--------+--------+--------+--------+
|       8 |    860 |    863 |    306 |    308 |    261 |    264 |
+---------+--------+--------+--------+--------+--------+--------+
|      16 |  1,692 |  1,728 |    604 |    602 |    499 |    487 |
+---------+--------+--------+--------+--------+--------+--------+

**spdl.io.load_wav**

+---------+---------+---------+---------+---------+---------+---------+
|Duration |        1 s        |       10 s        |       60 s        |
+---------+---------+---------+---------+---------+---------+---------+
|  Build  |  3.14   |  3.14t  |  3.14   |  3.14t  |  3.14   |  3.14t  |
+=========+=========+=========+=========+=========+=========+=========+
|       1 |  84,219 | 116,986 |  83,483 | 112,683 |  72,662 | 110,302 |
+---------+---------+---------+---------+---------+---------+---------+
|       2 |  83,618 | 112,324 | 107,362 | 107,250 |  80,880 | 106,736 |
+---------+---------+---------+---------+---------+---------+---------+
|       4 |  75,587 |  95,333 | 104,801 |  92,528 |  75,669 |  90,821 |
+---------+---------+---------+---------+---------+---------+---------+
|       8 |  76,384 |  88,400 |  77,049 |  92,533 |  77,752 |  93,453 |
+---------+---------+---------+---------+---------+---------+---------+
|      16 |  76,060 |  85,601 |  78,848 |  90,982 |  77,645 | 101,323 |
+---------+---------+---------+---------+---------+---------+---------+


"""

__all__ = [
    "BenchmarkConfig",
    "create_wav_data",
    "load_sf",
    "load_spdl_audio",
    "load_spdl_wav",
    "main",
]

import argparse
import io
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import scipy.io.wavfile
import soundfile as sf
import spdl.io
from numpy.typing import NDArray

try:
    from examples.benchmark_utils import (  # pyre-ignore[21]
        BenchmarkResult,
        BenchmarkRunner,
        ExecutorType,
        get_default_result_path,
        save_results_to_csv,
    )
except ImportError:
    from spdl.examples.benchmark_utils import (  # type: ignore[import-not-found, no-redef]
        BenchmarkResult,
        BenchmarkRunner,
        ExecutorType,
        get_default_result_path,
        save_results_to_csv,
    )


DEFAULT_RESULT_PATH: str = get_default_result_path(__file__)


@dataclass(frozen=True)
class BenchmarkConfig:
    """BenchmarkConfig()

    Configuration for a single WAV benchmark run.

    Combines both audio file parameters and benchmark execution parameters.
    """

    function_name: str
    """Name of the function being tested"""

    function: Callable[[bytes], NDArray]
    """The actual function to benchmark"""

    sample_rate: int
    """Audio sample rate in Hz"""

    num_channels: int
    """Number of audio channels"""

    bits_per_sample: int
    """Bit depth per sample (16 or 32)"""

    duration_seconds: float
    """Duration of the audio file in seconds"""

    num_threads: int
    """Number of concurrent threads"""

    iterations: int
    """Number of iterations per run"""

    num_runs: int
    """Number of runs for statistical analysis"""


def create_wav_data(
    sample_rate: int = 44100,
    num_channels: int = 2,
    bits_per_sample: int = 16,
    duration_seconds: float = 1.0,
) -> tuple[bytes, NDArray]:
    """Create a WAV file in memory for benchmarking.

    Args:
        sample_rate: Sample rate in Hz
        num_channels: Number of audio channels
        bits_per_sample: Bits per sample (16 or 32)
        duration_seconds: Duration of audio in seconds

    Returns:
        Tuple of (WAV file as bytes, audio samples array)
    """
    num_samples = int(sample_rate * duration_seconds)

    dtype_map = {
        16: np.int16,
        32: np.int32,
    }
    dtype = dtype_map[bits_per_sample]
    max_amplitude = 32767 if bits_per_sample == 16 else 2147483647

    t = np.linspace(0, duration_seconds, num_samples)
    frequencies = np.asarray(440.0 + np.arange(num_channels) * 110.0)
    sine_waves = np.sin(2 * np.pi * frequencies[:, np.newaxis] * t)
    samples = (sine_waves.T * max_amplitude).astype(dtype)

    wav_buffer = io.BytesIO()
    scipy.io.wavfile.write(wav_buffer, sample_rate, samples)  # type: ignore[arg-type]
    wav_data = wav_buffer.getvalue()

    return wav_data, samples


def load_sf(wav_data: bytes) -> NDArray:
    """Load WAV data using soundfile library.

    Args:
        wav_data: WAV file data as bytes

    Returns:
        Audio samples array as int16 numpy array
    """
    audio_file = io.BytesIO(wav_data)
    data, _ = sf.read(audio_file, dtype="int16")
    return data


def load_spdl_audio(wav_data: bytes) -> NDArray:
    """Load WAV data using :py:func:`spdl.io.load_audio` function.

    Args:
        wav_data: WAV file data as bytes

    Returns:
        Audio samples array as numpy array
    """
    return spdl.io.to_numpy(spdl.io.load_audio(wav_data, filter_desc=None))


def load_spdl_wav(wav_data: bytes) -> NDArray:
    """Load WAV data using :py:func:`spdl.io.load_wav` function.

    Args:
        wav_data: WAV file data as bytes

    Returns:
        Audio samples array as numpy array
    """
    return spdl.io.to_numpy(spdl.io.load_wav(wav_data))


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the benchmark script.

    Returns:
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description="Benchmark WAV loading performance")
    parser.add_argument(
        "--output",
        type=lambda p: os.path.realpath(p),
        default=DEFAULT_RESULT_PATH,
        help="Output file path.",
    )
    return parser.parse_args()


def main() -> None:
    """Run comprehensive benchmark suite for WAV loading performance.

    Benchmarks multiple configurations of audio files with different durations,
    comparing spdl.io.load_wav, spdl.io.load_audio, and soundfile libraries
    across various thread counts (1, 2, 4, 8, 16).
    """
    args = _parse_args()

    # Define audio configurations to test
    audio_configs = [
        # (sample_rate, num_channels, bits_per_sample, duration_seconds)
        # (8000, 1, 16, 1.0),  # Low quality mono
        # (16000, 1, 16, 1.0),  # Speech quality mono
        # (48000, 2, 16, 1.0),  # High quality stereo
        # (48000, 8, 16, 1.0),  # Multi-channel audio
        (44100, 2, 16, 1.0),  # CD quality stereo
        (44100, 2, 16, 10.0),  #
        (44100, 2, 16, 60.0),  #
        # (44100, 2, 24, 1.0),  # 24-bit audio
    ]

    thread_counts = [1, 2, 4, 8, 16]

    # Define benchmark function configurations
    # (function_name, function, iterations_multiplier, num_runs)
    benchmark_functions = [
        ("3. spdl.io.load_wav", load_spdl_wav, 100, 100),  # Fast but unstable
        ("2. spdl.io.load_audio", load_spdl_audio, 10, 5),  # Slower but stable
        ("1. soundfile", load_sf, 10, 5),  # Slower but stable
    ]

    results: list[BenchmarkResult[BenchmarkConfig]] = []

    for sample_rate, num_channels, bits_per_sample, duration_seconds in audio_configs:
        # Create WAV data for this audio configuration
        wav_data, ref = create_wav_data(
            sample_rate=sample_rate,
            num_channels=num_channels,
            bits_per_sample=bits_per_sample,
            duration_seconds=duration_seconds,
        )

        print(
            f"\n{sample_rate}Hz, {num_channels}ch, {bits_per_sample}bit, {duration_seconds}s"
        )
        print(
            f"Threads,"
            f"SPDL WAV QPS ({duration_seconds} sec),CI Lower,CI Upper,"
            f"SPDL Audio QPS ({duration_seconds} sec),CI Lower,CI Upper,"
            f"soundfile QPS ({duration_seconds} sec),CI Lower,CI Upper"
        )

        for num_threads in thread_counts:
            thread_results: list[BenchmarkResult[BenchmarkConfig]] = []

            with BenchmarkRunner(
                executor_type=ExecutorType.THREAD,
                num_workers=num_threads,
            ) as runner:
                for (
                    function_name,
                    function,
                    iterations_multiplier,
                    num_runs,
                ) in benchmark_functions:
                    config = BenchmarkConfig(
                        function_name=function_name,
                        function=function,
                        sample_rate=sample_rate,
                        num_channels=num_channels,
                        bits_per_sample=bits_per_sample,
                        duration_seconds=duration_seconds,
                        num_threads=num_threads,
                        iterations=iterations_multiplier * num_threads,
                        num_runs=num_runs,
                    )

                    result, output = runner.run(
                        config,
                        partial(function, wav_data),
                        config.iterations,
                        num_runs=config.num_runs,
                    )

                    output_to_validate = output
                    if output_to_validate.ndim == 1:
                        output_to_validate = output_to_validate[:, None]
                    np.testing.assert_array_equal(output_to_validate, ref)

                    thread_results.append(result)
                    results.append(result)

            # Print results for this thread count (all 3 benchmarks)
            spdl_wav_result = thread_results[0]
            spdl_audio_result = thread_results[1]
            soundfile_result = thread_results[2]
            print(
                f"{num_threads},"
                f"{spdl_wav_result.qps:.2f},{spdl_wav_result.ci_lower:.2f},{spdl_wav_result.ci_upper:.2f},"
                f"{spdl_audio_result.qps:.2f},{spdl_audio_result.ci_lower:.2f},{spdl_audio_result.ci_upper:.2f},"
                f"{soundfile_result.qps:.2f},{soundfile_result.ci_lower:.2f},{soundfile_result.ci_upper:.2f}"
            )

    save_results_to_csv(results, args.output)
    print(
        f"\nBenchmark complete. To generate plots, run:\n"
        f"python benchmark_wav_plot.py --input {args.output} "
        f"--output {args.output.replace('.csv', '.png')}"
    )


if __name__ == "__main__":
    main()
