# Building an Efficient SPDL Pipeline From Scratch

Instructions for authoring a **new** SPDL data pipeline (greenfield) that keeps the GPU fed without starving it or triggering the noisy-neighbour effect. If any baseline loader exists (including MDL, PyTorch `DataLoader`/`Dataset`, or a custom loader), first follow `migrating_to_spdl_pipeline.md` (the migration reference bundled with this skill; canonical source: `fbcode/spdl/tools/skills/migration/migrating_to_spdl_pipeline.md`): reuse its components with minimal deviation and establish correctness and measured end-to-end performance parity before stage decomposition or custom optimization. Rewriting an existing loader is not greenfield. This guide's construction patterns are for when there is no prior loader to migrate, or for experiments after the migration gate passes.

For a genuinely new pipeline, first establish a working end-to-end SPDL control before custom tuning; do not invent a legacy-loader comparison.

## Mental Model

An SPDL pipeline is a series of stages connected by queues. Each stage runs concurrently and applies one transformation to items flowing through it:

```
source → pipe(fetch) → pipe(decode) → aggregate(batch) → pipe(collate) → pipe(transfer) → sink
```

The core starting pattern for efficiency is to **classify operations by nature and test stage boundaries with independent concurrency**. Keep fused work when splitting adds overhead or fails correctness; an existing loader must first pass the minimal-change migration gate.

| Nature | Examples | Stage design |
|---|---|---|
| Network I/O | HTTP fetch, blob store read, DB query | `.pipe(fn, concurrency=16-32, output_order="completion")` |
| Disk I/O | local file read, mmap | `.pipe(fn, concurrency=8-16)` |
| CPU, GIL-free | media decode (`spdl.io`), tiktoken, NumPy/Torch ops | `.pipe(fn, concurrency=4-8)` |
| CPU, GIL-holding | pure-Python transforms | `.pipe(fn, concurrency=1)` — minimize or replace |
| Batching | collation / stacking | `.aggregate(batch_size)` then `.pipe(collate_fn)` |
| GPU transfer | move batch to device | `spdl.io.transfer_tensor_h2d` in a dedicated 1-worker executor |

## Build From Primitives

Build each pipeline explicitly with `PipelineBuilder` or as a complete `PipelineConfig`. Avoid boxed, preassembled, or domain-specific loader abstractions: they hide the stage graph and scheduling decisions that need to remain visible for correctness, tuning, and production deployment.

An existing wrapper can be useful as a structural reference. Inspect it to understand its stages and operational constraints, then express the required pipeline directly with SPDL primitives instead of using the wrapper in the final implementation.

## Minimal End-to-End Example

```python
from spdl.pipeline import PipelineBuilder
from spdl.source import DistributedRandomSampler

source = DistributedRandomSampler(num_samples, rank=rank, world_size=world_size)

pipeline = (
    PipelineBuilder()
    .add_source(source, continuous=True)
    .pipe(fetch, concurrency=24)                 # network I/O
    .pipe(decode, concurrency=8)                 # CPU, GIL-free (use spdl.io)
    .aggregate(batch_size, drop_last=True)
    .pipe(collate)
    .add_sink(buffer_size=3)
    .build(num_threads=16)
)

# Build the pipeline once, then re-iterate it every epoch — a Pipeline is
# re-iterable, so call get_iterator() afresh each epoch (no rebuild needed).
for epoch in range(num_epochs):
    for batch in pipeline.get_iterator(timeout=900):
        train_step(batch)
```

## Efficiency Principles

1. **Test stage boundaries.** Compare separate I/O, CPU, and GPU `.pipe()` stages with independent `concurrency` against fused alternatives. Keep the end-to-end winner; do not split an existing loader before migration parity.
2. **Respect measured resource limits.** Use the actual CPU allocation and observed end-to-end throughput, contention and memory/reliability limits. Generic 40% CPU or `cores / 8` heuristics are not proof of interference or unconditional Phase 2/3 vetoes. An existing-loader migration still requires the initial matched-resource parity gate.
3. **Use `spdl.io` for media.** Replace Pillow/TorchVision/torchaudio with `spdl.io` for image/video/audio — it releases the GIL, keeps data in native format until batch creation, and converts zero-copy into one contiguous batch tensor.
4. **Async stage functions: pass them as-is.** `.pipe()` accepts both sync (`def`) and async (`async def`) callables. Pass a coroutine function **directly** — SPDL awaits it on its own event loop and drives up to `concurrency` of them at once on a single thread, which is ideal for I/O-bound work.

   ```python
   async def fetch(key):
       async with session.get(url(key)) as resp:
           return await resp.read()

   .pipe(fetch, concurrency=32)   # CORRECT — coroutine function passed as-is
   ```

   When an async op also does synchronous work (decode, transform), give the stage an executor and offload that work with `spdl.pipeline.run_in_stage_executor`: `.pipe(load, concurrency=16, executor=ThreadPoolExecutor(1))`, then `await run_in_stage_executor(decode, data)` inside `load`. `concurrency` still bounds the items in flight; the executor's `max_workers` bounds the sync calls. Inside `.to()` regions each worker builds its own pool from that executor. Without an executor, the helper uses the pipeline's thread pool.

   **Do not** wrap it as `asyncio.run(fetch(x))`: that spins up and tears down a brand-new event loop on every single item — pure per-item overhead — and forces the work onto pipeline worker threads instead of running as cheap cooperative coroutines on SPDL's shared event loop.
5. **`transfer_tensor_h2d` for GPU.** Use `spdl.io.transfer_tensor_h2d` in a dedicated `ThreadPoolExecutor(max_workers=1)` so it gets its own CUDA stream and overlaps transfer with compute.
6. **Preserve the batch contract.** Use aggregate/collate semantics appropriate to the workload; retain the original batch membership and partial-batch policy when migrating. Do not add `drop_last=True` as an unchecked architecture optimization.
7. **Iterate with a timeout.** Prefer `pipeline.get_iterator(timeout=<seconds>)` over `for batch in pipeline` / manual `next()` — it prevents jobs from hanging forever on a stall.

## Diagnose CPU, kernel time, page faults and memory

When stage statistics show which stage is slow but not why, or the loader keeps up but costs too much CPU or memory, add `spdl.pipeline.SystemMonitor` first: `build_pipeline(..., background_tasks=[partial(SystemMonitor, interval=10, output_path=...)])` in the main process covers the main process, the forkserver and every region worker, with per-process and per-thread-name faults, user and kernel CPU, context switches and memory, plus the cgroup's CPU throttling and pressure stall. Read the signals together, per process first: kernel time up with user time flat and faults up points at memory churn, throttling or CPU pressure at a CPU-starved loader, and a split between workers running the same code at per-process state such as the allocator's purge timing. Give important stages their own executor with a `thread_name_prefix` so they show up by name in region workers, and in the main process on Python 3.14+ (whether a dedicated pool also changes performance is a separate, measured question; see the region note below); for stages that share a thread pool, add `getrusage(RUSAGE_THREAD)` deltas around the sync op body and sum totals and item counts across workers before dividing. The signals and how to read them are in {ref}`Monitoring CPU, page faults, memory and pressure of a data loader <thread-resource-usage>`, and a case study is in {ref}`Debugging the kernel time of a cached loader <case-page-faults>`.

## Initialize independent I/O resources concurrently

Source/client initialization belongs in baseline pipeline construction, not only in later optimization. When the APIs support it, initialize independent network clients, source handles and related I/O resources concurrently under a bounded startup budget; do not open one source and wait for its first read before even starting the next. Keep genuinely dependent initialization ordered and propagate initialization failures before publishing a usable source.

Create resources in the process/thread/event loop that owns them; do not send live network clients across a spawn/fork boundary. Bound connections, file descriptors, CPU and retained memory, clean up partially initialized resources on error/cancellation, and wait for readiness before a stage uses a handle. On resume, restore the source cursor before starting exactly one prefetch sequence. Async initialization can be awaited on its owning loop; avoid `asyncio.run()` bridges in per-item work. Use the existing stage concurrency for fetching once resources are ready; it does not automatically parallelize an expensive source constructor.

## Going to Production: Benchmark MTP and MP Regions

For production training, compare relevant MTP, multiprocessing-region and
threading candidates in Phase 2 after the control is established. There is no
mandatory winner or required list for every data modality. Keep adjacent region
processing in-worker, preserve data/order/state semantics, and avoid per-stage
process executors that add repeated IPC. Use the maintained architecture recipes.

Inside a region, sync stages share the worker's thread pool. A stage can get its
own pool with `executor=ThreadPoolExecutor(n)`: each worker builds a dedicated pool
of `n` threads for it, and the stage is left out of the shared pool's size. Do not
use this by default: try it when synchronous work in an async stage, or a CPU-heavy
stage, competes with other stages for the shared pool and you have measured that
this costs time, or when a stage that allocates and frees large per-item or
per-batch buffers (decode, transform, collate) shows high page faults or kernel
time on the shared pool. On its own threads, such a stage reuses the memory its
previous call freed under allocators that keep freed memory per thread or per
arena, such as jemalloc: {ref}`Thread pools and arenas <jemalloc-thread-pools>`. The executor must be freshly constructed; process
pools and other executor types are rejected at build time. When this helps and what it
costs: {ref}`Dedicated thread pools for stages <dedicated-stage-threads>`.

Keep GPU work in the appropriate trainer-side frontend. An outer
`run_pipeline_in_subprocess()` wrapper around a region is a measured optional
orchestration choice, not mandatory. Callables and region-boundary values must
be picklable and resource ownership/lifetime must be validated.

For optional construction and pickling/transfer examples, use the bundled `pipeline_patterns.md`; `migrating_to_spdl_pipeline.md` owns baseline parity, not the construction catalog. The maintained optimization reference map routes architecture recipes and the post-finalization parameter sweep separately.

## Pipeline Lifecycle and Cleanup

A `Pipeline` cleans itself up, so holding a reference to one is safe. It drains its background thread and any worker processes/subinterpreters on two occasions: when it is garbage collected (via `weakref.finalize`), and — if a reference is still held when the program ends — at the very start of interpreter finalization, via a hook `Pipeline.start()` registers with `threading._register_atexit`. You do **not** have to call `Pipeline.stop()` for cleanup to happen, keeping the `Pipeline` alive as an attribute is fine, and it is in fact **required** for a `continuous=True` source re-iterated across epochs, since the same object must survive to be iterated again. (See `Pipeline.start`'s docstring for why the exit hook uses `threading._register_atexit` rather than `atexit`.)

Releasing the reference (or calling `Pipeline.stop()`) as soon as you are done is still good hygiene — it frees the worker processes and memory promptly instead of at GC/exit — but it is no longer needed to avoid a hang.

This matters when a framework stashes the loader on a long-lived object. TorchTNT, for example, holds the dataloader on its `State` (`PhaseState._dataloader`) until the process exits. This no longer hangs the run (the exit hook cleans the pipeline up), but if you want its resources released as soon as training ends (e.g. between fit and eval) rather than at exit, detach it and force a collection with a callback:

```python
import gc

from torchtnt.framework.callback import Callback
from torchtnt.framework.state import State
from torchtnt.framework.unit import TEvalUnit, TPredictUnit, TTestUnit, TTrainUnit


class DetachDataloaderCallback(Callback):
    """Optional: drop TNT's dataloader refs at train end so the SPDL Pipeline
    (and its workers) are released promptly, instead of lingering on State until
    the pipeline is cleaned up at exit."""

    def on_train_end(self, state: State, unit: TTrainUnit) -> None:
        self._detach(state)

    def on_exception(
        self,
        state: State,
        unit: TTrainUnit | TEvalUnit | TPredictUnit | TTestUnit,
        exc: BaseException,
    ) -> None:
        # on_train_end does not fire on failure/preemption, so reap here too.
        self._detach(state)

    def _detach(self, state: State) -> None:
        for phase_state in (state.train_state, state.eval_state):
            if phase_state is not None:
                phase_state._dataloader = None  # pyre-ignore[8]
        gc.collect()
```

## Structuring the Construction Code

When code builds a `Pipeline` (or `PipelineConfig`) in more than one shape — e.g. a script that supports several execution modes, or a loader with optional stages — keep **each pipeline's construction in one place**. The maintainability win is being able to read a single fluent chain top-to-bottom and see the whole pipeline; it is lost when the construction is scattered across helpers that each tack on a few stages.

**Route at the top, then let each builder own its whole chain.** Dispatch on the mode/variant first, and have each branch build its pipeline as a single uninterrupted `PipelineBuilder().add_source(...)...add_sink(...).build()` chain:

```python
def build_pipeline_for_mode(mode, ...):
    match mode:
        case "mt":
            return _build_mt_pipeline(...)
        case "mp":
            return _build_mp_pipeline(...)
        case "mtp":
            return _build_mtp_pipeline(...)
        case _:
            raise ValueError(f"unknown mode: {mode!r}")

def _build_mt_pipeline(...):
    return (
        PipelineBuilder()
        .add_source(...)
        .pipe(...)
        .aggregate(...)
        .add_sink(...)
        .build(num_threads=...)
    )
```

**Extract a shared builder only when the variants differ purely by argument.** When two modes really do produce the identical chain except for one value (say a region target or a buffer size), factor out *the entire chain* into a helper parameterized by that value — never a helper that builds only part of it:

```python
def _build_subprocess_pipeline(args):
    return _build_local_pipeline(args, ProcessPoolExecutorConfig(max_workers=args.n))
def _build_subinterp_pipeline(args):
    return _build_local_pipeline(args, InterpreterPoolExecutorConfig(max_workers=args.n))

def _build_local_pipeline(args, target: ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig):
    return (
        PipelineBuilder()
        .add_source(...)
        .aggregate(...)
        .to(target)
        .pipe(decode)
        .to(MAIN_PROCESS)
        .add_sink(...)
        .build(num_threads=args.n)
    )
```

Apply that test honestly — it holds only when the chains are otherwise identical. A variant that changes the *stage graph* does **not** qualify, even if it superficially sounds like "the same thing with a different executor." For example, a PyTorch-`DataLoader`-style mode that aggregates the source into batches *first* and hands each whole batch to a process worker (download + decode + transform fused into one stage) is not "the thread mode with a process executor" — it has a different topology and gets its own complete builder.

**Anti-pattern — partial-construction helpers.** Do **not** write helpers that take a half-built `PipelineBuilder`, append a few stages, and return it for the caller to continue chaining. This splits one pipeline's definition across several functions and forces the reader to jump between them to reconstruct the shape:

```python
# DON'T: the pipeline's stages are scattered across _add_cache_variants and the caller
builder = (
    _add_cache_variants(builder, cache_dir=cd)   # appends some stages, returns builder
    .aggregate(batch_size, drop_last=True)        # caller appends more
    .pipe(decode, executor=executor)
)
```

When variants genuinely differ in topology (not just an argument), inline each one as its own complete chain in a branch, even at the cost of repeating the common `add_source`/`add_sink`/`build` boilerplate — one readable chain per variant beats a deduplicated tangle.

**A `PipelineConfig` is a complete artifact, not a partial build.** Returning `builder...add_sink(...).get_config()` from a helper is fine: a config is a finished, picklable pipeline spec. It is the right tool when the *same* topology must be materialized more than one way — e.g. `build_pipeline(config, ...)` to run in-process versus `run_pipeline_in_subprocess(config, ...)` for an MTP-style subprocess stage — letting one topology definition serve every mode without splitting its construction. Note that a config sent to `run_pipeline_in_subprocess` is pickled: every stage op must be picklable (module-level functions / `functools.partial`, not closures), and a live `ProcessPoolExecutor` can't ride along — use `PriorityProcessPoolExecutor(...).get_executor()` for a process-pool stage that must survive into the subprocess.

## Checklist

- [ ] Operations classified by nature; stage boundaries measured, retaining fused work when splitting loses
- [ ] I/O stages high concurrency (16-32); CPU stages moderate (4-8); GPU transfer isolated (1 worker)
- [ ] Media decoding uses `spdl.io` (not Pillow/TorchVision) where applicable
- [ ] Async functions passed to `.pipe()` as-is (no `asyncio.run()` wrapping)
- [ ] Batching uses `.aggregate()` + an explicit collate stage
- [ ] Total concurrency fits the actual allocation and measured end-to-end resource/reliability limits
- [ ] Relevant architecture candidates compared after the control is established; no mandatory MTP/MP list or outer wrapper
- [ ] Iterated via `get_iterator(timeout=...)`
- [ ] Pipeline assembled explicitly with `PipelineBuilder` or a complete `PipelineConfig`, not a boxed loader
- [ ] Each pipeline shape is a single readable builder chain (no partial-construction helpers)
- [ ] Long-lived holders (e.g. TorchTNT `State`) release the `Pipeline` reference promptly to free resources (optional hygiene; cleanup at exit is automatic)
