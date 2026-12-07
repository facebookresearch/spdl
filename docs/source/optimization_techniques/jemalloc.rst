.. _understanding-jemalloc:

Understanding jemalloc
======================

.. py:currentmodule:: spdl.pipeline

A memory allocator sits between a program and the operating system. When the program needs
memory, for example a buffer to decode a video frame into, it calls ``malloc``, and when it
is done with the memory, it calls ``free``. The allocator gets memory from the operating
system in large chunks, hands out pieces of it, and decides what to do with the memory that
the program frees: keep it for the next request, or give it back to the operating system.

These decisions usually go unnoticed, but data loaders can make them visible. A loader
allocates and frees large buffers at a high rate: compressed media, decoded frames, collated
batches.

- If the allocator gives freed memory back too early, the next buffer has to come from the
  operating system again. The first time the program touches each new page of that memory,
  the kernel handles a *page fault*. Many page faults show up as kernel CPU time, and they can
  slow the loader down.
- If the allocator keeps freed memory too long, the process holds memory that it does not
  use, and its *resident memory*, the physical memory it occupies, can grow far beyond what it
  needs.

jemalloc is the allocator of many production binaries, and a common replacement for the
default allocator of glibc. This page explains how jemalloc manages memory, how it interacts
with SPDL's thread pools, which of its settings matter for data loading, and how to change
and check them. No prior knowledge of jemalloc is assumed; terms are introduced as they come
up.

:ref:`case-jemalloc` shows three production workloads where changing one setting helped. The
measurements that reveal allocator problems (page faults, kernel CPU time and resident
memory), and how to collect them, are described in :ref:`thread-resource-usage`.

How jemalloc manages memory
---------------------------

The figure below shows the main parts of jemalloc and how they interact when the threads of
a process allocate and free memory. The list after the figure describes each part.

.. figure:: /_static/data/jemalloc_architecture.png
   :alt: One process. Python calls malloc and free for buffers larger than 512 bytes. Each of
         four threads has its own thread cache for small sizes. On a cache miss or flush, a
         thread goes to the one arena it is bound to: threads 1 and 2 to arena 0, threads 3
         and 4 to arena 1. Each arena holds bins for small sizes, extents for larger sizes,
         and its freed dirty and muzzy pages. Requests above oversize_threshold go to the
         oversize arena. Arenas get pages from the kernel with mmap and page faults, and
         return them with madvise after the decay time; the oversize arena returns them at
         once.

   Threads, thread caches, arenas and the kernel. Each arena keeps its own freed pages and
   returns them to the kernel on its own schedule.

The parts that matter when tuning jemalloc for a data loader:

- **Thread cache (tcache).** Each thread keeps a small cache of recently freed blocks,
  grouped by size class, and serves small allocations from it without a lock. Only small
  sizes are cached (up to 32 KiB by default, ``tcache_max``). In a Python process, CPython's
  own allocator already serves objects of 512 bytes or less, so jemalloc mostly sees the
  larger buffers: bytes objects, NumPy arrays, tensor storage. Those bypass the thread cache.
- **Arenas.** Requests the thread cache cannot serve go to an arena. By default jemalloc
  creates four arenas per CPU (``narenas``) and binds each thread to one arena for its
  lifetime, to reduce lock contention. Memory freed into one arena can be reused only by
  allocations from the same arena.
- **Dirty, muzzy, returned.** Freed pages are not returned to the kernel at once. They stay
  *dirty* (mapped and immediately reusable) for ``dirty_decay_ms``, 10 seconds by default;
  then they are *muzzy* (marked with ``madvise(MADV_FREE)``, reclaimable by the kernel) for
  ``muzzy_decay_ms``; then they are returned with ``madvise(MADV_DONTNEED)``. A page that is
  returned and then used again costs a minor page fault and a fresh zeroed page.
- **Large allocations.** Requests above ``oversize_threshold`` (8 MiB by default) go to a
  dedicated arena that returns freed memory immediately, so reusing that memory always
  costs page faults.

.. figure:: /_static/data/jemalloc_page_lifecycle.png
   :alt: A page in use becomes dirty when freed, muzzy after dirty_decay_ms (MADV_FREE),
         and returned after muzzy_decay_ms (MADV_DONTNEED). malloc reuses a dirty page
         without a fault, a muzzy page with a fault only if the kernel reclaimed it, and a
         returned page with page faults on fresh zeroed pages. Decay -1 keeps pages dirty,
         decay 0 skips a state, and arena.<i>.purge returns dirty and muzzy pages now.

   What happens to a page after ``free()``, and the settings that control each step.

For data loaders, this design has two consequences:

- A buffer that is freed and then allocated again after more than the decay time has to be
  faulted in again every time. The page faults show up as kernel CPU time, and they cost more
  when many threads fault in and return memory at the same time.
- Each arena keeps its own freed pages. With many arenas, the memory a process holds can be
  several times the memory it actually uses.

.. _jemalloc-thread-pools:

Thread pools and arenas
-----------------------

By default, SPDL runs the synchronous stages of a pipeline, or of a worker in a
:py:meth:`~PipelineBuilder.to` region, on one shared thread pool: each call runs on whichever
thread is free (see :ref:`dedicated-stage-threads`). Together with jemalloc's per-thread
state, that decides where a buffer is freed and where it can be reused:

- **The thread cache is not the part that matters for large buffers.** It holds only small
  sizes, so decompressed items, collated batches and their intermediates go to the arenas
  directly. A small block freed on another thread goes into that thread's cache and is flushed
  back to its arena later, which costs a lock, not page faults.
- **Freed memory stays in the arena that allocated it.** Each thread is bound to one arena,
  and with four arenas per CPU, the few threads of a worker usually get one each. A buffer goes
  back to the arena that allocated it, whichever thread frees it, and only threads bound to
  that arena can reuse its pages.
- **On a shared pool, the next batch is usually allocated by a different thread.** The steps of
  one item run on different threads, and a stage's next call runs on whichever thread is free.
  The batch-sized buffers that one thread freed wait in its arena while another thread, bound
  to another arena, takes new pages for the next batch and faults them in. The waiting pages
  are reused only if their thread allocates the same sizes before the decay returns them.
- **On a dedicated pool, a stage runs on the same thread every time** (for example
  ``executor=ThreadPoolExecutor(1)``), so each batch reuses the pages that the previous batch
  freed in the same arena.

The two levers add up: a dedicated thread makes freed memory land where the next batch
allocates, and a longer decay keeps it there until then. In one production loader (loader B
in :ref:`dedicated-stage-threads`, investigated in :ref:`case-page-faults`), the transform
took 114 page faults per row with all its stages on the worker's shared pool, 60-63 with the
cache reads on a pool of their own, about 29 with the transform and the collate on a thread
each, and about 7 with a 60 s decay on top; the loader it replaced took 57. In another loader
(loader A), running the whole per-batch work, collation included, on a 1-thread executor cut
the transform's faults from 152.5 to 90.3 per row and made epochs 9.6% faster. This mechanism
fits the measurements; per-arena statistics were not collected to confirm it.

Settings that matter
--------------------

jemalloc has many settings. The ones below matter most for data loading.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Setting
     - Effect
   * - ``dirty_decay_ms``
     - How long freed pages stay mapped before jemalloc starts returning them. Longer means
       fewer faults and less kernel time, and more resident memory. ``-1`` never returns them;
       ``0`` returns them immediately.
   * - ``muzzy_decay_ms``
     - The second stage of the same process. The default depends on the jemalloc version and
       build, so read it from your build (see below) instead of assuming it.
   * - ``narenas``
     - The number of automatic arenas. Fewer arenas share freed memory better and hold less
       of it, at the risk of lock contention between threads.
   * - ``percpu_arena``
     - ``percpu`` or ``phycpu`` binds arenas to CPUs instead of threads, so threads that run on
       the same CPU share freed memory.
   * - ``oversize_threshold``
     - Size above which requests use the dedicated arena that returns memory immediately.
       Raising it lets large buffers be reused without faults, and keeps them resident.
   * - ``background_thread``
     - Return freed memory from jemalloc's own background threads instead of from the
       application threads that happen to call into the allocator.
   * - ``tcache``, ``tcache_max``
     - Turn the thread cache off, or change the largest size it caches.

Every setting and its exact meaning in your version is in the
`jemalloc manual <https://jemalloc.net/jemalloc.3.html>`_. The knowledge base lists the
allocator techniques with their guards in
:doc:`Memory and allocators </knowledge_base/_generated/optimization/techniques/process_runtime/memory_allocators>`.
One guard applies before any decay change: on some kernels, native code has crashed under
memory pressure during lazy purge (``MADV_FREE``). There, purge eagerly with
``MADV_DONTNEED`` instead (in jemalloc, ``muzzy_decay_ms:0``), and confirm with a system-call
trace that the allocator no longer issues ``MADV_FREE``.

When changing a setting helps
-----------------------------

The production cases in :ref:`case-jemalloc` changed the decay in opposite directions, and
both helped:

- **Keeping freed memory longer** (decay ``-1`` in one training loader, 60 s in another).
  Each batch allocated again the few hundred MB that the previous batch had freed a few
  seconds earlier. With the 10 s default, jemalloc returned those pages between batches, so
  every batch faulted them in again as fresh zeroed pages, and the faults showed up as kernel
  time. With a longer decay, every batch reused the same dirty pages without a fault. Page
  faults and kernel time fell; resident memory rose by the memory kept.
- **Returning freed memory sooner** (a purge after each output file in a job that prepares a
  training dataset; a
  process-wide decay of ``0`` had a similar effect). Each file allocated buffers as large as
  the file, hundreds of MB, that were freed and not needed again soon, and the freed pages
  were spread across many arenas. During the 10 s decay they piled up to several times the
  live data. Returning them right after each file halved peak memory, and relieving memory
  pressure also made the job faster.

The difference is how soon freed memory is needed again: keep it when the same sizes come
back within the decay time, and return it when they do not. The signs to look for:

- **Faults and kernel time that rise while user time stays flat**, in a stage that allocates
  large per-item or per-batch buffers: the allocator may be returning memory that is needed
  again. Try a longer ``dirty_decay_ms``, and report resident memory next to the result.
- **Workers that differ in faults while running the same code:** per-process allocator state,
  such as the timing of the purge, is a likely cause, and a longer decay can even them out.
- **A stage whose faults rise when it shares a thread pool with other stages:** give it a
  dedicated executor so its allocations and frees stay on one thread and one arena
  (:ref:`jemalloc-thread-pools`).
- **Resident memory far above live data** (``resident`` minus ``active`` in jemalloc's
  statistics), in a workload whose large buffers are not reused soon: return memory sooner,
  with a shorter decay, an explicit purge after the large work, or fewer arenas.
- **A library that needs an allocator behaviour:** prefer a targeted action, such as a purge
  after its own large work, to changing a process-wide setting, and leave the process-wide
  settings to the application.

How to change the settings
--------------------------

There are two ways to change jemalloc's settings: before the process starts, with an
environment variable, or while it runs, with jemalloc's control interface, ``mallctl``.

Before the process starts
~~~~~~~~~~~~~~~~~~~~~~~~~

jemalloc reads the ``MALLOC_CONF`` environment variable when it
initializes::

   MALLOC_CONF=dirty_decay_ms:60000,muzzy_decay_ms:60000 python train.py

Worker processes started with ``spawn`` or ``forkserver`` inherit the environment, so the
setting covers them too. A jemalloc built with a symbol prefix reads a prefixed variable (for
example ``JE_MALLOC_CONF``). The setting applies to the whole process, including code that is
not part of the loader.

While the process runs
~~~~~~~~~~~~~~~~~~~~~~

``mallctl`` reads and changes settings in a running process. From Python it is
reachable with ``ctypes`` when the process's ``malloc`` is jemalloc. The function below sets
the decay times for the arenas created later (``arenas.*``) and for the existing ones
(``arena.<i>.*``):

.. code-block:: python

   import ctypes
   import errno

   def _mallctl():
       mallctl = getattr(ctypes.CDLL(None), "mallctl", None)  # None without jemalloc
       if mallctl is not None:
           mallctl.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_size_t]
           mallctl.restype = ctypes.c_int
       return mallctl

   def set_decay(decay_ms: int) -> bool:
       """Set dirty and muzzy decay of this process; -1 keeps freed memory.

       Returns False, changing nothing, when the process does not use jemalloc,
       and raises OSError when jemalloc rejects a setting.
       """
       if (mallctl := _mallctl()) is None:
           return False
       value = ctypes.c_ssize_t(decay_ms)

       def write(name: bytes) -> int:
           return mallctl(name, None, None, ctypes.byref(value), ctypes.sizeof(value))

       # The default for arenas created later.
       for name in (b"arenas.dirty_decay_ms", b"arenas.muzzy_decay_ms"):
           if err := write(name):
               raise OSError(err, f"mallctl {name.decode()}")
       # The arenas that already exist.
       narenas = ctypes.c_uint(0)
       size = ctypes.c_size_t(ctypes.sizeof(narenas))
       if err := mallctl(
           b"arenas.narenas", ctypes.byref(narenas), ctypes.byref(size), None, 0
       ):
           raise OSError(err, "mallctl arenas.narenas")
       for i in range(narenas.value):
           for kind in ("dirty", "muzzy"):
               name = f"arena.{i}.{kind}_decay_ms".encode()
               # EFAULT: an arena that was never created; it takes the default above.
               if (err := write(name)) not in (0, errno.EFAULT):
                   raise OSError(err, f"mallctl {name.decode()}")
       return True

A setting changed at run time is inherited by ``fork`` children, but not by processes started
with ``spawn`` or ``forkserver``, so apply it in each worker. With a process region, the
worker initializer does that:

.. code-block:: python

   from spdl.pipeline.defs import ProcessPoolExecutorConfig

   region = ProcessPoolExecutorConfig(
       max_workers=8, initializer=set_decay, initargs=(60_000,)
   )

``mallctl`` can also act on demand. Writing to ``arena.4096.purge`` (4096 is
``MALLCTL_ARENAS_ALL`` in jemalloc 5) returns the freed memory of every arena right away:

.. code-block:: python

   mallctl = _mallctl()
   if mallctl is not None:  # only when the process uses jemalloc
       mallctl(b"arena.4096.purge", None, None, None, 0)

Checking and measuring
----------------------

Before attributing anything to jemalloc's settings, check that the process uses jemalloc at
all. ``_mallctl()`` above returns ``None`` when the process's ``malloc`` is not jemalloc, for
example when CPython uses glibc's allocator, or when a copy of jemalloc is linked into an
extension with a symbol prefix. To use jemalloc in a program that does not link it, preload
it with ``LD_PRELOAD``.

To see which settings a process runs with, ``MALLOC_CONF=stats_print:true`` prints the
settings and statistics when the process exits; with many worker processes, every one of them
prints. In a running process, ``mallctl`` reads ``opt.dirty_decay_ms`` (the value at
start-up) and ``arena.0.dirty_decay_ms`` (the current value).

Besides faults per item, kernel CPU and resident memory (see
:ref:`thread-resource-usage`), jemalloc's own statistics separate live data from freed memory
it keeps. After writing to ``epoch`` to refresh them, ``stats.allocated`` is the memory the
program uses, ``stats.active`` the pages holding it, and ``stats.resident`` the memory
jemalloc has mapped and touched. ``resident`` minus ``active`` is, for the most part, freed
memory waiting to be returned.

What it costs
-------------

Every change trades one resource for another. Keeping freed memory longer (a longer decay,
``-1``, a higher ``oversize_threshold``) lowers page faults and kernel time and raises resident
memory: the processes keep their peak heap, including memory freed early in the run, and the
effect multiplies with the number of worker processes. Returning it sooner (a shorter decay,
an explicit purge, fewer arenas) lowers resident memory and costs page faults, kernel time
and, for a purge, the time of the purge itself. Measure both, and compare resident memory
with the job's memory limit across all workers and ranks before choosing.
