.. _case-jemalloc:

jemalloc settings in three loaders
==================================

Every time a data loader decodes a video, decompresses a record or collates a batch, it asks
the memory allocator for a buffer, and it gives the buffer back when it is done with it. The
allocator does not return that memory to the operating system right away. It keeps it for a
while, so that the next request can reuse it cheaply. How long to keep it is a trade-off:

- If the allocator keeps freed memory longer, the process holds more memory.
- If it returns freed memory sooner, the next request of the same size has to get fresh
  memory from the operating system. The first time the program touches each new page, the
  kernel handles a page fault, and many page faults show up as kernel CPU time.

For most programs, the allocator's defaults balance the two well. Data loaders are unusual:
they allocate and free buffers of hundreds of megabytes many times per second, from many
threads and processes. With that pattern, the defaults can be far from the best balance, in
either direction.

This page describes three production workloads that used jemalloc, a widely used memory
allocator, where changing how long jemalloc keeps freed memory made a large difference:

- In two training data loaders, keeping freed memory longer removed most of the page faults,
  which made one loader faster and the other cheaper to run.
- In a job that prepares a training dataset, by fetching samples, packing them into large
  files and uploading the files to storage, returning freed memory sooner cut the memory each
  worker used by more than half, without slowing the job down.

Which direction helps depends on the workload, and the cases show how to tell. If jemalloc's
terms are new to you, :ref:`understanding-jemalloc` explains the concepts used below (thread
caches, arenas and the decay time) and how to change the settings. The measurements used here
(page faults, kernel CPU time and resident memory) and how to collect them are described in
:ref:`thread-resource-usage`.

Case 1: keeping freed memory for good in a training loader
----------------------------------------------------------

The first workload was the data loader of a training job. Each GPU had about a dozen worker
processes. Each worker prepared batches of about 64 items: it decompressed each item, nearly
2 MB of data, applied augmentations, and collated the items into a batch. Preparing one batch
took about 1.3 seconds of CPU time. Training could only go as fast as the workers produced
batches, so the loader's CPU cost directly limited the speed of training.

While preparing a batch, a worker allocated a few hundred megabytes of buffers and freed them
at the end, and the next batch needed the same amount of memory again shortly after. jemalloc
returns freed memory gradually over its decay time, 10 seconds by default, so part of each
batch's buffers had already been returned to the operating system when the next batch needed
them. The next batch then had to fault that memory in again. We measured this on one worker:
preparing a batch took 1.30 seconds, and 0.46 seconds of that was spent in the kernel,
handling about 40 thousand page faults per batch.

To avoid this, we set jemalloc's decay time to ``-1``, which tells jemalloc never to return
freed memory, in the trainer process and in every worker. Each worker applies the setting
when it starts, from its initializer, with the ``mallctl`` call shown in
:ref:`understanding-jemalloc`.

With the change, preparing the same batch took 0.87 seconds, and only 0.01 seconds of it was
kernel time. Measured on the whole training job after later optimizations of the loader,
jemalloc's default decay made training about 11% slower and used 2.5 times the kernel CPU.

.. figure:: /_static/data/case_jemalloc_1.png
   :alt: Left: CPU time to prepare one batch on one worker, 1.30 s with 0.46 s in the kernel
         with the default 10 s decay, and 0.87 s with 0.01 s in the kernel when freed memory
         is kept. Right: anonymous memory per host, about 500 GB with the default decay and
         about 900 GB when freed memory is kept.

   Keeping freed memory removed almost all kernel time from batch preparation (left), at the
   price of more memory per host (right).

Keeping freed memory has a cost: every process keeps its peak memory for the rest of the run.
When the setting was first introduced, the anonymous memory of a host grew from about 500 GB
to about 900 GB; the later measurement found about 30% more resident memory. Either way, it
was well within the job's memory limit, so the trade was worth it. Kept memory also includes
memory that was needed only once, early in the run: with two batches in flight per worker
instead of one, the host held about 70 GB more at the same speed, so the loader keeps one.

Case 2: a longer decay time evens out the workers of a training loader
----------------------------------------------------------------------

The second workload was another training data loader, with 64 worker processes per host.
Each worker read items from a cache on local disk, decompressed each item into a large
buffer, transformed it, and collated the items into batches. :ref:`case-page-faults` follows
the investigation of this loader step by step; this section focuses on the allocator's part.

The loader kept up with training, but it used more kernel CPU and more memory than the loader
it replaced. Looking at the workers one by one showed something unexpected: they fell into
two groups, and the workers in one group had many more page faults per item than the others,
and were slower. All workers ran the same code on the same kind of data, so the difference
had to come from state inside each process. It came from the timing of jemalloc's decay:
depending on when a worker's freed memory happened to be returned relative to its next
batch, the worker either reused its memory or had to fault it in again.

Two changes fixed this, one after the other:

- The stages that allocate the most, the cache reads, the transform and the collation, were
  given thread pools of their own instead of the worker's shared pool. Each stage then reused
  the memory that its own previous call had freed, instead of memory freed by another stage
  on another thread. :ref:`jemalloc-thread-pools` explains why that matters.
- The decay time was raised from 10 to 60 seconds in each worker, so that freed memory stayed
  until the next batch needed it.

.. figure:: /_static/data/case_jemalloc_2.png
   :alt: Left: page faults per row of the transform stage, 114 on the shared pool, 60 to 63
         with the cache reads on their own pool, about 29 with the transform and collation on
         their own threads, and about 7 with the 60 s decay added; the loader it replaced had
         57. Right: original loader against the final configuration, three runs each, kernel
         CPU 14.3 against 11.7 CPUs per host and page faults per row 80.4 against 21.8 for
         the whole loader.

   Left: the transform's page faults per row as the changes were applied; the dashed line is
   the loader it replaced. Right: the original loader against the final configuration (bars
   are means of three runs; lines span the runs).

The transform's page faults per row fell from 114 to about 7: the thread pools of their own
brought them down to about 29, and the longer decay did the rest. The collation's page faults
fell from about 18 to about 2, mostly from the longer decay. The split between the workers disappeared. The
loader as a whole then ran as fast as the loader it replaced, with about a fifth less kernel
CPU and about a quarter of its page faults. It held about a third more memory (580-611 GiB
of anonymous memory per host against 416-454 GiB, in two runs each), which the hosts could
afford.

Case 3: returning freed memory sooner in a dataset preparation job
------------------------------------------------------------------

The third workload was not a training loader, but a job that prepares a dataset for
training ahead of time, sometimes called dataset ingestion: it converts the original data
into a format that training jobs can read quickly. Each worker process fetched samples, packed them into files of a few hundred
megabytes each, and uploaded the files to storage, finishing a file every few seconds and
writing several at a time.

Here the goal was to reduce memory. The job was fast enough, but its memory use grew with
the size of the files, and larger files were wanted because they make reading the dataset
faster. The question was whether memory could be reduced without slowing the job down.

Peak memory per worker was several times what the files being written needed, and
jemalloc's own statistics showed why. At the peak, only 2.3-2.6 GB was live data, while
7.3-8.4 GB was memory that the program had already freed and jemalloc was still holding, out
of 10.8-11.5 GB resident. Writing a file allocated buffers as large as the file, and once the
file was uploaded, those buffers were not needed again soon. They were spread over many
arenas and waited out the 10-second decay while new files kept coming, so freed memory piled
up.

The fix was to return freed memory right after each file was written: the worker asks
jemalloc to purge every arena (``arena.4096.purge``; ``malloc_trim(0)`` does the same with
glibc's allocator). The purge runs on a separate thread, so it does not block the worker, and
only one purge runs at a time, since a single purge covers the whole process.

.. figure:: /_static/data/case_jemalloc_3.png
   :alt: Left: memory of one worker at its peak before the change, about 2.5 GB of live data,
         about 7.9 GB of freed memory still held, and about 0.9 GB of other memory. Middle:
         peak memory per worker, video dataset 12.4 GB by default, 5.7 GB with a purge after
         each file and 4.5 GB with decay 0; image dataset 7.0 GB by default and 4.1 GB with
         the purge. Right: time per shard, video dataset 362, 202 and 217 s; image dataset
         1,167 and 1,219 s.

   Left: what one worker's memory held at its peak before the change (midpoints of the
   measured ranges). Middle and right: peak memory per worker and time per shard, with the
   default decay, with a purge after each file, and with a decay of 0 for the whole process.

On a video dataset, peak memory per worker fell from 12.4 GB to 5.7 GB. The job did not slow
down: it got faster, from 362 to 202 seconds per shard, because the memory it had been
holding had been slowing it down. Each purge took about 50 ms, about 5 seconds in total per
worker over a 200-second shard. On an image dataset, where samples are small, peak memory
fell from 7.0 GB to 4.1 GB, and the time per shard stayed within a few percent (1,167 and
1,219 seconds). With files four times smaller, the change made little difference: peak memory
changed by only 0.2-0.5 GB.

We also tried a decay time of ``0`` for the whole process, which returns freed memory
immediately everywhere. It lowered the peak further, to 4.5 GB, at 217 seconds per shard. The
library that runs these jobs uses the purge instead, because a decay setting applies to the whole
process, including code that the library does not own. Applications that want the lower peak
can set the decay themselves.

What we learned
---------------

- **Ask how soon freed memory is needed again.** In the two training loaders, every batch
  needed again the memory that the previous batch had just freed, so keeping freed memory
  longer removed most page faults and kernel time, at the price of more memory. In the
  dataset preparation job, the large buffers were not needed again soon, so returning them sooner cut
  memory, and here it also made the job faster.
- **Thread pools matter too.** A stage that runs on the same thread every time reuses the
  memory that its previous call freed. A dedicated thread pool and a longer decay time work
  together.
- **Measure memory and speed together.** Each change traded one for the other, and only
  measurement showed whether the trade was worth it for the workload.
- **Libraries should act narrowly.** A library that needs memory returned can purge after its
  own large work, and leave process-wide settings to the application.
