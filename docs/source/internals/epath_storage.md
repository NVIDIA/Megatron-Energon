<!--- Copyright (c) 2025, NVIDIA CORPORATION.
SPDX-License-Identifier: BSD-3-Clause -->

(epath-storage)=

# EPath, Mapped Arrays, and Storage

Energon uses `EPath` so dataset code can work with local files and supported remote protocols through a
common path interface. Readers should preserve that abstraction until an operation specifically requires a
local file.

## Path handling

Accept `EPath` or values convertible to it at API boundaries. Use path composition and file operations
provided by `EPath`; converting to `pathlib.Path` or calling built-in `open` too early silently removes
remote support.

Protocol handlers may also compose an auxiliary path with a primary path, as used by mounted or crude
datasets. Keep the original dataset path in configuration and provenance even when bytes are served from a
cache or auxiliary location.

## Positional reads

Use `EPath.open_reader()` for binary reads with known byte offsets:

```python
with path.open_reader() as reader:
    data = reader.read_at(offset, size)
    count = reader.readinto_at(destination, offset)
```

`read_at(offset, size)` returns bytes, filling the requested range or stopping at EOF.
`readinto_at(destination, offset)` fills a writable contiguous buffer and returns the number of bytes
read. Neither operation maintains a file position. Independent calls can run concurrently, but callers
must keep the reader open until their reads finish and coordinate writes to a shared destination buffer.

Local readers default to a 128 KiB read window. Pass `read_window_size` in bytes to change the size,
or set it to zero for sparse reads or callers that already buffer. Set `read_window_count` to the
number of independently advancing ranges sharing the reader. It defaults to one. The reader evicts
the least recently used window when the cache fills. Reads that cross a window boundary use the
underlying stream directly. JSONL payload reads and cached reads of indexed WebDataset Tar shards
use the default size and take their window count from the dataset's parallel shard iterators.

The reader opens eligible local handles during construction when there is descriptor headroom.
Otherwise it opens on first read, size request, or context entry. Call `ensure_open()` to acquire
the handle explicitly.
The reader's `size` property obtains the byte length once. For plain POSIX files, it uses the
opened descriptor even if the path is replaced. For MSC object streams, it reuses MSC's size via
seek-to-end and restores the cursor. Metadata-provider profiles retain their path size semantics.
Call `release_handle()` after reads finish to release the stream and let the next access reopen it.
Close the reader when finished. Each positional reader owns its handle. Reuse that reader for repeated reads
of a file. Separate readers open separate handles, even when they read the same file.
Remote seek/read operations serialize under the reader's lock.
Remote readers use MSC's buffering and cache configuration. Leaving `prefetch_file` unset
inherits MSC's prefetch setting. Pass an explicit boolean to override it for an open.
On first use after a fork, the reader creates a fresh lock. It reuses an eligible POSIX handle
or resolves a fresh MSC client and opens a new stream. MSC object setup completes when the reader
opens, so children do not inherit unfinished download events.

Indexed JSONL reads, offset-index lookups, mapped-array reads without mmap, raw tar-member ranges, and
byte-range file stores use positional readers. Indexed tar parsing also reads headers positionally.
Byte-range stores retain up to eight recently used readers per worker by default. To change that
limit in Python, pass a positive `max_open_files` to `ByteRangeStore`. A read already in progress
keeps its file open until it finishes, even if eviction or store close removes its reader from the cache.
Parquet readers use ordinary file streams. Binidx `.bin` and direct
`.idx` reads use positional readers; the local mmap backend stays mapped.

## Mapped numeric arrays

`map_epath` exposes one-dimensional typed arrays used by indexes. Its backend depends on the path and
options:

- a local path with memory mapping enabled uses `EPathNumpyMappedArray`;
- a remote path, or a request without memory mapping, uses positional reads;
- `copy_to_local` first creates or reuses a local copy and then memory maps it.

The shape is inferred from file size, byte offset, and dtype. Validate that the remaining byte count is
divisible by the dtype size. The abstraction is one-dimensional; multidimensional interpretation belongs
to the caller.

Dtypes containing Python objects are not supported. The positional-read backend fills NumPy-owned
buffers directly; the mmap backend retains its memory mapping.

A stepped slice may read the full byte span between its first and last element and apply the step afterward.
Avoid sparse, extremely wide slices on remote storage when a narrower access pattern is possible.

Pass an open `EPathReader` to `map_epath` to reuse its handle. The array borrows the reader, and
the caller closes the reader after closing the array. Pass an `EPath` when requesting a local copy.

Mapped arrays and readers are context managers and must be closed when the owner is finished. Do not put an
open file, stream, or memory map into dataset configuration or checkpoint state.

## Frozen construction metadata

For snapshot creation, reuse, and lifecycle requirements, see
[Speeding up dataset construction with metadata snapshots](../advanced/metadata_snapshot.md).

### Metadata snapshot package format

The binary snapshot starts with a fixed-size header containing the format
version and index offset, followed by raw file contents and a JSON index.
The JSON index contains four maps keyed by logical EPath strings.
`contents` stores byte offsets and lengths, or `null` for metadata opens that
raised `FileNotFoundError`.
`file_checks` stores `is_file()` results, including `false`. `sizes` stores
file sizes in bytes, and `jsonl_index_current` stores the result of checking
whether the JSONL offset index is current.

Construction code opts in with `EPath.open_metadata()`. On the first successful
open of a file, capture rewinds the live stream and copies it in bounded chunks.
Replay loads the index and opens an independent, seekable view of the requested
byte range.
Index readers open `.idx` files through ordinary storage reads.

## Worker and cache ownership

Worker-local caches normally open storage resources on demand. A forked worker can reuse an already
open plain POSIX `EPathReader` when positional I/O is available. The child uses its own lock, and
its reads do not change the file position. MSC readers that use cursor-based I/O or a metadata
provider reacquire their storage client and stream after a fork.

Single-file JSONL datasets construct readers during dataset construction, so forked workers can
inherit eligible local handles. Sharded datasets construct a reader on demand when a shard enters
the worker's cache. The dataset or worker cache owns those handles until cleanup, and thread
workers manage their own handles.

Byte-range stores, tar readers and indexes, and multi-shard JSONL readers reuse open readers in
bounded worker caches. Each cache closes its least recently used reader when it needs room for
another and releases its remaining readers when the worker closes it.

Parquet streaming slices and indexed reads reuse a Parquet file through the same worker's cache.
The cache pins a file while a slice is reading it. Binidx reads the header and maps each sequence
table through one index reader. Use `EPath.open()` for an independent file stream.

Offset-index caches keep one reader per file rather than one per sequential position. Each sample
lookup fetches its adjacent start and end offsets together, so alternating streams need only one
range read per lookup before MSC's own caching is applied.
For local tar and JSONL training indexes, each open index can retain up to
`parallel_shard_iters` windows of roughly 8 KiB, loaded on demand. Direct index readers
accept a `read_ahead_windows` limit. A value of `0` disables local read-ahead.

Tar sample parsing and raw-member reads share a single cache of `ITarFile` objects and one eviction
limit. Each object owns a positional reader, a next-header offset, and a bounded header read-ahead
buffer. Ordinary headers use `TarInfo.frombuf`; PAX, GNU long-name, and sparse metadata are decoded
by the stdlib from an in-memory prefix. No source stream adapter or parsed-member history is kept.
Member payloads use positional reads or reuse bytes already buffered with a header. Reading raw
members does not change the next-header offset.

Positional readers use `preadv` or `pread` on genuine MSC POSIX handles. Other handles serialize
seek/read under the reader's lock. Files must remain immutable while readers or their caches are active.

When an index is safe to cache locally:

- key the cache by source identity and every option that affects the bytes;
- define freshness checks for source or metadata changes;
- write atomically so another worker cannot observe a partial index;
- treat the cached location as an optimization, not as the dataset's logical identity.

Prepared `.nv-meta` files are part of the dataset configuration contract, while ephemeral cache files are
not.

## Provenance

Every loaded part should retain `SourceInfo` describing where it came from. A `SampleRecord` aggregates
this in `__sources__`, and transformations should propagate it. Provenance is needed for useful error
messages, debugging filters, and tracing samples whose payload came from auxiliary storage.

For a mounted sample, distinguish:

- the logical sample key;
- the primary dataset and shard;
- the physical path used for each part;
- any auxiliary source that supplied the bytes.

Do not replace these with the cache path alone.

## Adding a storage backend

Before adding a new protocol or reader:

1. define seek, range-read, listing, stat, and local-copy capabilities;
2. make unsupported operations fail explicitly;
3. verify path normalization and equality, since paths participate in resume identity;
4. verify cleanup after normal iteration, exceptions, and worker shutdown;
5. test local and remote behavior through the same dataset reader;
6. test empty files, offsets, dtype alignment, slicing, and cache freshness;
7. preserve logical paths and source provenance in configuration and samples.

User-facing remote and auxiliary dataset configuration is documented in
[Remote Datasets](../advanced/remote_dataset.md) and [Crude Datasets](../advanced/crude_datasets.md).
