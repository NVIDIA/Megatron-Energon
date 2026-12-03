<!--- Copyright (c) 2025, NVIDIA CORPORATION.
SPDX-License-Identifier: BSD-3-Clause -->

# Speeding up dataset construction with metadata snapshots

Use a snapshot when multiple loaders construct datasets from the same immutable
recipe and metadata. Energon reuses the recorded metadata and reads anything
uncaptured from storage as usual. The snapshot contains no sample data or
checkpoint state.

## Create once and reuse

Run creation in one process before starting training. Use a filesystem path
that every process constructing a loader can read, and create its parent
directory first. The snapshot is written when the context exits successfully.
During creation, `max_file_bytes` sets the limit for each captured file (64 MiB
by default). Exceeding it fails creation. The total captured contents are also
limited to 64 MiB.

For example, with a prepared text WebDataset:

```python
from megatron.energon import WorkerConfig, get_savable_loader, get_train_dataset
from megatron.energon.epathlib.metadata_snapshot import use_metadata_snapshot

snapshot_path = "/shared/loader-metadata.snapshot"


def build_dataset(worker_config):
    return get_train_dataset(
        "/datasets/my-text-dataset",
        worker_config=worker_config,
        batch_size=8,
        shuffle_buffer_size=1000,
        max_samples_per_sequence=None,
    )


with use_metadata_snapshot(snapshot_path, create=True):
    build_dataset(WorkerConfig(rank=0, world_size=1, num_workers=0))
```

After creation succeeds, each loader owner uses its usual worker configuration
and the same logical dataset paths. Exit the context before starting workers
or iterating the loader.

```python
with use_metadata_snapshot(snapshot_path):
    dataset = build_dataset(worker_config)  # This rank's configuration.

with get_savable_loader(dataset) as loader:
    for batch in loader:
        train_step(batch)
```

Recreate the snapshot when the recipe or dataset metadata changes.

See [the package format](../internals/epath_storage.md#metadata-snapshot-package-format)
for details on what is captured.
