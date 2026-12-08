# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import sqlite3

from megatron.energon.cache.base import FileStore
from megatron.energon.epathlib import EPath
from megatron.energon.flavors.webdataset.itar_reader import SqliteITarEntryReader
from megatron.energon.media.metadata import MediaMetadataBase, deserialize_media_metadata


class WebdatasetFileStore(SqliteITarEntryReader, FileStore[bytes]):
    """Random access to files inside a prepared WebDataset tar dataset.

    Args:
        dataset_path: Path to the prepared dataset.
        max_open_files: Positive limit on tar readers retained per worker.
    """

    _media_metadata_available: bool | None

    _worker_local_fields = ("_media_metadata_available",)

    def __init__(self, dataset_path: EPath, *, max_open_files: int = 8):
        super().__init__(
            base_path=dataset_path,
            itar_cache_size=max_open_files,
            key_is_full_entryname=True,
            disable_cache=True,
        )
        self._media_metadata_available = None

    def get_path(self) -> str:
        return str(self.base_path)

    def set_max_open_files(self, max_open_files: int) -> None:
        self.itar_files_cache.resize(max_open_files)

    def get_media_metadata(self, key: str) -> MediaMetadataBase:
        if self._media_metadata_available is None:
            try:
                self._media_metadata_available = self.sqlite_reader.db_has_media_metadata()
            except sqlite3.Error as exc:  # pragma: no cover - defensive
                self._media_metadata_available = False
                raise RuntimeError(
                    "Failed to inspect media metadata table. Re-run `energon prepare --media-metadata-by-...`."
                ) from exc

        if not self._media_metadata_available:
            raise RuntimeError(
                "Media metadata is not available for this dataset. "
                "Run `energon prepare --media-metadata-by-...` to generate it."
            )

        try:
            row = self.sqlite_reader.get_media_metadata(key)
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                "Failed to load media metadata. Re-run `energon prepare --media-metadata-by-...`."
            ) from exc

        if row is None:
            raise KeyError(f"Sample {key!r} not found")

        metadata_type, metadata_json = row
        return deserialize_media_metadata(metadata_type, metadata_json)
