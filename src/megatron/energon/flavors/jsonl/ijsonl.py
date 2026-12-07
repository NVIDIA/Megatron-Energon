# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import struct
from typing import BinaryIO, Tuple, Union

from megatron.energon.edataclass import edataclass
from megatron.energon.epathlib import EPath
from megatron.energon.epathlib.metadata_snapshot import active_capture, active_snapshot
from megatron.energon.flavors.common.offset_index import OffsetIndexReader
from megatron.energon.worker_local import WorkerLocalFields

IDX_SUFFIX = ".idx"


@edataclass
class IJsonlSamplePointer:
    """
    Points to a sample inside some jsonl file on disk.
    """

    # The index of the sample in the jsonl file.
    index: int

    # The byte offset of the sample in the jsonl file.
    byte_offset: int
    # The size of the sample in the jsonl file.
    byte_size: int


class IJsonlIndexReader(OffsetIndexReader):
    _index_path: EPath

    def __init__(self, jsonl_path: Union[EPath, str], *, read_ahead_windows: int = 0):
        self._index_path = EPath(jsonl_path).with_suffix(IDX_SUFFIX, replace=False)
        super().__init__(self._index_path, read_ahead_windows=read_ahead_windows)

    @staticmethod
    def count_samples(jsonl_path: EPath | str) -> int:
        """Count samples from the offset-index size without opening the index.

        Each sample has an 8-byte offset, followed by one terminal offset marking
        the end of the data file. Reject truncated indexes instead of rounding down.
        """
        index_path = EPath(jsonl_path).with_suffix(IDX_SUFFIX, replace=False)
        return IJsonlIndexReader._offset_count(index_path, index_path.size()) - 1

    @staticmethod
    def _offset_count(index_path: EPath, size: int) -> int:
        if size < 8 or size % 8:
            raise ValueError(f"Invalid JSONL offset index size for {index_path}: {size}")
        return size // 8

    def __len__(self) -> int:
        return self._offset_count(self._index_path, self._reader.size)

    @staticmethod
    def size(jsonl_path: EPath) -> int:
        with IJsonlIndexReader(jsonl_path) as reader:
            return reader[len(reader) - 1]

    @staticmethod
    def is_current(jsonl_path: EPath) -> bool:
        if (snapshot := active_snapshot()) is not None:
            if str(jsonl_path) in snapshot.jsonl_index_current:
                return snapshot.jsonl_index_current[str(jsonl_path)]
        # Compare sizes only: copies and uploads do not preserve modification times.
        index_path = jsonl_path.with_suffix(IDX_SUFFIX, replace=False)
        current = index_path.is_file() and jsonl_path.size() == IJsonlIndexReader.size(jsonl_path)
        if (capture := active_capture()) is not None:
            capture.snapshot.jsonl_index_current[str(jsonl_path)] = current
        return current


class IJsonlIndexWriter:
    final_name: EPath
    ijsonl: BinaryIO
    jsonl_path: EPath
    tmp_name: EPath

    def __init__(self, jsonl_path: EPath):
        self.jsonl_path = jsonl_path
        self.final_name = jsonl_path.with_suffix(IDX_SUFFIX, replace=False)
        self.tmp_name = jsonl_path.with_suffix(IDX_SUFFIX + ".tmp", replace=False)
        self.ijsonl = self.tmp_name.open("wb")

    def append(self, offset: int):
        self.ijsonl.write(struct.pack("Q", offset))

    def close(self, finalize: bool = True):
        self.ijsonl.close()
        if finalize:
            self.tmp_name.move(self.final_name)
            if self.jsonl_path.is_local():
                # To ensure the final file permissions match the jsonl path in the local setting.
                # Copy permissions from jsonl_path to final_name, making sure the owner can read and write.
                try:
                    self.final_name.local_path().chmod(
                        self.jsonl_path.local_path().stat().st_mode | 0o600
                    )
                except OSError:
                    # Just ignore the error, it's not a big deal.
                    pass
        else:
            self.tmp_name.unlink()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close(finalize=exc_val is None)


class CachedIJsonlOffsetReader(WorkerLocalFields):
    """Keep one worker-local index reader for a JSONL file."""

    jsonl_file: EPath
    ijsonl_index_reader: IJsonlIndexReader | None
    _read_ahead_windows: int

    _worker_local_fields = {"ijsonl_index_reader": lambda: None}

    def __init__(self, jsonl_file: Union[str, EPath], *, read_ahead_windows: int = 0):
        self.jsonl_file = EPath(jsonl_file)
        self._read_ahead_windows = read_ahead_windows
        self.ijsonl_index_reader = None
        self._reader()

    def _reader(self) -> IJsonlIndexReader:
        if self.ijsonl_index_reader is None:
            self.ijsonl_index_reader = IJsonlIndexReader(
                self.jsonl_file, read_ahead_windows=self._read_ahead_windows
            )
        return self.ijsonl_index_reader

    def close(self):
        if self.ijsonl_index_reader is not None:
            self.ijsonl_index_reader.close()
            self.ijsonl_index_reader = None

    def get_ijsonl_byte_offset(self, sample_offset: int = 0) -> Tuple[int, int]:
        return self._reader().byte_range(sample_offset)

    def __len__(self) -> int:
        if self.ijsonl_index_reader is None:
            return IJsonlIndexReader.count_samples(self.jsonl_file)
        return len(self.ijsonl_index_reader) - 1

    def get_total_size(self) -> int:
        reader = self._reader()
        return reader[len(reader) - 1]
