# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import struct
from abc import ABC, abstractmethod
from contextlib import ExitStack
from io import BytesIO
from typing import BinaryIO, Callable, Generator, Optional, Tuple

import numpy as np

from megatron.energon.epathlib import EPath, EPathMappedArray, EPathReader
from megatron.energon.epathlib.mapped_array import map_epath
from megatron.energon.flavors.common.reader import SamplePartFileReader
from megatron.energon.flavors.common.sample_record import FilteredSample, IndexedRestoreKey
from megatron.energon.source_info import SourceInfo
from megatron.energon.worker_local import WorkerLocalResource

_INDEX_HEADER = b"MMIDIDX\x00\x00"
_INDEX_HEADER_SIZE = 34

# Dtype codes matching megatron.core.datasets.indexed_dataset.DType
_DTYPE_FROM_CODE = {
    1: np.uint8,
    2: np.int8,
    3: np.int16,
    4: np.int32,
    5: np.int64,
    6: np.float64,
    7: np.float32,
    8: np.uint16,
}


def _idx_path(bin_path: EPath) -> EPath:
    return bin_path.parent / (bin_path.name.removesuffix(".bin") + ".idx")


class IIdxReader(ABC):
    """
    Base class for .idx file readers.

    The .idx format (from megatron/core/datasets/indexed_dataset.py):
        Header:  b"MMIDIDX\\x00\\x00" (9 bytes)
        Version: uint64 (must be 1)
        DType:   uint8 code
        SeqCnt:  uint64
        DocCnt:  uint64
        Then:    int32[SeqCnt]  sequence_lengths
                 int64[SeqCnt]  sequence_pointers (byte offsets into .bin)
                 int64[DocCnt]  document_indices
    """

    idx_path: EPath

    dtype: np.dtype
    dtype_size: int
    sequence_count: int
    document_count: int
    _length_offset: int
    _pointer_offset: int

    def __init__(self, file: BinaryIO) -> None:
        # Parse the .idx header
        header = file.read(9)
        assert header == _INDEX_HEADER, f"Bad header in {self.idx_path}"

        version = struct.unpack("<Q", file.read(8))[0]
        assert version == 1, f"Unsupported version {version} in {self.idx_path}"

        dtype_code = struct.unpack("<B", file.read(1))[0]
        self.dtype = _DTYPE_FROM_CODE[dtype_code]
        self.dtype_size = np.dtype(self.dtype).itemsize

        self.sequence_count = struct.unpack("<Q", file.read(8))[0]
        self.document_count = struct.unpack("<Q", file.read(8))[0]

        self._length_offset = file.tell()
        self._pointer_offset = self._length_offset + self.sequence_count * 4

    def __len__(self) -> int:
        return self.sequence_count

    @abstractmethod
    def length(self, idx: int) -> int: ...

    @abstractmethod
    def pointer(self, idx: int) -> int: ...

    @abstractmethod
    def close(self): ...


class IdxReader(IIdxReader):
    """
    Reader for .idx files that uses direct file access.
    """

    _idx_file: EPathReader

    def __init__(self, idx_path: EPath):
        self.idx_path = idx_path
        self._idx_file = idx_path.open_reader(read_window_size=0)
        try:
            super().__init__(BytesIO(self._idx_file.read_at(0, _INDEX_HEADER_SIZE)))
        except:
            self._idx_file.close()
            raise

    def length(self, idx: int) -> int:
        return struct.unpack("<i", self._idx_file.read_at(self._length_offset + idx * 4, 4))[0]

    def pointer(self, idx: int) -> int:
        return struct.unpack("<q", self._idx_file.read_at(self._pointer_offset + idx * 8, 8))[0]

    def close(self):
        self._idx_file.close()


class MMapIdxReader(IdxReader):
    """Map both sequence tables from the reader used to parse the header."""

    _resources: ExitStack
    _sequence_lengths: EPathMappedArray
    _sequence_pointers: EPathMappedArray

    def __init__(self, idx_path: EPath):
        super().__init__(idx_path)
        with ExitStack() as resources:
            resources.callback(self._idx_file.close)
            if self._idx_file.size < self._pointer_offset + self.sequence_count * 8:
                raise ValueError(f"Truncated sequence tables in {idx_path}")
            shape = (self.sequence_count,)
            self._sequence_lengths = resources.enter_context(
                map_epath(self._idx_file, dtype="<i4", offset=self._length_offset, shape=shape)
            )
            self._sequence_pointers = resources.enter_context(
                map_epath(self._idx_file, dtype="<i8", offset=self._pointer_offset, shape=shape)
            )
            self._resources = resources.pop_all()

    def pointer(self, idx: int) -> int:
        return int(self._sequence_pointers[idx])

    def length(self, idx: int) -> int:
        return int(self._sequence_lengths[idx])

    def close(self):
        self._resources.close()


class BinIdxReader(WorkerLocalResource, SamplePartFileReader[FilteredSample]):
    """
    Reader for Megatron-LM pre-tokenized binary dataset files (.bin + .idx).
    """

    _worker_local_fields = {"_lazy_idx_reader": lambda: None, "_bin_file": lambda: None}

    bin_path: EPath
    _bin_size: int | None
    sample_filter: Optional[Callable[[str], bool]]
    part_filter: Optional[Callable[[str], bool]]

    # Worker-local references open lazily and can be recreated after close().
    _lazy_idx_reader: IIdxReader | None = None
    _bin_file: EPathReader | None = None

    def __init__(
        self,
        bin_path: EPath,
        sample_filter: Optional[Callable[[str], bool]] = None,
        part_filter: Optional[Callable[[str], bool]] = None,
    ):
        self.bin_path = EPath(bin_path)
        self.sample_filter = sample_filter
        self.part_filter = part_filter
        self._bin_size = None

    @property
    def _idx_reader(self) -> IIdxReader:
        if self._lazy_idx_reader is None:
            idx_path = _idx_path(self.bin_path)
            if self.bin_path.is_local():
                self._lazy_idx_reader = MMapIdxReader(idx_path)
            else:
                self._lazy_idx_reader = IdxReader(idx_path)
        return self._lazy_idx_reader

    def __len__(self) -> int:
        return len(self._idx_reader)

    def __getitem__(self, idx: int | str) -> FilteredSample | tuple[bytes, SourceInfo] | None:
        full_entry_name = False
        if isinstance(idx, str):
            if idx.endswith(".tokens"):
                num_idx = idx.removesuffix(".tokens")
                full_entry_name = True
            else:
                num_idx = idx
            try:
                idx = int(num_idx)
            except ValueError:
                raise ValueError(f"Invalid bin-idx sample key: {idx}")

        if not 0 <= idx < len(self):
            raise IndexError(f"Sample index {idx} out of range [0, {len(self)}) in {self.bin_path}")

        key = str(idx)
        if self.sample_filter is not None and not self.sample_filter(key):
            return None

        source_info = SourceInfo(
            dataset_path=self.bin_path,
            index=idx,
            shard_name=self.bin_path.name,
            file_names=(f"{key}.tokens",),
        )

        if full_entry_name:
            return self._read_tokens(idx), source_info

        sample = FilteredSample(
            __key__=key,
            __shard__=self.bin_path.name,
            __restore_key__=IndexedRestoreKey(kind="Webdataset", index=idx),
            __sources__=(source_info,),
        )
        if self.part_filter is None or self.part_filter("tokens"):
            sample["tokens"] = self._read_tokens(idx)
        return sample

    def _read_tokens(self, idx: int) -> bytes:
        byte_offset = self._idx_reader.pointer(idx)
        byte_length = self._idx_reader.length(idx) * self._idx_reader.dtype_size

        if self._bin_file is None:
            self._bin_file = self.bin_path.open_reader(read_window_size=0)
            if self._bin_size is None:
                try:
                    self._bin_size = self._bin_file.size
                except BaseException:
                    self._bin_file.close()
                    self._bin_file = None
                    raise
        token_bytes = self._bin_file.read_at(byte_offset, byte_length)
        if len(token_bytes) != byte_length:
            raise ValueError(
                f"Truncated or mismatched .bin file {self.bin_path}: sample {idx} expects "
                f"{byte_length} bytes at offset {byte_offset}, got {len(token_bytes)}. "
                f"Does the .bin match its .idx?"
            )
        return token_bytes

    def list_all_samples(self) -> Generator[Tuple[str, int, int], None, None]:
        for i in range(len(self)):
            yield str(i), self._idx_reader.length(i) * self._idx_reader.dtype_size, 0

    def list_all_sample_parts(self) -> Generator[Tuple[str, int, int], None, None]:
        for i in range(len(self)):
            yield f"{i}.tokens", self._idx_reader.length(i) * self._idx_reader.dtype_size, 0

    def list_sample_parts(self, sample_key: str) -> Generator[Tuple[str, int, int], None, None]:
        try:
            idx = int(sample_key)
        except ValueError:
            raise ValueError(f"Invalid bin-idx sample key: {sample_key}")
        yield f"{sample_key}.tokens", self._idx_reader.length(idx) * self._idx_reader.dtype_size, 0

    def get_total_size(self) -> int:
        if self._bin_size is None:
            self._bin_size = self.bin_path.size()
        return self._bin_size

    def close(self):
        try:
            if self._bin_file is not None:
                self._bin_file.close()
                self._bin_file = None
        finally:
            if self._lazy_idx_reader is not None:
                self._lazy_idx_reader.close()
                self._lazy_idx_reader = None

    @staticmethod
    def count_samples(bin_path: EPath | str) -> int:
        """Read only the sequence count from the .idx header without full mmap."""
        idx_path = _idx_path(EPath(bin_path))
        with idx_path.open("rb") as f:
            header = f.read(9)
            assert header == _INDEX_HEADER, f"Bad header in {idx_path}"
            version = struct.unpack("<Q", f.read(8))[0]
            assert version == 1, f"Unsupported version {version} in {idx_path}"
            _dtype_code = f.read(1)  # skip dtype
            sequence_count = struct.unpack("<Q", f.read(8))[0]
        return sequence_count

    @staticmethod
    def read_dtype(bin_path: EPath | str) -> type:
        """Read the dtype from the .idx header."""
        idx_path = _idx_path(EPath(bin_path))
        with idx_path.open("rb") as f:
            header = f.read(9)
            assert header == _INDEX_HEADER, f"Bad header in {idx_path}"
            _version = f.read(8)  # skip version
            dtype_code = struct.unpack("<B", f.read(1))[0]
        return _DTYPE_FROM_CODE[dtype_code]
