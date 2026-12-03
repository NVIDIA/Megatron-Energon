# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Protocol

import numpy as np

from megatron.energon.epathlib.epath import EPath
from megatron.energon.epathlib.reader import EPathReader


class EPathMappedArray(Protocol):
    """Array-like context manager over an EPath-backed file."""

    def __enter__(self) -> "EPathMappedArray": ...

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int | slice): ...

    def open(self) -> None: ...

    def close(self) -> None: ...


class _BaseEPathMappedArray:
    path: EPath
    dtype: np.dtype
    _shape: tuple[int, ...] | None
    offset: int
    _file: EPathReader | None
    _borrowed_reader: EPathReader | None

    def __init__(
        self,
        path: EPath | EPathReader,
        *,
        dtype,
        shape: int | tuple[int, ...] | None = None,
        offset: int = 0,
    ) -> None:
        self._borrowed_reader = path if isinstance(path, EPathReader) else None
        self.path = EPath(path._path if isinstance(path, EPathReader) else path)
        self.dtype = np.dtype(dtype)
        if self.dtype.hasobject:
            raise TypeError("Mapped arrays cannot contain Python objects")
        self.offset = offset
        if isinstance(shape, int):
            shape = (shape,)
        assert shape is None or len(shape) == 1, (
            "EPathMappedArray currently supports 1D arrays only"
        )
        self._shape = shape
        self._file = None
        self.open()

    @property
    def shape(self) -> tuple[int, ...]:
        assert self._shape is not None
        return self._shape

    def __enter__(self) -> "EPathMappedArray":
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def __len__(self) -> int:
        return self.shape[0]

    def open(self) -> None:
        if self._file is not None:
            return
        reader = self._borrowed_reader
        if reader is None:
            reader = self.path.open_reader(read_window_size=0)
        try:
            size = reader.size
            if self._shape is None:
                self._shape = ((size - self.offset) // self.dtype.itemsize,)
        except BaseException:
            if self._borrowed_reader is None:
                reader.close()
            raise
        self._file = reader

    def close(self) -> None:
        reader, self._file = self._file, None
        if reader is not None and self._borrowed_reader is None:
            reader.close()


class EPathReadMappedArray(_BaseEPathMappedArray):
    """Positional-read implementation for EPath-backed array access."""

    def __getitem__(self, index: int | slice):
        self.open()
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            selected_indexes = range(start, stop, step)
            if len(selected_indexes) == 0:
                return np.empty((0,), dtype=self.dtype)

            first_index = selected_indexes[0]
            last_index = selected_indexes[-1]
            low_index = min(first_index, last_index)
            high_index = max(first_index, last_index)
            span_count = high_index - low_index + 1

            assert self._file is not None
            result = np.empty(span_count, dtype=self.dtype)
            size = self._file.readinto_at(
                result.view(np.uint8), self.offset + low_index * self.dtype.itemsize
            )
            assert size == result.nbytes, (
                f"Short read from {self.path}: expected {span_count * self.dtype.itemsize} bytes, "
                f"got {size}"
            )
            result.flags.writeable = False
            return result[::step]

        if index < 0:
            index += len(self)
        assert 0 <= index < len(self), f"Index {index} out of range [0, {len(self)})"
        assert self._file is not None
        result = np.empty(1, dtype=self.dtype)
        size = self._file.readinto_at(
            result.view(np.uint8), self.offset + index * self.dtype.itemsize
        )
        assert size == self.dtype.itemsize, (
            f"Short read from {self.path}: expected {self.dtype.itemsize} bytes, got {size}"
        )
        return result[0]


class EPathNumpyMappedArray(_BaseEPathMappedArray):
    """NumPy memmap implementation for local EPath-backed array access."""

    _memmap: np.memmap | None

    def __init__(
        self,
        path: EPath | EPathReader,
        *,
        dtype,
        shape: int | tuple[int, ...] | None = None,
        offset: int = 0,
    ) -> None:
        self._memmap = None
        super().__init__(path, dtype=dtype, shape=shape, offset=offset)

    def __getitem__(self, index: int | slice):
        self.open()
        assert self._memmap is not None
        return self._memmap[index]

    def open(self) -> None:
        if self._memmap is not None:
            return
        super().open()
        try:
            assert self._file is not None
            stream = self._file._ensure_open()
            # NumPy seeks on the stream during setup. Coordinate with cursor-based reads.
            with self._file._lock:
                self._memmap = np.memmap(
                    stream,
                    dtype=self.dtype,
                    mode="r",
                    offset=self.offset,
                    shape=self.shape,
                )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            if self._memmap is not None:
                memmap = self._memmap
                self._memmap = None
                mmap_obj = getattr(memmap, "_mmap", None)
                del memmap
                if mmap_obj is not None:
                    mmap_obj.close()
        finally:
            super().close()


def map_epath(
    path: EPath | EPathReader,
    *,
    dtype,
    shape: int | tuple[int, ...] | None = None,
    offset: int = 0,
    copy_to_local: bool = False,
    use_mmap: bool = True,
) -> EPathMappedArray:
    """Map a path or borrow an existing reader, using mmap for local files when requested.

    The caller owns a supplied reader and must keep it open while using the array.
    Use a path as the source when requesting a local copy.
    """

    if isinstance(path, EPathReader):
        if copy_to_local:
            raise ValueError("copy_to_local requires an EPath source")
        source_path = path._path
    else:
        source_path = path = EPath(path)

    if use_mmap and (source_path.is_local() or copy_to_local):
        if copy_to_local and not source_path.is_local():
            from megatron.energon.local_copy import ensure_local_copy

            path = ensure_local_copy(source_path)
        return EPathNumpyMappedArray(
            path,
            dtype=dtype,
            shape=shape,
            offset=offset,
        )
    return EPathReadMappedArray(
        path,
        dtype=dtype,
        shape=shape,
        offset=offset,
    )
