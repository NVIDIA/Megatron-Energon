# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import BinaryIO, Protocol

import numpy as np

from megatron.energon.epathlib.epath import EPath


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
    _file: BinaryIO | None

    def __init__(
        self,
        path: EPath,
        *,
        dtype,
        shape: int | tuple[int, ...] | None = None,
        offset: int = 0,
    ) -> None:
        self.path = EPath(path)
        self.dtype = np.dtype(dtype)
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
        stream, size = self.path.open_with_size()
        try:
            if self._shape is None:
                self._shape = ((size - self.offset) // self.dtype.itemsize,)
        except BaseException:
            stream.close()
            raise
        self._file = stream

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class EPathReadMappedArray(_BaseEPathMappedArray):
    """Seek/read implementation for EPath-backed array access."""

    def __getitem__(self, index: int | slice):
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
            self._file.seek(self.offset + low_index * self.dtype.itemsize)
            raw = self._file.read(span_count * self.dtype.itemsize)
            assert len(raw) == span_count * self.dtype.itemsize, (
                f"Short read from {self.path}: expected {span_count * self.dtype.itemsize} bytes, "
                f"got {len(raw)}"
            )
            result = np.frombuffer(raw, dtype=self.dtype, count=span_count)
            return result[::step]

        if index < 0:
            index += len(self)
        assert 0 <= index < len(self), f"Index {index} out of range [0, {len(self)})"
        assert self._file is not None
        self._file.seek(self.offset + index * self.dtype.itemsize)
        raw = self._file.read(self.dtype.itemsize)
        assert len(raw) == self.dtype.itemsize, (
            f"Short read from {self.path}: expected {self.dtype.itemsize} bytes, got {len(raw)}"
        )
        return np.frombuffer(raw, dtype=self.dtype, count=1)[0]


class EPathNumpyMappedArray(_BaseEPathMappedArray):
    """NumPy memmap implementation for local EPath-backed array access."""

    _memmap: np.memmap | None

    def __init__(
        self,
        path: EPath,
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
            self._memmap = np.memmap(
                self._file,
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
    path: EPath,
    *,
    dtype,
    shape: int | tuple[int, ...] | None = None,
    offset: int = 0,
    copy_to_local: bool = False,
    use_mmap: bool = True,
) -> EPathMappedArray:
    """Open an EPath-backed mapped array using mmap when possible, otherwise seek/read."""

    path = EPath(path)
    if use_mmap and (path.is_local() or copy_to_local):
        if copy_to_local and not path.is_local():
            from megatron.energon.local_copy import ensure_local_copy

            path = ensure_local_copy(path)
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
