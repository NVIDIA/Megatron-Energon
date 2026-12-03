# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import operator
import struct
from functools import lru_cache, partial
from io import DEFAULT_BUFFER_SIZE
from typing import Callable, Iterator

from megatron.energon.epathlib import EPath, EPathReader

_OFFSET = struct.Struct("Q")
_OFFSET_PAIR = struct.Struct("QQ")


class OffsetIndexReader:
    """Read consecutive uint64 offsets, optionally retaining local read-ahead windows."""

    _reader: EPathReader
    _window: Callable[[int], bytes] | None

    def __init__(self, index_path: EPath, *, read_ahead_windows: int = 0):
        if read_ahead_windows < 0:
            raise ValueError("read_ahead_windows must be non-negative")
        self._window = None
        use_read_ahead = read_ahead_windows > 0 and index_path.is_local()
        self._reader = index_path.open_reader(read_window_size=0)
        try:
            if use_read_ahead:
                # Include the next offset for pairs that cross a window boundary.
                self._window = lru_cache(maxsize=read_ahead_windows)(
                    partial(self._reader.read_at, size=DEFAULT_BUFFER_SIZE + _OFFSET.size)
                )
        except BaseException:
            self.close()
            raise

    def _read(self, index: int, size: int) -> bytes:
        if index < 0:
            raise IndexError(f"Index {index} out of range")
        offset = operator.index(index) * _OFFSET.size
        try:
            if self._window is None:
                return self._reader.read_at(offset, size)
            start, within = divmod(offset, DEFAULT_BUFFER_SIZE)
            return self._window(start * DEFAULT_BUFFER_SIZE)[within : within + size]
        except OverflowError as error:
            raise IndexError(f"Index {index} out of range") from error

    def __getitem__(self, index: int) -> int:
        raw = self._read(index, _OFFSET.size)
        if len(raw) != _OFFSET.size:
            raise IndexError(f"Index {index} out of range")
        return _OFFSET.unpack(raw)[0]

    def __iter__(self) -> Iterator[int]:
        index = 0
        while raw := self._read(index, _OFFSET.size):
            assert len(raw) == _OFFSET.size
            yield _OFFSET.unpack(raw)[0]
            index += 1

    def byte_range(self, index: int) -> tuple[int, int]:
        """Read adjacent offsets together so remote lookups use one range read."""
        raw = self._read(index, _OFFSET_PAIR.size)
        if len(raw) == _OFFSET_PAIR.size:
            start, end = _OFFSET_PAIR.unpack(raw)
            start = start if index else 0
            return start, end - start
        if len(raw) >= _OFFSET.size:
            return _OFFSET.unpack_from(raw)[0], 0
        raise IndexError(f"Index {index} out of range")

    def __len__(self) -> int:
        return self._reader.size // _OFFSET.size

    def close(self) -> None:
        try:
            self._reader.close()
        finally:
            self._window = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
