# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import os
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Callable, Generic, Hashable, Iterator, Protocol, TypeVar

from megatron.energon.worker_local import WorkerLocalFields


class _Closable(Protocol):
    def close(self) -> None: ...


K = TypeVar("K", bound=Hashable)
R = TypeVar("R", bound=_Closable)


@dataclass
class _Entry(Generic[R]):
    reader: R
    #: One reference for the cache and one per active lease.
    references: int = 1

    def release(self) -> None:
        self.references -= 1
        if not self.references:
            self.reader.close()


@dataclass
class _CacheState(Generic[K, R]):
    entries: OrderedDict[K, _Entry[R]] = field(default_factory=OrderedDict)
    lock: Lock = field(default_factory=Lock)
    pid: int = field(default_factory=os.getpid)


class ReaderCache(WorkerLocalFields, Generic[K, R]):
    """Keep up to capacity readers open per worker, evicting the least recently used.

    Use `acquire(key)` when a reader must stay open across other lookups or close().
    Direct lookup is for callers that control when the next cache operation runs.
    """

    _capacity: int
    _opener: Callable[[K], R]
    _state: _CacheState[K, R]
    _worker_local_fields = {"_state": _CacheState}

    def __init__(self, capacity: int, opener: Callable[[K], R]):
        if capacity < 1:
            raise ValueError("Reader cache capacity must be positive")
        self._capacity = capacity
        self._opener = opener
        self._state = _CacheState()

    def __getstate__(self) -> dict:
        # Readers and locks belong to the current process.
        return {key: value for key, value in vars(self).items() if key != "_state"}

    def __setstate__(self, state: dict) -> None:
        vars(self).update(state)
        self._state = _CacheState()

    def _current_state(self) -> _CacheState[K, R]:
        state = self._state
        if state.pid != os.getpid():
            # An inherited lock may belong to a thread that no longer exists.
            state = self._state = _CacheState()
        return state

    def __len__(self) -> int:
        state = self._current_state()
        with state.lock:
            return len(state.entries)

    def __getitem__(self, key: K) -> R:
        """Return the cached reader, opening it on a miss."""
        state = self._current_state()
        with state.lock:
            return self._get_entry(state.entries, key).reader

    def _get_entry(self, entries: OrderedDict[K, _Entry[R]], key: K) -> _Entry[R]:
        if key in entries:
            entries.move_to_end(key)
        else:
            if len(entries) >= self._capacity:
                _, oldest = entries.popitem(last=False)
                oldest.release()
            entries[key] = _Entry(self._opener(key))
        return entries[key]

    @contextmanager
    def acquire(self, key: K) -> Iterator[R]:
        """Keep a reader open until the context exits."""
        state = self._current_state()
        with state.lock:
            entry = self._get_entry(state.entries, key)
            entry.references += 1
        try:
            yield entry.reader
        finally:
            if state.pid == os.getpid():
                with state.lock:
                    entry.release()

    def close(self) -> None:
        """Drop cache references. Active leases close when they exit."""
        state = self._current_state()
        with state.lock, ExitStack() as stack:
            for entry in state.entries.values():
                stack.callback(entry.release)
            state.entries.clear()
