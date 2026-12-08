# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import os
from collections import OrderedDict
from concurrent.futures import Future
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

    def release(self) -> R | None:
        self.references -= 1
        return self.reader if not self.references else None


@dataclass
class _CacheState(Generic[K, R]):
    entries: OrderedDict[K, _Entry[R]] = field(default_factory=OrderedDict)
    opening: dict[K, Future[None]] = field(default_factory=dict)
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
        return self._get_entry(self._current_state(), key, lease=False).reader

    def _get_entry(self, state: _CacheState[K, R], key: K, *, lease: bool) -> _Entry[R]:
        while True:
            with state.lock:
                entry = state.entries.get(key)
                if entry is not None:
                    state.entries.move_to_end(key)
                    entry.references += lease
                    return entry
                pending = state.opening.get(key)
                if pending is None:
                    pending = state.opening[key] = Future()
                    open_here = True
                else:
                    open_here = False
            if open_here:
                entry = self._open_entry(state, key, pending, lease=lease)
                if entry is not None:
                    return entry
            else:
                pending.result()

    def _open_entry(
        self, state: _CacheState[K, R], key: K, pending: Future[None], *, lease: bool
    ) -> _Entry[R] | None:
        try:
            reader = self._opener(key)
        except BaseException as exc:
            with state.lock:
                if state.opening.get(key) is pending:
                    del state.opening[key]
            pending.set_exception(exc)
            raise

        retire = None
        with state.lock:
            if state.opening.get(key) is pending:
                del state.opening[key]
                if len(state.entries) >= self._capacity:
                    _, oldest = state.entries.popitem(last=False)
                    retire = oldest.release()
                entry = state.entries[key] = _Entry(reader, references=1 + lease)
            elif lease:
                # The cache was closed while this read acquired its handle.
                entry = _Entry(reader)
            else:
                entry = None
                retire = reader
        pending.set_result(None)
        if retire is not None:
            try:
                retire.close()
            except BaseException:
                if lease and entry is not None:
                    self._release_entry(state, entry)
                raise
        return entry

    @staticmethod
    def _release_entry(state: _CacheState[K, R], entry: _Entry[R]) -> None:
        with state.lock:
            reader = entry.release()
        if reader is not None:
            reader.close()

    def resize(self, capacity: int) -> None:
        """Change the capacity, closing the active worker's least recently used readers above it.

        Active leases close when they exit.
        """
        if capacity < 1:
            raise ValueError("Reader cache capacity must be positive")
        state = self._current_state()
        with ExitStack() as stack:
            with state.lock:
                self._capacity = capacity
                while len(state.entries) > capacity:
                    _, oldest = state.entries.popitem(last=False)
                    reader = oldest.release()
                    if reader is not None:
                        stack.callback(reader.close)

    @contextmanager
    def acquire(self, key: K) -> Iterator[R]:
        """Keep a reader open until the context exits."""
        state = self._current_state()
        entry = self._get_entry(state, key, lease=True)
        try:
            yield entry.reader
        finally:
            if state.pid == os.getpid():
                self._release_entry(state, entry)

    def close(self) -> None:
        """Drop cache references. Active leases close when they exit."""
        state = self._current_state()
        with ExitStack() as stack:
            with state.lock:
                for entry in state.entries.values():
                    reader = entry.release()
                    if reader is not None:
                        stack.callback(reader.close)
                state.entries.clear()
                state.opening.clear()
