# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""Positional reads over an owned file handle."""

import os
from collections import OrderedDict
from threading import Lock
from typing import TYPE_CHECKING, BinaryIO

import multistorageclient as msc
from multistorageclient.file import ObjectFile, PosixFile

if TYPE_CHECKING:
    from megatron.energon.epathlib.epath import EPath


DEFAULT_READ_WINDOW_SIZE = 128 * 1024


# Protect only the installation of child locks. Stream operations use the reader lock.
_fork_lock = Lock()


def _reset_fork_lock() -> None:
    global _fork_lock
    _fork_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_fork_lock)


class EPathReader:
    """An owned file reader with explicit byte offsets and no mutable position.

    Reads fill the requested range or stop at EOF. Callers can reuse the reader
    across requests. Eligible local files open during construction so forked workers
    can inherit their handles. Other streams open on demand. MSC seek/read uses a handle lock.
    """

    _path: "EPath"
    _internal_path: str
    _prefetch_file: bool | None
    _stream: BinaryIO | None
    _lock: Lock
    _lock_pid: int
    _pid: int
    _closed: bool
    _size: int | None
    _read_window_size: int
    _read_window_count: int
    _read_windows: OrderedDict[int, bytes] | None

    def __init__(
        self,
        path: "EPath",
        *,
        prefetch_file: bool | None = None,
        read_window_size: int = DEFAULT_READ_WINDOW_SIZE,
        read_window_count: int = 1,
    ):
        from megatron.energon.epathlib.epath import EPath

        if read_window_size < 0:
            raise ValueError("read_window_size must be non-negative")
        if read_window_count < 1:
            raise ValueError("read_window_count must be positive")

        self._path = EPath(path)
        self._read_window_size = (
            read_window_size if read_window_size and self._path.is_local() else 0
        )
        self._read_window_count = read_window_count
        self._read_windows = OrderedDict() if self._read_window_size else None
        self._internal_path = self._path._internal_str_path
        self._prefetch_file = prefetch_file
        self._pid = os.getpid()
        self._closed = True
        self._size = None
        self._lock = Lock()
        self._lock_pid = self._pid
        self._stream = self._preopen_local()
        self._closed = False

    def _preopen_local(self) -> BinaryIO | None:
        if (
            not (hasattr(os, "pread") or hasattr(os, "preadv"))
            or getattr(self._path.fs, "_metadata_provider", True) is not None
            or not self._path.is_local()
        ):
            return None
        # Reserve room for worker pipes and on-demand files, including large blends.
        try:
            limit = os.sysconf("SC_OPEN_MAX")
            fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
            if len(os.listdir(fd_dir)) >= min(2048, limit // 2):
                return None
        except (OSError, ValueError):
            return None

        try:
            return self._open_stream()
        except OSError:
            # Leave opening to the caller's normal first-access path.
            return None

    def _open_stream(self) -> BinaryIO:
        stream = self._path.fs.open(
            self._internal_path, "rb", buffering=0, prefetch_file=self._prefetch_file
        )
        if type(stream) is ObjectFile:
            # Complete MSC setup before a fork can leave the child with no download thread.
            try:
                stream.read(0)
            except BaseException:
                stream.close()
                raise
        return stream

    def ensure_open(self) -> None:
        """Acquire the stream now without reading a byte range."""
        self._ensure_open()

    def _reset_after_fork(self, pid: int) -> None:
        with _fork_lock:
            if self._lock_pid != pid:
                # The inherited reader lock may belong to a thread that no longer exists.
                self._lock = Lock()
                self._lock_pid = pid

        with self._lock:
            if self._pid == pid:
                return

            stream = self._stream
            # Plain POSIX handles can be reused with positional reads and fstat.
            if not (
                type(stream) is PosixFile
                and (hasattr(os, "pread") or hasattr(os, "preadv"))
                and getattr(stream._storage_client, "_metadata_provider", True) is None
                and getattr(self._path.fs, "_metadata_provider", True) is None
            ):
                if stream is not None:
                    stream.close()
                    self._stream = None
                # MSC clears its client cache on fork. Resolve the profile again for fresh locks.
                profile = getattr(self._path.fs, "profile", self._path.profile)
                self._path.fs, _ = msc.resolve_storage_client(f"msc://{profile}")
                self._size = None
                if self._read_windows is not None:
                    self._read_windows.clear()
            self._pid = pid

    def _ensure_open(self) -> BinaryIO:
        if self._closed:
            raise ValueError("I/O operation on closed reader")
        pid = os.getpid()
        if self._pid != pid:
            self._reset_after_fork(pid)

        stream = self._stream
        if stream is None:
            with self._lock:
                stream = self._stream
                if stream is None:
                    self._stream = stream = self._open_stream()
        return stream

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def read_window_size(self) -> int:
        """The active local read window size in bytes, or zero when disabled."""
        return self._read_window_size

    @property
    def size(self) -> int:
        """File size in bytes, determined once using the owning EPath's semantics."""
        stream = self._ensure_open()
        if self._size is None:
            with self._lock:
                if self._size is None:
                    stream_type = type(stream)
                    if (
                        stream_type in (PosixFile, ObjectFile)
                        and getattr(stream._storage_client, "_metadata_provider", True) is None
                        and getattr(self._path.fs, "_metadata_provider", True) is None
                    ):
                        if stream_type is PosixFile:
                            self._size = os.fstat(stream.fileno()).st_size
                        else:
                            # ObjectFile can expose a dummy descriptor.
                            position = stream.tell()
                            try:
                                stream.seek(0, os.SEEK_END)
                                size = stream.tell()
                            finally:
                                stream.seek(position)
                            self._size = size
                    else:
                        self._size = self._path.size()
        return self._size

    def _read_once(self, stream: BinaryIO, offset: int, size: int) -> bytes:
        if type(stream) is PosixFile:
            if hasattr(os, "pread"):
                return os.pread(stream.fileno(), size, offset)
            if hasattr(os, "preadv"):
                data = bytearray(size)
                count = os.preadv(stream.fileno(), [data], offset)
                return bytes(memoryview(data)[:count])
        with self._lock:
            stream.seek(offset)
            return stream.read(size)

    def _readinto_once(self, stream: BinaryIO, buffer, offset: int) -> int:
        # ObjectFile.fileno() may expose a dummy descriptor. Only the known
        # POSIX implementation supports bypassing MSC for positional reads.
        if type(stream) is PosixFile:
            if hasattr(os, "preadv"):
                return os.preadv(stream.fileno(), [buffer], offset)
            if hasattr(os, "pread"):
                view = memoryview(buffer).cast("B")
                data = os.pread(stream.fileno(), len(view), offset)
                view[: len(data)] = data
                return len(data)
        with self._lock:
            stream.seek(offset)
            return stream.readinto(buffer)

    def _read_range(self, stream: BinaryIO, offset: int, size: int) -> bytes:
        data = self._read_once(stream, offset, size)
        if len(data) == size or not data:
            return data
        chunks = [data]
        total = len(data)
        while total < size:
            data = self._read_once(stream, offset + total, size - total)
            if not data:
                break
            chunks.append(data)
            total += len(data)
        return b"".join(chunks)

    def _get_read_window(
        self, stream: BinaryIO, offset: int, size: int
    ) -> tuple[int, bytes] | None:
        windows = self._read_windows
        if windows is None:
            return None

        window_size = self._read_window_size
        start = offset - offset % window_size
        if offset - start + size > window_size:
            return None

        with self._lock:
            data = windows.get(start)
            if data is not None:
                windows.move_to_end(start)
                return start, data

        # Leave I/O outside the cache lock so parallel reads can proceed.
        data = self._read_range(stream, start, window_size)
        with self._lock:
            windows[start] = data
            windows.move_to_end(start)
            if len(windows) > self._read_window_count:
                windows.popitem(last=False)
        return start, data

    def read_at(self, offset: int, size: int) -> bytes:
        """Return up to size bytes from offset, without changing a file position."""
        stream = self._ensure_open()
        if offset < 0 or size < 0:
            raise ValueError("offset and size must be non-negative")
        if size == 0:
            return b""
        if self._read_window_size:
            window = self._get_read_window(stream, offset, size)
            if window is not None:
                start, data = window
                relative_offset = offset - start
                return data[relative_offset : relative_offset + size]
        return self._read_range(stream, offset, size)

    def readinto_at(self, buffer, offset: int) -> int:
        """Fill a writable contiguous buffer from offset, stopping at EOF."""
        stream = self._ensure_open()
        if offset < 0:
            raise ValueError("offset must be non-negative")
        view = memoryview(buffer).cast("B")
        if view.readonly:
            raise TypeError("buffer must be writable")
        if self._read_window_size and view:
            window = self._get_read_window(stream, offset, len(view))
            if window is not None:
                start, data = window
                relative_offset = offset - start
                source = memoryview(data)[relative_offset : relative_offset + len(view)]
                view[: len(source)] = source
                return len(source)
        total = 0
        while total < len(view):
            size = self._readinto_once(stream, view[total:], offset + total)
            if not size:
                break
            total += size
        return total

    def release_handle(self) -> None:
        """Release resources after readers finish. The next access reopens the stream."""
        stream, self._stream = self._stream, None
        self._size = None
        if self._read_windows is not None:
            self._read_windows.clear()
        if stream is not None:
            stream.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.release_handle()

    def __enter__(self) -> "EPathReader":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()
