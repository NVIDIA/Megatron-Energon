# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""Create or read metadata snapshots around construction of a frozen dataset.

The context must end before starting workers; sample/media I/O is unaffected.
Recreate the snapshot whenever the recipe or dataset metadata changes.
"""

import contextlib
import contextvars
import errno
import io
import json
import logging
import struct
from _thread import LockType
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Iterator

logger = logging.getLogger(__name__)

_MAX_CONTENT_BYTES = 64 * 1024 * 1024
_COPY_CHUNK_BYTES = 64 * 1024
_MAGIC = b"ENRGMS02"
_FOOTER = struct.Struct("<8sQ")


class _SnapshotRange(io.RawIOBase):
    """Expose one file's byte range with a cursor independent of other readers."""

    def __init__(self, stream: BinaryIO, lock: LockType, offset: int, length: int) -> None:
        super().__init__()
        self._stream = stream
        self._lock = lock
        self._offset = offset
        self._length = length
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self._position
        elif whence == io.SEEK_END:
            offset += self._length
        elif whence != io.SEEK_SET:
            raise ValueError(f"Invalid whence: {whence}")
        if offset < 0:
            raise ValueError("Negative seek position")
        self._position = offset
        return offset

    def readinto(self, buffer: bytearray | memoryview) -> int:
        remaining = self._length - self._position
        if remaining <= 0 or not buffer:
            return 0
        with self._lock:
            self._stream.seek(self._offset + self._position)
            count = self._stream.readinto(memoryview(buffer)[:remaining])
        if not count:
            raise EOFError("Metadata snapshot was truncated")
        self._position += count
        return count


@dataclass(frozen=True)
class MetadataSnapshot:
    contents: dict[str, tuple[int, int] | None] = field(default_factory=dict)
    file_checks: dict[str, bool] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)
    jsonl_index_current: dict[str, bool] = field(default_factory=dict)
    _stream: BinaryIO | None = field(default=None, repr=False, compare=False)
    _lock: LockType = field(default_factory=Lock, repr=False, compare=False)

    @classmethod
    def load(cls, stream: BinaryIO) -> "MetadataSnapshot":
        """Load the end-of-file header and index. The caller owns the stream."""
        footer_offset = stream.seek(0, io.SEEK_END) - _FOOTER.size
        if footer_offset <= 0:
            raise ValueError("Invalid metadata snapshot footer")
        stream.seek(footer_offset)
        footer = stream.read(_FOOTER.size)
        if len(footer) != _FOOTER.size:
            raise ValueError("Invalid metadata snapshot footer")
        magic, index_offset = _FOOTER.unpack(footer)
        if magic != _MAGIC or not 0 <= index_offset < footer_offset:
            raise ValueError("Invalid metadata snapshot footer")
        stream.seek(index_offset)
        document = json.loads(stream.read(footer_offset - index_offset))
        contents = {}
        for path, entry in document["contents"].items():
            if entry is None:
                contents[path] = None
                continue
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError(f"Invalid metadata snapshot range for {path}")
            offset, length = entry
            if (
                type(offset) is not int
                or type(length) is not int
                or offset < 0
                or length < 0
                or offset + length > index_offset
            ):
                raise ValueError(f"Invalid metadata snapshot range for {path}")
            contents[path] = (offset, length)
        return cls(
            contents=contents,
            file_checks=document["file_checks"],
            sizes=document["sizes"],
            jsonl_index_current=document["jsonl_index_current"],
            _stream=stream,
        )

    def open(self, path: str) -> BinaryIO | None:
        """Open a bounded stream, or return None for an unrecorded path."""
        if path not in self.contents:
            return None
        entry = self.contents[path]
        if entry is None:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        if self._stream is None:
            raise RuntimeError("An open snapshot stream is required for replay")
        return io.BufferedReader(_SnapshotRange(self._stream, self._lock, *entry))


class _MetadataCapture:
    """Append bounded chunks of construction metadata to the snapshot file."""

    def __init__(self, stream: BinaryIO, max_file_bytes: int) -> None:
        self.max_file_bytes = max_file_bytes
        self.stream = stream
        self.snapshot = MetadataSnapshot()
        self.captured_bytes = 0

    def record_contents(self, path: str, stream: BinaryIO) -> None:
        """Copy the first successful observation of each immutable metadata file."""
        if self.snapshot.contents.get(path) is not None:
            return
        offset = self.stream.tell()
        size = 0
        remaining = _MAX_CONTENT_BYTES - self.captured_bytes
        limit = min(remaining, self.max_file_bytes)
        try:
            stream.seek(0)
            while chunk := stream.read(min(_COPY_CHUNK_BYTES, limit - size + 1)):
                size += len(chunk)
                if size > self.max_file_bytes:
                    raise ValueError(
                        f"Metadata file {path} exceeded max_file_bytes={self.max_file_bytes}"
                    )
                if size > remaining:
                    raise ValueError(
                        "Metadata capture exceeded 64 MiB; narrow the construction scope"
                    )
                self.stream.write(chunk)
        except BaseException:
            self.stream.seek(offset)
            self.stream.truncate()
            raise
        self.snapshot.contents[path] = (offset, size)
        self.captured_bytes += size

    def record_missing(self, path: str) -> None:
        """Record a metadata open that failed because the file was missing."""
        self.snapshot.contents.setdefault(path, None)

    def finish(self) -> None:
        """Append the index and its footer without revisiting the payload."""
        index_offset = self.stream.tell()
        document = {
            "contents": self.snapshot.contents,
            "file_checks": self.snapshot.file_checks,
            "sizes": self.snapshot.sizes,
            "jsonl_index_current": self.snapshot.jsonl_index_current,
        }
        self.stream.write(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        self.stream.write(_FOOTER.pack(_MAGIC, index_offset))


_ACTIVE_SNAPSHOT: contextvars.ContextVar[MetadataSnapshot | _MetadataCapture | None] = (
    contextvars.ContextVar("energon_metadata_snapshot", default=None)
)


def active_snapshot() -> MetadataSnapshot | None:
    """Return the snapshot only when reading mode is active."""
    active = _ACTIVE_SNAPSHOT.get()
    return active if isinstance(active, MetadataSnapshot) else None


def active_capture() -> _MetadataCapture | None:
    """Return the recorder only when creation mode is active."""
    active = _ACTIVE_SNAPSHOT.get()
    return active if isinstance(active, _MetadataCapture) else None


@contextlib.contextmanager
def use_metadata_snapshot(
    path: str | Path,
    *,
    create: bool = False,
    max_file_bytes: int = _MAX_CONTENT_BYTES,
) -> Iterator[MetadataSnapshot]:
    """Create or read a metadata package at a filesystem path during construction.

    With ``create=True``, perform ordinary storage reads and record their results,
    including repeated queries. Write ``path`` only after successful construction,
    then log its path at INFO level. The max_file_bytes argument
    limits each captured file during creation; the combined contents are capped at 64 MiB.
    Otherwise, read the existing package at ``path``; a missing file is an error.
    Recreate the package when the source metadata changes.
    Only one process may create a given snapshot at a time; the caller must
    coordinate writers and wait for publication before starting readers.
    Exit before starting workers.
    """
    path = Path(path)
    if create:
        if max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive")
        temporary = path.with_name(path.name + ".tmp")
        try:
            with temporary.open("wb") as stream:
                capture = _MetadataCapture(stream, max_file_bytes)
                token = _ACTIVE_SNAPSHOT.set(capture)
                try:
                    yield capture.snapshot
                    capture.finish()
                finally:
                    _ACTIVE_SNAPSHOT.reset(token)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        logger.info("Created metadata snapshot %s", path)
    else:
        with path.open("rb", buffering=0) as stream:
            snapshot = MetadataSnapshot.load(stream)
            token = _ACTIVE_SNAPSHOT.set(snapshot)
            try:
                yield snapshot
            finally:
                _ACTIVE_SNAPSHOT.reset(token)
