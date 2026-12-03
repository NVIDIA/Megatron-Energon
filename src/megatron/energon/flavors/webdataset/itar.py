# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import struct
import tarfile
from functools import partial
from io import DEFAULT_BUFFER_SIZE, BytesIO
from types import SimpleNamespace
from typing import BinaryIO, Generator, Tuple, Union

from megatron.energon.edataclass import edataclass
from megatron.energon.epathlib import EPath, EPathReader
from megatron.energon.flavors.common.offset_index import OffsetIndexReader
from megatron.energon.reader_cache import ReaderCache

IDX_SUFFIX = ".idx"
_EXTENDED_TAR_TYPES = (
    tarfile.GNUTYPE_LONGNAME,
    tarfile.GNUTYPE_LONGLINK,
    tarfile.XHDTYPE,
    tarfile.XGLTYPE,
    tarfile.SOLARIS_XHDTYPE,
)


@edataclass
class ITarSamplePointer:
    """
    Points to a sample inside some tar file on disk.
    The tar_file_id refers to the tar_filenames in the reader.
    """

    # The index of the tar file, to be matched with the tar_filenames in the reader.
    tar_file_id: int
    # The byte offset of the sample in the tar file.
    byte_offset: int
    # The size of the sample in the tar file.
    byte_size: int


@edataclass
class ITarRawSamplePartPointer:
    """
    Points to a part of a sample inside some tar file on disk.
    The tar_file_id refers to the tar_filenames in the reader.
    The raw_byte_offset and raw_byte_size refer to the sample's part's raw data in the tar file.
    """

    # The index of the tar file, to be matched with the tar_filenames in the reader.
    tar_file_id: int
    # The byte offset of the file's data in the tar file.
    raw_byte_offset: int
    # The size of the file's data in the tar file.
    raw_byte_size: int


class TarIndexReader(OffsetIndexReader):
    def __init__(self, tar_path: Union[EPath, str], *, read_ahead_windows: int = 0):
        index_path = EPath(tar_path).with_suffix(IDX_SUFFIX, replace=False)
        super().__init__(index_path, read_ahead_windows=read_ahead_windows)


class TarIndexWriter:
    final_name: EPath
    itar: BinaryIO
    tar_path: EPath
    tmp_name: EPath

    def __init__(self, tar_path: EPath):
        self.tar_path = tar_path
        self.final_name = tar_path.with_suffix(IDX_SUFFIX, replace=False)
        self.tmp_name = tar_path.with_suffix(IDX_SUFFIX + ".tmp", replace=False)
        self.itar = self.tmp_name.open("wb")

    def append(self, offset: int):
        self.itar.write(struct.pack("Q", offset))

    def close(self, finalize: bool = True):
        self.itar.close()
        if finalize:
            self.tmp_name.move(self.final_name)
            if self.tar_path.is_local():
                # To ensure the final file permissions match the tar path in the local setting.
                # Copy permissions from tar_path to final_name, making sure the owner can read and write.
                try:
                    self.final_name.local_path().chmod(
                        self.tar_path.local_path().stat().st_mode | 0o600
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


def get_itar_byte_offset(
    path: Union[str, EPath],
    sample_offset: int = 0,
) -> int:
    """Gets the byte offset from sample offsets."""
    if sample_offset == 0:
        return 0
    with TarIndexReader(path) as itar:
        return itar[sample_offset]


class CachedItarOffsetReader:
    """Keep one worker-local index reader per tar file, up to cache_size files."""

    tar_index_reader_cache: ReaderCache[EPath, TarIndexReader]

    def __init__(self, cache_size: int = 32, *, read_ahead_windows: int = 0):
        self.tar_index_reader_cache = ReaderCache(
            cache_size, partial(TarIndexReader, read_ahead_windows=read_ahead_windows)
        )

    def get_itar_byte_offset(
        self, tar_file: Union[str, EPath], sample_offset: int = 0
    ) -> Tuple[int, int]:
        reader = self.tar_index_reader_cache[EPath(tar_file)]
        return reader.byte_range(sample_offset)

    def close(self) -> None:
        self.tar_index_reader_cache.close()


class _MissingTarMetadata(Exception):
    end: int

    def __init__(self, end: int):
        self.end = end


class _TarMetadata(BytesIO):
    """Decode metadata in memory without giving tarfile access to the source."""

    def read(self, size=-1):
        if size >= 0 and self.tell() + size > len(self.getbuffer()):
            raise _MissingTarMetadata(self.tell() + size)
        return super().read(size)


class ITarFile:
    """Indexed, uncompressed tar reader with positional source I/O.

    Only member iteration, offset jumps, and whole regular-member reads are
    supported. Ordinary headers use TarInfo.frombuf; extended metadata is decoded
    by the stdlib from an in-memory prefix, never from a source-file cursor.
    The supplied reader is owned and closed with this object.
    """

    reader: EPathReader
    offset: int
    closed: bool
    pax_headers: dict[str, str]
    #: Fallback header read-ahead when the positional reader has no read windows.
    _buffer: tuple[int, bytes] | None

    def __init__(self, *, reader: EPathReader):
        self.reader = reader
        self.offset = 0
        self.closed = False
        self.pax_headers = {}
        self._buffer = None if reader.read_window_size else (0, b"")

    def _read(self, offset: int, size: int, *, metadata: bool = False) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed tar reader")
        if offset < 0 or size < 0:
            raise ValueError("offset and size must be non-negative")
        if self._buffer is None:
            return self.reader.read_at(offset, size)

        start, data = self._buffer
        if start <= offset and offset + size <= start + len(data):
            return data[offset - start : offset - start + size]
        if metadata and size <= DEFAULT_BUFFER_SIZE:
            data = self.reader.read_at(offset, DEFAULT_BUFFER_SIZE)
            self._buffer = (offset, data)
            return data[:size]
        return self.reader.read_at(offset, size)

    def read_at(self, offset: int, size: int) -> bytes:
        """Read payload bytes without changing the next-header offset."""
        return self._read(offset, size)

    def _extended_header(
        self, start: int, block: bytes, header: tarfile.TarInfo
    ) -> tarfile.TarInfo:
        first = header
        metadata = bytearray()
        while header.type in _EXTENDED_TAR_TYPES:
            size = tarfile.BLOCKSIZE * (
                1 + (header.size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE
            )
            data = self._read(start + len(metadata), size, metadata=True)
            if len(data) != size:
                raise tarfile.ReadError("unexpected end of metadata")
            metadata.extend(data)
            block = self._read(start + len(metadata), tarfile.BLOCKSIZE, metadata=True)
            if len(block) == tarfile.BLOCKSIZE and block[156:157] not in _EXTENDED_TAR_TYPES:
                break
            try:
                header = tarfile.TarInfo.frombuf(block, tarfile.ENCODING, "surrogateescape")
            except tarfile.HeaderError as exc:
                raise tarfile.ReadError(str(exc)) from exc
        metadata.extend(block)
        while True:
            try:
                with _TarMetadata(metadata) as stream:
                    stream.seek(tarfile.BLOCKSIZE)
                    context = SimpleNamespace(
                        fileobj=stream,
                        encoding=tarfile.ENCODING,
                        errors="surrogateescape",
                        tarinfo=tarfile.TarInfo,
                        offset=0,
                        pax_headers=self.pax_headers,
                    )
                    # Reuse stdlib extension decoding on the header already parsed
                    # by next(), without constructing a TarFile or parsing it again.
                    member = first._proc_member(context)
                    self.offset = start + context.offset
                    self.pax_headers = context.pax_headers
                member.offset += start
                member.offset_data += start
                return member
            except _MissingTarMetadata as missing:
                size = missing.end - len(metadata)
                data = self._read(start + len(metadata), size, metadata=True)
                if len(data) != size:
                    raise tarfile.ReadError("unexpected end of metadata") from None
                metadata.extend(data)
                first = tarfile.TarInfo.frombuf(
                    metadata[: tarfile.BLOCKSIZE], tarfile.ENCODING, "surrogateescape"
                )
            except tarfile.HeaderError as exc:
                raise tarfile.ReadError(str(exc)) from exc

    def next(self) -> tarfile.TarInfo | None:
        block = self._read(self.offset, tarfile.BLOCKSIZE, metadata=True)
        if not block and self.offset:
            return None
        if block == tarfile.NUL * tarfile.BLOCKSIZE:
            return None
        try:
            member = tarfile.TarInfo.frombuf(block, tarfile.ENCODING, "surrogateescape")
        except tarfile.HeaderError as exc:
            raise tarfile.ReadError(str(exc)) from exc
        if (
            self.pax_headers
            or member.type == tarfile.GNUTYPE_SPARSE
            or member.type in _EXTENDED_TAR_TYPES
        ):
            return self._extended_header(self.offset, block, member)
        member.offset = self.offset
        member.offset_data = self.offset + tarfile.BLOCKSIZE
        data_size = member.size
        if member.isdir() or member.issym() or member.islnk() or member.isdev():
            data_size = 0
        self.offset = member.offset_data + (
            (data_size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE * tarfile.BLOCKSIZE
        )
        return member

    def read_member(self, member: tarfile.TarInfo) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed tar reader")
        if not member.isfile():
            raise ValueError("Only regular tar members contain sample payloads")
        if member.sparse is None:
            data = self.read_at(member.offset_data, member.size)
            if len(data) != member.size:
                raise tarfile.ReadError("unexpected end of data")
            return data
        result = bytearray(member.size)
        source = member.offset_data
        for offset, size in member.sparse:
            if not 0 <= offset <= offset + size <= member.size:
                raise tarfile.ReadError("invalid sparse extent")
            data = self.read_at(source, size)
            if len(data) != size:
                raise tarfile.ReadError("unexpected end of sparse data")
            result[offset : offset + size] = data
            source += size
        return bytes(result)

    def __iter__(self) -> Generator[tarfile.TarInfo, None, None]:
        while (member := self.next()) is not None:
            yield member

    def close(self):
        if not self.closed:
            self.closed = True
            self._buffer = None
            self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
