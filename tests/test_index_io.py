# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""Check index contents and the I/O needed for interleaved lookups."""

import io
import os
import shutil
import struct
import subprocess
import tarfile
import tempfile
import unittest
from io import DEFAULT_BUFFER_SIZE
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from megatron.energon.epathlib import EPath, EPathReader
from megatron.energon.flavors.jsonl.ijsonl import CachedIJsonlOffsetReader, IJsonlIndexReader
from megatron.energon.flavors.webdataset.itar import (
    CachedItarOffsetReader,
    ITarFile,
    ITarRawSamplePartPointer,
    ITarSamplePointer,
    TarIndexReader,
)
from megatron.energon.flavors.webdataset.itar_reader import ITarReader


class TestIndexIO(unittest.TestCase):
    root: Path
    offsets: list[int]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.offsets = [i * (i + 1) for i in range(65)]

    def write_index(self, name):
        path = self.root / name
        path.with_suffix(path.suffix + ".idx").write_bytes(
            struct.pack(f"{len(self.offsets)}Q", *self.offsets)
        )
        return EPath(path)

    def expected(self, index):
        end = self.offsets[index + 1] if index + 1 < len(self.offsets) else self.offsets[index]
        return self.offsets[index], end - self.offsets[index]

    def test_interleaved_offsets_use_cached_positional_reads(self):
        for flavor in ("jsonl", "tar"):
            with self.subTest(flavor=flavor):
                path = self.write_index(f"data.{flavor}")
                with (
                    patch.object(EPath, "open", side_effect=AssertionError("Cursor opened")),
                    patch.object(
                        EPathReader,
                        "size",
                        new_callable=PropertyMock,
                        side_effect=AssertionError("Index size queried"),
                    ),
                    patch.object(path.fs, "open", wraps=path.fs.open) as opened,
                ):
                    reader = (
                        CachedIJsonlOffsetReader(path)
                        if flavor == "jsonl"
                        else CachedItarOffsetReader(cache_size=2)
                    )
                    self.addCleanup(reader.close)
                    if flavor == "jsonl" and (hasattr(os, "pread") or hasattr(os, "preadv")):
                        opened.assert_called_once()
                    for index in (0, 32, 1, 33, 2, 34, 3, 35) * 4 + (64,):
                        result = (
                            reader.get_ijsonl_byte_offset(index)
                            if flavor == "jsonl"
                            else reader.get_itar_byte_offset(path, index)
                        )
                        self.assertEqual(result, self.expected(index))
                    self.assertEqual(opened.call_count, 1)
                    if flavor == "jsonl":
                        self.assertIsNotNone(reader.ijsonl_index_reader)
                    else:
                        self.assertEqual(len(reader.tar_index_reader_cache), 1)
                reader.close()

    def test_local_index_read_ahead_reuses_sixteen_alternating_regions(self):
        regions = 16
        entries_per_window = DEFAULT_BUFFER_SIZE // 8
        self.offsets = [i * (i + 1) for i in range(regions * entries_per_window + 1)]
        offsets = [
            region * entries_per_window + step for step in range(3) for region in range(regions)
        ]
        read_at = EPathReader.read_at
        for reader_type, suffix in ((IJsonlIndexReader, "jsonl"), (TarIndexReader, "tar")):
            path = self.write_index(f"interleaved.{suffix}")
            for capacity, expected_reads in (
                (0, len(offsets)),
                (1, len(offsets)),
                (regions, regions),
            ):
                with (
                    self.subTest(suffix=suffix, capacity=capacity),
                    patch.object(
                        EPathReader, "read_at", autospec=True, side_effect=read_at
                    ) as read,
                    reader_type(path, read_ahead_windows=capacity) as reader,
                ):
                    for index in offsets:
                        self.assertEqual(reader.byte_range(index), self.expected(index))
                    self.assertEqual(read.call_count, expected_reads)
                    # The final lookup in a window still needs both offsets.
                    index = regions * entries_per_window - 1
                    self.assertEqual(reader.byte_range(index), self.expected(index))
                    if capacity == regions:
                        self.assertEqual(read.call_count, expected_reads)

    def test_nonlocal_index_ranges_need_one_read_per_lookup(self):
        class IndexStream(io.BytesIO):
            reads: int = 0

            def read(self, size=-1):
                self.reads += 1
                return super().read(size)

        for flavor in ("jsonl", "tar"):
            with self.subTest(flavor=flavor):
                path = EPath(self.root / f"remote.{flavor}")
                stream = IndexStream(struct.pack(f"{len(self.offsets)}Q", *self.offsets))
                with (
                    patch.object(path.fs, "get_posix_path", return_value=None),
                    patch.object(path.fs, "open", return_value=stream) as opened,
                    patch.object(
                        EPathReader,
                        "size",
                        new_callable=PropertyMock,
                        side_effect=AssertionError("Index size queried"),
                    ),
                ):
                    reader = (
                        CachedIJsonlOffsetReader(path, read_ahead_windows=16)
                        if flavor == "jsonl"
                        else CachedItarOffsetReader(cache_size=2, read_ahead_windows=16)
                    )
                    try:
                        opened.assert_not_called()
                        for index in (0, 32, 1, 33, 2, 34, 3, 35):
                            before = stream.reads
                            actual = (
                                reader.get_ijsonl_byte_offset(index)
                                if flavor == "jsonl"
                                else reader.get_itar_byte_offset(path, index)
                            )
                            self.assertEqual(actual, self.expected(index))
                            self.assertEqual(stream.reads - before, 1)
                        opened.assert_called_once()
                    finally:
                        reader.close()
                self.assertTrue(stream.closed)

    def test_tar_cache_closes_owned_references(self):
        paths = [self.write_index(f"part-{i}.tar") for i in range(3)]
        reader = CachedItarOffsetReader(cache_size=2)
        self.addCleanup(reader.close)
        streams = []
        original_open = paths[0].fs.open

        def tracked_open(*args, **kwargs):
            stream = original_open(*args, **kwargs)
            streams.append(stream)
            return stream

        with patch.object(paths[0].fs, "open", tracked_open):
            for path, index in ((paths[0], 0), (paths[1], 0), (paths[0], 32), (paths[2], 1)):
                self.assertEqual(reader.get_itar_byte_offset(path, index), self.expected(index))
                self.assertLessEqual(sum(not stream.closed for stream in streams), 2)
            self.assertEqual(len(streams), 3)
            self.assertEqual([stream.closed for stream in streams], [False, True, False])
        reader.close()
        self.assertTrue(all(stream.closed for stream in streams))

    def test_tar_ranges_share_only_the_matching_source(self):
        first = self.write_index("first.tar")
        second = self.write_index("second.tar")
        second.with_suffix(".idx", replace=False).local_path().write_bytes(
            struct.pack(f"{len(self.offsets)}Q", *(value * 10 for value in self.offsets))
        )
        reader = CachedItarOffsetReader(cache_size=2)
        self.addCleanup(reader.close)
        with patch.object(first.fs, "open", wraps=first.fs.open) as opened:
            self.assertEqual(reader.get_itar_byte_offset(first, 0), self.expected(0))
            for index in (0, 32, 1, 33):
                self.assertEqual(
                    reader.get_itar_byte_offset(second, index),
                    tuple(value * 10 for value in self.expected(index)),
                )
            self.assertEqual(opened.call_count, 2)
        reader.close()

    def test_index_iteration_and_random_access_do_not_share_position(self):
        for reader_type, suffix in ((IJsonlIndexReader, "jsonl"), (TarIndexReader, "tar")):
            with self.subTest(reader=reader_type.__name__):
                path = self.write_index(f"iteration.{suffix}")
                with reader_type(path) as reader:
                    self.assertEqual(len(reader), len(self.offsets))
                    iterator = iter(reader)
                    self.assertEqual(next(iterator), self.offsets[0])
                    self.assertEqual(reader[40], self.offsets[40])
                    self.assertEqual(list(iterator), self.offsets[1:])
                    for bad in (-1, len(self.offsets), 2**64):
                        with self.assertRaises(IndexError):
                            reader[bad]
                        with self.assertRaises(IndexError):
                            reader.byte_range(bad)


class TestTarPositionalIO(unittest.TestCase):
    root: Path

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_tar(self, name, prefix="sample", format=tarfile.PAX_FORMAT):
        path = self.root / name
        payloads = {f"{prefix}.txt": b"small payload", f"{prefix}.json": b"x" * 20000}
        with tarfile.open(path, "w", format=format) as archive:
            for filename, payload in payloads.items():
                info = tarfile.TarInfo(filename)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            end = archive.offset
        with tarfile.open(path, "r:") as archive:
            members = archive.getmembers()
        return EPath(path), payloads, members, end

    def test_raw_and_parsed_reads_share_cache_and_eviction(self):
        fixtures = [self.write_tar(f"part-{i}.tar") for i in range(3)]

        class SampleReader(ITarReader[int]):
            def __len__(self):
                return len(fixtures)

            def __str__(self):
                return "SampleReader"

            def _get_itar_sample_pointer(self, index):
                return ITarSamplePointer(
                    tar_file_id=index, byte_offset=0, byte_size=fixtures[index][3]
                )

        paths = [fixture[0] for fixture in fixtures]
        reader = SampleReader(
            EPath(self.root),
            [p.name for p in paths],
            paths,
            itar_cache_size=2,
            tar_read_window_count=2,
        )
        self.addCleanup(reader.close)

        def read_raw(index):
            member = fixtures[index][2][0]
            return reader._get_part_by_raw_sample_pointer(
                ITarRawSamplePartPointer(
                    tar_file_id=index, raw_byte_offset=member.offset_data, raw_byte_size=member.size
                ),
                member.name,
            )[0]

        with patch.object(paths[0].fs, "open", wraps=paths[0].fs.open) as opened:
            first = reader.itar_files_cache[0]
            self.assertEqual(first.reader.read_window_size, 128 * 1024)
            with patch.object(first.reader, "_read_range", wraps=first.reader._read_range) as fetch:
                self.assertEqual(reader[0]["txt"], b"small payload")
                position = first.offset
                self.assertEqual(read_raw(0), b"small payload")
                fetch.assert_called_once()
                self.assertEqual(fetch.call_args.args[1:], (0, 128 * 1024))
            self.assertIs(reader.itar_files_cache[0], first)
            self.assertEqual(first.offset, position)
            self.assertEqual(opened.call_count, 1)

            self.assertEqual(read_raw(1), b"small payload")
            second = reader.itar_files_cache[1]
            self.assertEqual(second.offset, 0, "Raw reads advanced the tar header offset")
            self.assertFalse(hasattr(second, "fileobj"))
            self.assertEqual(reader[1]["json"], b"x" * 20000)
            self.assertEqual(opened.call_count, 2)
            self.assertEqual(read_raw(2), b"small payload")
            self.assertEqual(opened.call_count, 3)
            self.assertEqual(len(reader.itar_files_cache), 2)
            self.assertTrue(first.closed)
            self.assertTrue(first.reader.closed)
            third = reader.itar_files_cache[2]
            reader.close()
            self.assertEqual(len(reader.itar_files_cache), 0)
            for entry in (second, third):
                self.assertTrue(entry.closed)
                self.assertTrue(entry.reader.closed)

    def test_gnu_and_pax_headers_use_positional_io(self):
        from multistorageclient.file import PosixFile

        for format in (tarfile.GNU_FORMAT, tarfile.PAX_FORMAT):
            with self.subTest(format=format):
                path, payloads, _, _ = self.write_tar("long.tar", prefix="a" * 150, format=format)
                with (
                    patch.object(PosixFile, "seek", side_effect=AssertionError("Source seek")),
                    patch.object(PosixFile, "read", side_effect=AssertionError("Source read")),
                    patch.object(
                        PosixFile, "readinto", side_effect=AssertionError("Source readinto")
                    ),
                    ITarFile(reader=path.open_reader()) as archive,
                ):
                    actual = {member.name: archive.read_member(member) for member in archive}
                    self.assertEqual(actual, payloads)
                self.assertTrue(archive.reader.closed)

    def assert_matches_stdlib(self, path):
        def entries(archive, read_member):
            return [
                (
                    member.name,
                    member.type,
                    member.size,
                    member.offset,
                    member.offset_data,
                    member.linkname,
                    member.pax_headers,
                    member.sparse,
                    read_member(member) if member.isfile() else None,
                )
                for member in archive
            ]

        with tarfile.open(path, "r:") as archive:
            expected = entries(archive, lambda member: archive.extractfile(member).read())
        with ITarFile(reader=EPath(path).open_reader()) as archive:
            actual = entries(archive, archive.read_member)
            self.assertFalse(hasattr(archive, "fileobj"))
            self.assertFalse(hasattr(archive, "members"))
        self.assertEqual(actual, expected)

    def test_extended_headers_are_processed_once(self):
        original = tarfile.TarInfo._proc_member
        for format, extension in (
            (tarfile.GNU_FORMAT, tarfile.GNUTYPE_LONGNAME),
            (tarfile.PAX_FORMAT, tarfile.XHDTYPE),
        ):
            with self.subTest(format=format):
                path, payloads, _, _ = self.write_tar(
                    "decode-once.tar", prefix="a" * 150, format=format
                )
                processed = []

                def process(member, context):
                    processed.append(member.type)
                    return original(member, context)

                with patch.object(tarfile.TarInfo, "_proc_member", process):
                    with ITarFile(reader=path.open_reader()) as archive:
                        actual = {member.name: archive.read_member(member) for member in archive}
                self.assertEqual(actual, payloads)
                self.assertEqual(processed.count(extension), 2)
                self.assertEqual(processed.count(tarfile.REGTYPE), 2)

    def test_extended_metadata_global_headers_and_nonfile_members(self):
        for format in (tarfile.GNU_FORMAT, tarfile.PAX_FORMAT):
            with self.subTest(format=format):
                path = self.root / "metadata.tar"
                options = (
                    {"pax_headers": {"uname": "global-user"}}
                    if format == tarfile.PAX_FORMAT
                    else {}
                )
                with tarfile.open(path, "w", format=format, **options) as archive:
                    for name, type in (
                        ("directory", tarfile.DIRTYPE),
                        ("symlink", tarfile.SYMTYPE),
                        ("hardlink", tarfile.LNKTYPE),
                        ("fifo", tarfile.FIFOTYPE),
                    ):
                        info = tarfile.TarInfo(name)
                        info.type = type
                        if info.issym() or info.islnk():
                            info.linkname = "long-target/" * 20
                        archive.addfile(info)
                    for index in range(2):
                        info = tarfile.TarInfo(("ü" * 100) + str(index))
                        data = b"payload" * 100
                        info.size = len(data)
                        if format == tarfile.PAX_FORMAT:
                            info.pax_headers = {"comment": "c" * 20000}
                        archive.addfile(info, io.BytesIO(data))
                self.assert_matches_stdlib(path)

    @unittest.skipUnless(shutil.which("tar"), "requires GNU tar to generate sparse formats")
    def test_sparse_formats_match_stdlib(self):
        if (
            b"GNU tar"
            not in subprocess.run(["tar", "--version"], capture_output=True, check=True).stdout
        ):
            self.skipTest("requires GNU tar")
        sparse = self.root / "sparse.bin"
        with sparse.open("wb") as stream:
            for index in range(16):
                stream.seek(index * 8192)
                stream.write(bytes([index + 1]) * 32)
            stream.truncate(16 * 8192)
        (self.root / "tail.txt").write_bytes(b"tail")
        for format, version in (("gnu", None), ("pax", "0.0"), ("pax", "0.1"), ("pax", "1.0")):
            with self.subTest(format=format, version=version):
                path = self.root / "sparse.tar"
                command = ["tar", "--sparse", f"--format={format}"]
                if version is not None:
                    command.append(f"--sparse-version={version}")
                subprocess.run(
                    command + ["-cf", str(path), "-C", str(self.root), "sparse.bin", "tail.txt"],
                    check=True,
                )
                self.assert_matches_stdlib(path)

    def test_bad_headers_and_truncated_payloads_raise(self):
        info = tarfile.TarInfo("sample.txt")
        info.size = 20000
        valid = info.tobuf(format=tarfile.USTAR_FORMAT)
        bad_checksum = bytearray(valid)
        bad_checksum[0] ^= 1
        for contents in (valid[:100], bytes(bad_checksum), valid + b"short payload"):
            with self.subTest(size=len(contents)):
                path = self.root / "bad.tar"
                path.write_bytes(contents)
                with self.assertRaises(tarfile.ReadError):
                    with ITarFile(reader=EPath(path).open_reader()) as archive:
                        member = archive.next()
                        archive.read_member(member)
                self.assertTrue(archive.reader.closed)

    def test_malformed_pax_matches_stdlib(self):
        path = self.root / "malformed-pax.tar"
        payload = b"12 path=x\n"
        header = tarfile.TarInfo("pax")
        header.type = tarfile.XHDTYPE
        header.size = len(payload)
        path.write_bytes(
            header.tobuf(format=tarfile.USTAR_FORMAT)
            + payload.ljust(512, b"\0")
            + tarfile.TarInfo("sample.txt").tobuf(format=tarfile.USTAR_FORMAT)
            + b"\0" * 1024
        )
        # Supported Python releases differ in how strictly PAX framing is checked.
        try:
            with tarfile.open(path, "r:") as reference:
                list(reference)
        except tarfile.ReadError:
            with self.assertRaises(tarfile.ReadError):
                with ITarFile(reader=EPath(path).open_reader()) as archive:
                    list(archive)
        else:
            self.assert_matches_stdlib(path)

    def test_exception_closes_owned_reader(self):
        path, _, _, _ = self.write_tar("error.tar")
        positional = path.open_reader()
        with self.assertRaisesRegex(RuntimeError, "consumer failed"):
            with ITarFile(reader=positional) as archive:
                self.assertIsNotNone(archive.next())
                raise RuntimeError("consumer failed")
        self.assertTrue(positional.closed)
        self.assertTrue(archive.closed)


class TestEPathReaderSize(unittest.TestCase):
    def test_reads_binary_and_returns_byte_sizes(self):
        with tempfile.TemporaryDirectory() as temporary:
            physical = Path(temporary) / "data"
            for content in (b"", "héllo\r\n".encode("utf-8")):
                with self.subTest(content=content):
                    physical.write_bytes(content)
                    with EPath(physical).open_reader() as reader:
                        self.assertEqual(reader.size, len(content))
                        self.assertEqual(reader.read_at(0, len(content) + 1), content)

    def test_local_size_uses_open_descriptor(self):
        with tempfile.TemporaryDirectory() as temporary:
            physical = Path(temporary) / "data"
            physical.write_bytes(b"original data")
            path = EPath(physical)
            replacement = physical.with_suffix(".new")
            replacement.write_bytes(b"new")
            with path.open_reader() as reader:
                os.replace(replacement, physical)
                with patch.object(
                    EPath, "size", side_effect=AssertionError("Path metadata queried")
                ):
                    self.assertEqual(reader.size, 13)
                    self.assertEqual(reader.read_at(0, 20), b"original data")

    def test_non_posix_stream_uses_path_metadata(self):
        class ObjectStream(io.BytesIO):
            def fileno(self):
                raise AssertionError("An object stream may expose a dummy descriptor")

        path = EPath("/unused")
        for stream in (io.BytesIO(b"data"), ObjectStream(b"data")):
            with (
                self.subTest(stream=type(stream).__name__),
                patch.object(path.fs, "open", return_value=stream) as open_file,
                patch.object(EPath, "size", return_value=17) as size_query,
                path.open_reader(prefetch_file=True) as reader,
            ):
                self.assertEqual(reader.size, 17)
                self.assertEqual(reader.size, 17)
                self.assertEqual(stream.tell(), 0)
                open_file.assert_called_once_with(
                    path._internal_str_path, "rb", buffering=0, prefetch_file=True
                )
                size_query.assert_called_once_with()

    def test_metadata_provider_size_remains_authoritative(self):
        with tempfile.TemporaryDirectory() as temporary:
            physical = Path(temporary) / "data"
            physical.write_bytes(b"physical")
            path = EPath(physical)
            with path.open("rb") as stream:
                stream._storage_client = SimpleNamespace(_metadata_provider=object())
                with (
                    patch.object(path.fs, "open", return_value=stream),
                    patch.object(EPath, "size", return_value=23),
                    patch("os.fstat", side_effect=AssertionError("Descriptor inspected")),
                    path.open_reader() as reader,
                ):
                    self.assertEqual(reader.size, 23)

    def test_size_failure_closes_mapped_array_stream(self):
        path = EPath("/unused")
        stream = io.BytesIO(b"data")
        with (
            patch.object(path.fs, "open", return_value=stream),
            patch.object(EPath, "size", side_effect=OSError("metadata failure")),
        ):
            with self.assertRaisesRegex(OSError, "metadata failure"):
                path.map(dtype="u1", use_mmap=False)
        self.assertTrue(stream.closed)

    def test_descriptor_size_failure_closes_mapped_array_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            physical = Path(temporary) / "data"
            physical.write_bytes(b"data")
            path = EPath(physical)
            with path.open("rb") as stream:
                with (
                    patch.object(path.fs, "open", return_value=stream),
                    patch("os.fstat", side_effect=OSError("descriptor failure")),
                ):
                    with self.assertRaisesRegex(OSError, "descriptor failure"):
                        path.map(dtype="u1")
                self.assertTrue(stream.closed)
