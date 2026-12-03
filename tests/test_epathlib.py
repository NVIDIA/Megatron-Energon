# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""This module tests the EPath class, our custom version of pathlib.Path"""

import io
import json
import logging
import multiprocessing
import os
import pickle
import struct
import sys
import tarfile
import tempfile
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from megatron.energon.epathlib import (
    DEFAULT_PROFILE_NAME,
    EPath,
    EPathNumpyMappedArray,
    EPathReadMappedArray,
)
from megatron.energon.epathlib.mapped_array import map_epath
from megatron.energon.flavors.common.manifest.paths import (
    INDEX_SQLITE_FILENAME,
    INFO_JSON_FILENAME,
    MAIN_FOLDER_NAME,
)
from megatron.energon.flavors.webdataset.itar import ITarFile
from tests.epath_s3_emulator import setup_s3_emulator
from tests.s3_emulator.handler import S3RequestHandler
from tests.s3_emulator.test import s3_emulator


class TestSharedLocalReads(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = EPath(Path(self.temp_dir.name) / "shared.data")
        self.payload = bytes(range(251)) * 10000
        self.path.local_path().write_bytes(self.payload)

    @unittest.skipUnless(hasattr(os, "pread") or hasattr(os, "preadv"), "requires positional reads")
    def test_local_reader_preopens_with_descriptor_headroom(self):
        for limit, opens_at_construction in ((4096, 1), (1, 0)):
            with (
                self.subTest(limit=limit),
                patch.object(os, "sysconf", return_value=limit),
                patch.object(self.path.fs, "open", wraps=self.path.fs.open) as opened,
            ):
                reader = self.path.open_reader()
                self.addCleanup(reader.close)
                self.assertEqual(opened.call_count, opens_at_construction)
                self.assertEqual(reader.size, len(self.payload))
                self.assertEqual(reader.read_at(0, 5), self.payload[:5])
                opened.assert_called_once()
                reader.close()

    def test_slow_open_does_not_block_another_file(self):
        other = self.path.with_suffix(".other")
        other.write_bytes(b"other")
        opening, resume = Event(), Event()
        original_open = self.path.fs.open

        def open_file(path, *args, **kwargs):
            if path == self.path._internal_str_path:
                opening.set()
                self.assertTrue(resume.wait(10), "Timed out waiting to finish the open")
            return original_open(path, *args, **kwargs)

        def open_reader(path):
            reader = path.open_reader()
            reader.ensure_open()
            return reader

        with patch.object(self.path.fs, "open", open_file), ThreadPoolExecutor(2) as executor:
            first = executor.submit(open_reader, self.path)
            try:
                self.assertTrue(opening.wait(5))
                with executor.submit(open_reader, other).result(timeout=5) as independent:
                    self.assertEqual(independent.read_at(0, 5), b"other")
            finally:
                resume.set()
                first.result(timeout=5).close()

    def check_threaded_reader(self, reader):
        barrier = Barrier(8)

        def read_ranges(index):
            barrier.wait(timeout=10)
            for step in range(30):
                offset = (index * 7919 + step * 13007) % (len(self.payload) - 20000)
                self.assertEqual(
                    reader.read_at(offset, 20000), self.payload[offset : offset + 20000]
                )
            self.assertEqual(reader.read_at(len(self.payload) - 91, 91), self.payload[-91:])

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(read_ranges, range(8)))

    @unittest.skipUnless(hasattr(os, "preadv") or hasattr(os, "pread"), "requires positional reads")
    def test_positional_reads_allow_parallel_readers_without_moving_handle(self):
        from multistorageclient.file import PosixFile

        with (
            patch.object(self.path.fs, "open", wraps=self.path.fs.open) as opened,
            patch.object(PosixFile, "seek", side_effect=AssertionError("MSC seek used")),
            patch.object(PosixFile, "readinto", side_effect=AssertionError("MSC read used")),
        ):
            with self.path.open_reader() as pinned:
                os.lseek(pinned._stream.fileno(), 37, os.SEEK_SET)
                self.check_threaded_reader(pinned)
                self.assertEqual(os.lseek(pinned._stream.fileno(), 0, os.SEEK_CUR), 37)
            self.assertEqual(opened.call_count, 1)

    def test_msc_fallback_serializes_parallel_readers_without_inspecting_descriptor(self):
        class MSCStream(io.BytesIO):
            def fileno(self):
                raise AssertionError("Object descriptors must not be inspected")

            def seek(self, offset, whence=os.SEEK_SET):
                result = super().seek(offset, whence)
                # Force scheduling between seek and read to exercise the shared lock.
                time.sleep(0)
                return result

        backing = MSCStream(self.payload)
        with patch.object(self.path.fs, "open", return_value=backing) as opened:
            with self.path.open_reader() as reader:
                self.check_threaded_reader(reader)
            opened.assert_called_once()
        self.assertTrue(backing.closed)

    @unittest.skipUnless(hasattr(os, "pread"), "requires pread")
    def test_positional_read_and_msc_platform_fallbacks(self):
        for use_pread in (True, False):
            with self.subTest(use_pread=use_pread), patch.dict(os.__dict__):
                os.__dict__.pop("preadv", None)
                if not use_pread:
                    os.__dict__.pop("pread", None)
                with self.path.open_reader() as reader:
                    self.assertEqual(reader.read_at(12345, 30000), self.payload[12345:42345])
                    self.assertEqual(reader.read_at(reader.size - 17, 17), self.payload[-17:])

    def test_new_readers_see_epath_writes_and_replacements(self):
        with self.path.open_reader() as reader:
            self.assertEqual(reader.read_at(0, 5), self.payload[:5])
        self.path.write_bytes(b"rewritten")
        with self.path.open_reader() as reader:
            self.assertEqual(reader.read_at(0, 100), b"rewritten")
        replacement = EPath(Path(self.temp_dir.name) / "replacement")
        replacement.write_bytes(b"replacement")
        replacement.move(self.path)
        with self.path.open_reader() as reader:
            self.assertEqual(reader.read_at(0, 100), b"replacement")
        self.path.unlink()
        reader = self.path.open_reader()
        self.addCleanup(reader.close)
        with self.assertRaises(FileNotFoundError):
            reader.ensure_open()

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_forked_reader_reads_the_opened_path(self):
        source = EPath(self.path)
        with source.open_reader() as reader:
            # A reader keeps its source even if the caller changes its EPath.
            source.internal_path = source.internal_path.with_name("not-the-opened-file")
            ctx = multiprocessing.get_context("fork")
            parent, child = ctx.Pipe()

            def read_child():
                try:
                    child.send(reader.read_at(50000, 20000))
                finally:
                    child.close()

            process = ctx.Process(target=read_child)
            process.start()
            child.close()
            try:
                self.assertTrue(parent.poll(15), "child reader did not respond")
                self.assertEqual(parent.recv(), self.payload[50000:70000])
                self.assertEqual(reader.read_at(100, 20000), self.payload[100:20100])
            finally:
                parent.close()
                process.join(15)
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.assertEqual(process.exitcode, 0)


class TestEPathPositionalReads(unittest.TestCase):
    path: EPath
    payload: bytes

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = EPath(Path(temporary.name) / "source")
        self.payload = bytes(range(251)) * 1000
        self.path.write_bytes(self.payload)

    def test_ranges_buffers_eof_and_independent_ownership(self):
        from multistorageclient.file import PosixFile

        with (
            patch.object(self.path.fs, "open", wraps=self.path.fs.open) as opened,
            patch.object(EPath, "size", side_effect=AssertionError("Path metadata queried")),
            patch.object(PosixFile, "seek", side_effect=AssertionError("Cursor seek used")),
            patch.object(PosixFile, "read", side_effect=AssertionError("Cursor read used")),
            patch.object(PosixFile, "readinto", side_effect=AssertionError("Cursor readinto used")),
        ):
            with self.path.open_reader() as first, self.path.open_reader() as second:
                self.assertFalse(hasattr(first, "seek"))
                self.assertFalse(hasattr(first, "tell"))
                self.assertEqual(first.size, len(self.payload))
                self.assertEqual(first.read_at(1000, 20000), self.payload[1000:21000])
                buffer = bytearray(25000)
                self.assertEqual(second.readinto_at(buffer, 19000), len(buffer))
                self.assertEqual(buffer, self.payload[19000:44000])
                self.assertEqual(first.read_at(0, 16), self.payload[:16])
                self.assertEqual(second.read_at(len(self.payload) - 3, 10), self.payload[-3:])
                self.assertEqual(second.read_at(len(self.payload) + 100, 10), b"")
                tail = bytearray(b"x" * 10)
                self.assertEqual(second.readinto_at(tail, len(self.payload) - 3), 3)
                self.assertEqual(tail, self.payload[-3:] + b"x" * 7)
                self.assertEqual(second.read_at(0, 0), b"")
                with self.assertRaises(ValueError):
                    first.read_at(-1, 2)
                with self.assertRaises(ValueError):
                    first.read_at(0, -1)
                with self.assertRaises(TypeError):
                    first.readinto_at(b"readonly", 0)
                first.close()
                self.assertEqual(second.read_at(19, 20000), self.payload[19:20019])
                self.assertEqual(opened.call_count, 2)
            with self.assertRaises(ValueError):
                second.read_at(0, 1)

    @unittest.skipUnless(
        hasattr(os, "fork") and (hasattr(os, "pread") or hasattr(os, "preadv")),
        "requires fork and positional reads",
    )
    def test_forked_posix_reader_reuses_descriptor_without_moving_cursor(self):
        from multistorageclient.file import PosixFile

        ctx = multiprocessing.get_context("fork")

        def run_child(operation):
            parent, child = ctx.Pipe()

            def target():
                try:
                    child.send(operation())
                except BaseException as exc:
                    child.send(repr(exc))
                finally:
                    child.close()

            process = ctx.Process(target=target)
            process.start()
            child.close()
            try:
                self.assertTrue(parent.poll(15), "Forked POSIX reader did not respond")
                result = parent.recv()
                process.join(15)
                self.assertEqual(process.exitcode, 0)
                return result
            finally:
                parent.close()
                if process.is_alive():
                    process.terminate()
                    process.join(5)

        with self.path.fs.open(self.path._internal_str_path, "rb", buffering=0) as raw:
            self.assertIs(type(raw), PosixFile)
            self.assertEqual(raw.read(10), self.payload[:10])
            self.assertEqual(run_child(lambda: raw.read(20)), self.payload[10:30])
            # Raw MSC inherits the same kernel open-file description and offset.
            self.assertEqual(raw.tell(), 30)

        with self.path.open_reader() as reader:
            inherited_stream, inherited_lock = reader._stream, reader._lock

            def positional_child():
                size = reader.size
                target = bytearray(100)
                count = reader.readinto_at(target, 1000)
                reused = reader._stream is inherited_stream
                fresh_lock = reader._lock is not inherited_lock
                reader.close()
                return size, count, bytes(target), reused, fresh_lock

            with inherited_lock:
                result = run_child(positional_child)
            self.assertEqual(result, (len(self.payload), 100, self.payload[1000:1100], True, True))
            self.assertEqual(reader.read_at(2000, 100), self.payload[2000:2100])
            self.assertEqual(inherited_stream.tell(), 0)

        with self.path.open_reader() as reader:
            inherited_stream = reader._stream

            def cursor_child():
                with patch(
                    "megatron.energon.epathlib.reader.os", SimpleNamespace(getpid=os.getpid)
                ):
                    payload = reader.read_at(1000, 100)
                    return payload, reader._stream is not inherited_stream

            self.assertEqual(run_child(cursor_child), (self.payload[1000:1100], True))
            self.assertEqual(inherited_stream.tell(), 0)

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_concurrent_first_reads_after_fork_reopen_once(self):
        path = EPath(self.path)
        path.fs = SimpleNamespace(
            profile="cursor-reader",
            get_posix_path=lambda _path: None,
            open=lambda *args, **kwargs: io.BytesIO(self.payload),
        )
        ctx = multiprocessing.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)

        with path.open_reader() as reader:

            def read_in_child():
                resolving, resume, second_started, duplicate = (Event() for _ in range(4))
                fresh_client = SimpleNamespace(open=path.fs.open)

                def resolve(_url):
                    if resolving.is_set():
                        duplicate.set()
                    resolving.set()
                    if not resume.wait(5):
                        raise TimeoutError("Timed out waiting to finish the fork transition")
                    return fresh_client, ""

                def second_read():
                    second_started.set()
                    return reader.read_at(8, 4)

                try:
                    with (
                        patch(
                            "megatron.energon.epathlib.reader.msc.resolve_storage_client",
                            side_effect=resolve,
                        ) as resolved,
                        ThreadPoolExecutor(2) as threads,
                    ):
                        first = threads.submit(reader.read_at, 0, 4)
                        try:
                            self.assertTrue(resolving.wait(5))
                            second = threads.submit(second_read)
                            self.assertTrue(second_started.wait(5))
                            duplicate.wait(0.5)
                        finally:
                            resume.set()
                        child.send((first.result(5), second.result(5), resolved.call_count))
                except BaseException as exc:
                    child.send(repr(exc))
                finally:
                    reader.close()
                    child.close()

            process = ctx.Process(target=read_in_child)
            try:
                process.start()
                child.close()
                self.assertTrue(parent.poll(15), "Forked reader did not respond")
                self.assertEqual(parent.recv(), (self.payload[:4], self.payload[8:12], 1))
                process.join(5)
                self.assertEqual(process.exitcode, 0)
            finally:
                parent.close()
                child.close()
                if process.pid is not None and process.is_alive():
                    process.terminate()
                    process.join(5)

    def test_remote_profiles_keep_distinct_backing_files(self):
        first, second = EPath(self.path), EPath(self.path)
        for path, profile, content in ((first, "one", b"first"), (second, "two", b"second")):
            path.fs = SimpleNamespace(
                profile=profile,
                get_posix_path=lambda path: None,
                open=lambda *args, data=content, **kwargs: io.BytesIO(data),
            )
        with (
            first.open_reader() as one,
            second.open_reader() as two,
            EPath(first).open_reader() as alias,
        ):
            self.assertEqual(alias.read_at(0, 5), b"first")
            self.assertIsNot(one._stream, two._stream)
            self.assertEqual(one.read_at(0, 5), b"first")
            self.assertEqual(two.read_at(0, 6), b"second")

    def test_parallel_short_msc_reads_and_metadata_size(self):
        class ShortMSCStream(io.BytesIO):
            def fileno(self):
                raise AssertionError("Dummy descriptor inspected")

            def seek(self, offset, whence=os.SEEK_SET):
                result = super().seek(offset, whence)
                time.sleep(0)
                return result

            def read(self, size=-1):
                return super().read(min(size, 73))

            def readinto(self, buffer):
                return super().readinto(memoryview(buffer)[:61])

        backing = ShortMSCStream(self.payload)
        with (
            patch.object(self.path.fs, "get_posix_path", return_value=None),
            patch.object(self.path.fs, "open", return_value=backing),
            patch.object(EPath, "size", return_value=17),
        ):
            with self.path.open_reader() as reader:
                self.assertEqual(reader.size, 17)

                def read_ranges(index):
                    for step in range(10):
                        offset = index * 1003 + step * 129
                        self.assertEqual(
                            reader.read_at(offset, 300), self.payload[offset : offset + 300]
                        )
                        target = bytearray(200)
                        self.assertEqual(reader.readinto_at(target, offset), 200)
                        self.assertEqual(target, self.payload[offset : offset + 200])

                with ThreadPoolExecutor(max_workers=8) as executor:
                    list(executor.map(read_ranges, range(8)))
            self.assertTrue(backing.closed)


class TestEPathS3PositionalReads(unittest.TestCase):
    root: Path
    payload: bytes

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.payload = bytes(range(251)) * 1000

    @contextmanager
    def s3_source(self, mode):
        from multistorageclient.file import ObjectFile

        counts = Counter()
        count_lock = Lock()
        original_get, original_head = S3RequestHandler.do_GET, S3RequestHandler.do_HEAD

        def counted_get(handler):
            with count_lock:
                counts["GET"] += 1
                counts[("Range", handler.headers.get("Range"))] += 1
            return original_get(handler)

        def counted_head(handler):
            with count_lock:
                counts["HEAD"] += 1
            return original_head(handler)

        original_init = ObjectFile.__init__

        def range_init(stream, *args, **kwargs):
            # Exercise MSC's large-object range reader with a small fixture.
            kwargs["memory_load_limit"] = 0
            original_init(stream, *args, **kwargs)

        with s3_emulator(credentials={"test": "test"}) as server:
            server.state.create_bucket("reader")
            server.state.put_object("reader", "payload", self.payload)
            profile = f"read_at_{uuid4().hex}"
            config = {
                "profiles": {
                    profile: {
                        "storage_provider": {
                            "type": "s3",
                            "options": {
                                "base_path": "",
                                "endpoint_url": f"http://127.0.0.1:{server.port}",
                                "region_name": "us-east-1",
                            },
                        },
                        "credentials_provider": {
                            "type": "S3Credentials",
                            "options": {"access_key": "test", "secret_key": "test"},
                        },
                        "caching_enabled": mode in ("disk", "cached_range"),
                    }
                }
            }
            if mode in ("disk", "cached_range"):
                config["cache"] = {
                    "size": "4M",
                    "cache_line_size": "1M",
                    "location": str(self.root / profile),
                    "check_source_version": False,
                    "prefetch_file": mode == "disk",
                }
            config_path = self.root / f"{profile}.json"
            config_path.write_text(json.dumps(config))
            with (
                patch.dict(os.environ, {"MSC_CONFIG": str(config_path)}),
                patch.object(S3RequestHandler, "do_GET", counted_get),
                patch.object(S3RequestHandler, "do_HEAD", counted_head),
                patch.object(S3RequestHandler, "log_message", lambda *args: None),
                patch.object(ObjectFile, "__init__", range_init)
                if mode == "range"
                else nullcontext(),
            ):
                path = EPath(f"msc://{profile}/reader/payload")
                if mode == "disk":
                    # MSC 1.0.1's cold-cache lock path mishandles leading slashes.
                    # Seed the full-file cache to exercise its real disk handle.
                    path.fs._cache_manager.set("/reader/payload", self.payload)
                yield path, counts

    def test_s3_open_inherits_msc_prefetch_setting(self):
        for mode in ("cached_range", "disk"):
            with self.subTest(mode=mode), self.s3_source(mode) as (path, _):
                expected = mode == "disk"
                with path.open("rb") as stream:
                    self.assertEqual(stream._prefetch_file, expected)
                with path.open_reader() as reader:
                    self.assertEqual(reader._stream._prefetch_file, expected)
                    self.assertEqual(reader.size, len(self.payload))

    def test_s3_range_size_reuses_open_metadata_and_preserves_cursor(self):
        with self.s3_source("range") as (path, counts):
            reader = path.open_reader()
            self.assertEqual((counts["HEAD"], counts["GET"]), (0, 0))
            with reader:
                stream = reader._stream
                stream.seek(37)
                self.assertEqual(reader.size, len(self.payload))
                self.assertEqual(stream.tell(), 37)
                self.assertEqual((counts["HEAD"], counts["GET"]), (1, 0))

    def test_s3_requests_do_not_increase(self):
        ranges = (
            (0, 8),
            (8, 8),
            (32, 17),
            (8190, 20),
            (65520, 64),
            (len(self.payload) - 5, 20),
            (len(self.payload) + 10, 8),
            (0, 0),
        )
        for mode, readinto in product(("memory", "range", "cached_range", "disk"), (False, True)):
            with self.subTest(mode=mode, readinto=readinto):
                with self.s3_source(mode) as (path, counts):
                    with path.open("rb", prefetch_file=mode in ("memory", "disk")) as stream:
                        for offset, size in ranges:
                            stream.seek(offset)
                            self.assertEqual(
                                stream.read(size), self.payload[offset : offset + size]
                            )
                    baseline = counts.copy()
                with self.s3_source(mode) as (path, counts):
                    with path.open_reader(prefetch_file=mode in ("memory", "disk")) as reader:
                        for offset, size in ranges:
                            if readinto:
                                target = bytearray(size)
                                count = reader.readinto_at(target, offset)
                                actual = bytes(target[:count])
                            else:
                                actual = reader.read_at(offset, size)
                            self.assertEqual(actual, self.payload[offset : offset + size])
                    for method in ("GET", "HEAD"):
                        self.assertLessEqual(
                            counts[method], baseline[method], (mode, counts, baseline)
                        )
                    self.assertEqual(
                        {key: value for key, value in counts.items() if isinstance(key, tuple)},
                        {key: value for key, value in baseline.items() if isinstance(key, tuple)},
                    )

    def test_tar_parser_and_direct_payload_reads_do_not_add_s3_requests(self):
        buffer = io.BytesIO()
        payloads = {"sample.txt": b"small payload", "sample.json": b"x" * 20000}
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name, data in payloads.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        self.payload = buffer.getvalue()
        for mode in ("memory", "range", "cached_range", "disk"):
            with self.subTest(mode=mode):
                with self.s3_source(mode) as (path, counts):
                    with path.open("rb", prefetch_file=mode in ("memory", "disk")) as stream:
                        with tarfile.open(fileobj=stream, mode="r:") as archive:
                            actual = {
                                info.name: archive.extractfile(info).read() for info in archive
                            }
                            self.assertEqual(actual, payloads)
                    baseline = counts.copy()
                with self.s3_source(mode) as (path, counts):
                    with ITarFile(
                        reader=path.open_reader(
                            prefetch_file=mode in ("memory", "disk"),
                            read_window_size=128 * 1024,
                            read_window_count=2,
                        )
                    ) as archive:
                        self.assertEqual(archive.reader.read_window_size, 0)
                        actual = {info.name: archive.read_member(info) for info in archive}
                        self.assertEqual(actual, payloads)
                    for method in ("GET", "HEAD"):
                        self.assertLessEqual(
                            counts[method], baseline[method], (mode, counts, baseline)
                        )

    def test_alternating_sequences_share_one_handle_without_extra_s3_requests(self):
        ranges = [
            (stream, stream * 131072 + jump * 32768 + sample * 128, 128)
            for jump in range(2)
            for sample in range(100)
            for stream in range(2)
        ]
        for mode in ("memory", "range", "cached_range", "disk"):
            with self.subTest(mode=mode):
                with self.s3_source(mode) as (path, counts):
                    with path.open_reader(prefetch_file=mode in ("memory", "disk")) as reader:
                        for _, offset, size in ranges:
                            self.assertEqual(
                                reader.read_at(offset, size), self.payload[offset : offset + size]
                            )
                    baseline = counts.copy()
                with self.s3_source(mode) as (path, counts):
                    with patch.object(path.fs, "open", wraps=path.fs.open) as opened:
                        with path.open_reader(prefetch_file=mode in ("memory", "disk")) as reader:
                            for stream, offset, size in ranges:
                                if stream == 0:
                                    actual = reader.read_at(offset, size)
                                else:
                                    target = bytearray(size)
                                    self.assertEqual(reader.readinto_at(target, offset), size)
                                    actual = bytes(target)
                                self.assertEqual(actual, self.payload[offset : offset + size])
                        opened.assert_called_once()
                        self.assertEqual(counts, baseline)

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_s3_reader_reopens_handle_client_and_lock_after_fork(self):
        for mode in ("memory", "range", "cached_range", "disk"):
            with self.subTest(mode=mode), self.s3_source(mode) as (path, _):
                with path.open_reader(prefetch_file=mode in ("memory", "disk")) as reader:
                    original_stream, original_lock = reader._stream, reader._lock
                    parent, child = multiprocessing.get_context("fork").Pipe()

                    def read_child():
                        try:
                            self.assertEqual(
                                reader.read_at(10000, 20000), self.payload[10000:30000]
                            )
                            child.send(
                                (
                                    reader._stream is not original_stream,
                                    reader._lock is not original_lock,
                                    reader._stream._storage_client
                                    is not original_stream._storage_client,
                                    type(reader._stream._file).__name__,
                                )
                            )
                            reader.close()
                        except BaseException as exc:
                            child.send(repr(exc))
                        finally:
                            child.close()

                    process = multiprocessing.get_context("fork").Process(target=read_child)
                    try:
                        # An inherited locked fallback must not block the child's fresh handle.
                        with original_lock:
                            process.start()
                            child.close()
                            self.assertTrue(parent.poll(15), "Forked S3 reader did not respond")
                            result = parent.recv()
                        self.assertIsInstance(result, tuple, result)
                        self.assertEqual(result[:3], (True, True, True))
                        if mode == "memory":
                            self.assertEqual(result[3], "BytesIO")
                        elif mode in ("range", "cached_range"):
                            self.assertEqual(result[3], "RemoteFileReader")
                        self.assertEqual(reader.read_at(0, 20000), self.payload[:20000])
                        process.join(15)
                        self.assertEqual(process.exitcode, 0)
                    finally:
                        parent.close()
                        child.close()
                        if process.pid is not None and process.is_alive():
                            process.terminate()
                            process.join(5)


class TestEPath(unittest.TestCase):
    def setUp(self):
        logging.basicConfig(stream=sys.stderr, level=logging.INFO)

    def tearDown(self):
        pass

    def test_basic(self):
        """Some basic functionality tests"""

        p_rel = EPath("./subdir")
        p_abs = EPath("/tmp")

        p_comb = p_abs / p_rel
        # Those should not raise:
        assert not p_comb.is_file()
        assert not p_abs.is_file()
        assert p_abs.is_dir()

    def test_contextman(self):
        """Test the context manager"""

        tmp_file_path = "/tmp/testfile.bin"
        # First create a file
        with open(tmp_file_path, "wb") as f:
            f.write(struct.pack("H10s", 1337, b"1234567890"))

        # Test context manager reading
        p = EPath(tmp_file_path).open("rb")
        print(p)
        with p:
            b = p.read()
            assert isinstance(b, bytes)

            num, data = struct.unpack("H10s", b)
            logging.info(f"num: {num}")
            assert num == 1337
            assert data == b"1234567890"

        # Test context manager writing
        tmp_file_path2 = "/tmp/testfile2.bin"
        with EPath(tmp_file_path2).open("wb") as p:
            p.write(struct.pack("H10s", 1337, b"1234567890"))

    def test_localfs(self):
        """Test the local filesystem"""
        p = EPath("/tmp/testfile.bin")
        with p.open("wb") as f:
            f.write(b"dummycontent")
        assert p.is_file()
        assert p.size() == 12
        with p.open("rb") as f:
            assert f.read() == b"dummycontent"

        # Test relative paths
        revert_dir = os.getcwd()
        try:
            os.chdir("/tmp")
            p = EPath("testfile.bin")
            assert str(p) == "/tmp/testfile.bin"
            assert p.is_file()
            assert p.size() == 12
            with p.open("rb") as f:
                assert f.read() == b"dummycontent"

            p = EPath("nonexisting/../testfile.bin")
            assert str(p) == "/tmp/testfile.bin"

            p = EPath("../tmp/testfile.bin")
            assert str(p) == "/tmp/testfile.bin"
        finally:
            os.chdir(revert_dir)

        p.unlink()
        assert p.is_file() is False

    def test_glob(self):
        """Test the glob functionality"""

        # First create some files
        for i in range(10):
            with open(f"/tmp/epathtestfile_{i}.bin", "wb") as f:
                f.write(b"dummycontent")

        # Test globbing
        p = EPath("/tmp").glob("epathtestfile_*.bin")

        logging.info(f"p: {p}, type of p: {type(p)}")
        elems = list(p)
        assert len(elems) == 10
        for i, e in enumerate(elems):
            logging.info(f"glob_result[{i}]: {e}")
            assert isinstance(e, EPath)
            assert e.is_file()

        # Test globbing with a pattern
        p = EPath("/tmp").glob("epathtestfile_[0-3].bin")
        assert len(list(p)) == 4

    def test_dss_glob_walk(self):
        import megatron.energon.epathlib.epath as epath_mod

        orig_env_cache_dir = os.environ.get("NVDATASET_CACHE_DIR")
        orig_mod_cache_dir = epath_mod.NVDATASET_CACHE_DIR

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "nvds_cache"
            media_dir = cache_dir / "charts1234" / "v0" / "images"
            media_dir.mkdir(parents=True)
            (media_dir / "000.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (media_dir / "001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (media_dir / "002.txt").write_bytes(b"dummy")
            (cache_dir / "charts1234" / "v0" / "symlink").symlink_to(
                media_dir, target_is_directory=True
            )

            try:
                os.environ["NVDATASET_CACHE_DIR"] = str(cache_dir)
                epath_mod.NVDATASET_CACHE_DIR = EPath(cache_dir)

                root = EPath("dss://charts1234@v0")
                found = sorted(root.glob("**/*.jpg"))

                print(found)

                assert [str(path) for path in found] == [
                    "dss://charts1234@v0/images/000.jpg",
                    "dss://charts1234@v0/images/001.jpg",
                    "dss://charts1234@v0/symlink/000.jpg",
                    "dss://charts1234@v0/symlink/001.jpg",
                ]
                assert [path.relative_to(root) for path in found] == [
                    "images/000.jpg",
                    "images/001.jpg",
                    "symlink/000.jpg",
                    "symlink/001.jpg",
                ]

                found = sorted(root.walk())
                print(found)
                assert [str(p) for p in found] == [
                    "dss://charts1234@v0/images/000.jpg",
                    "dss://charts1234@v0/images/001.jpg",
                    "dss://charts1234@v0/images/002.txt",
                    "dss://charts1234@v0/symlink/000.jpg",
                    "dss://charts1234@v0/symlink/001.jpg",
                    "dss://charts1234@v0/symlink/002.txt",
                ]
                found = sorted((root / "symlink").walk())
                print(found)
                assert [str(p) for p in found] == [
                    "dss://charts1234@v0/symlink/000.jpg",
                    "dss://charts1234@v0/symlink/001.jpg",
                    "dss://charts1234@v0/symlink/002.txt",
                ]
                found = sorted(root.glob("symlink/*.txt"))
                print(found)
                assert [str(p) for p in found] == [
                    "dss://charts1234@v0/symlink/002.txt",
                ]
            finally:
                if orig_env_cache_dir is None:
                    os.environ.pop("NVDATASET_CACHE_DIR", None)
                else:
                    os.environ["NVDATASET_CACHE_DIR"] = orig_env_cache_dir
                epath_mod.NVDATASET_CACHE_DIR = orig_mod_cache_dir

    def test_s3_glob_walk(self):
        with setup_s3_emulator(profile_name="s3test_dss_walk") as s3_emulator:
            s3_emulator.put_object("test", "dir/file.txt", b"dummy")
            s3_emulator.put_object("test", "dir/subdir/file2.txt", b"dummy")
            s3_emulator.put_object("test", "dir/subdir/file3.blob", b"dummy")
            root = EPath("msc://s3test_dss_walk/test/dir")
            found = sorted(root.walk())
            print(found)
            assert [str(p) for p in found] == [
                "msc://s3test_dss_walk/test/dir/file.txt",
                "msc://s3test_dss_walk/test/dir/subdir/file2.txt",
                "msc://s3test_dss_walk/test/dir/subdir/file3.blob",
            ]

            found = sorted(root.glob("**/*.txt"))
            print(found)
            assert [str(p) for p in found] == [
                "msc://s3test_dss_walk/test/dir/file.txt",
                "msc://s3test_dss_walk/test/dir/subdir/file2.txt",
            ]

    def test_local_glob_walk(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = EPath(td)
            (td_path / "file.txt").write_text("dummy")
            (td_path / "subdir" / "file2.txt").write_text("dummy")
            (td_path / "subdir" / "file3.blob").write_text("dummy")
            (Path(td) / "symlink").symlink_to(Path(td) / "subdir", target_is_directory=True)
            root = EPath(td_path)
            found = sorted(root.walk())
            print(found)
            assert [str(p) for p in found] == [
                str(td_path / "file.txt"),
                str(td_path / "subdir" / "file2.txt"),
                str(td_path / "subdir" / "file3.blob"),
                str(td_path / "symlink" / "file2.txt"),
                str(td_path / "symlink" / "file3.blob"),
            ]
            found = sorted(root.glob("**/*.txt"))
            print(found)
            assert [str(p) for p in found] == [
                str(td_path / "file.txt"),
                str(td_path / "subdir" / "file2.txt"),
                str(td_path / "symlink" / "file2.txt"),
            ]

            found = sorted((root / "symlink").walk())
            print(found)
            assert [str(p) for p in found] == [
                str(td_path / "symlink" / "file2.txt"),
                str(td_path / "symlink" / "file3.blob"),
            ]
            found = sorted(root.glob("symlink/*.txt"))
            print(found)
            assert [str(p) for p in found] == [
                str(td_path / "symlink" / "file2.txt"),
            ]

    def test_s3_path_resolution(self):
        """Test s3 path resolution"""
        rclone_config_path = EPath("/tmp/XDG_CONFIG_HOME/.config/rclone/rclone.conf")
        with rclone_config_path.open("w") as f:
            f.write(
                "\n".join(
                    [
                        "[s3]",
                        "type = s3",
                        "env_auth = false",
                        "access_key_id = dummy",
                        "secret_access_key = dummy",
                        "region = dummy",
                        "endpoint = https://localhost",
                    ]
                )
            )

        orig_xdg_config_home = os.environ.get("XDG_CONFIG_HOME")
        os.environ["XDG_CONFIG_HOME"] = "/tmp/XDG_CONFIG_HOME/.config"
        os.environ["HOME"] = "/tmp/XDG_CONFIG_HOME"
        # Hack to clear the cache of the rclone config for msc to get the "s3" profile
        from multistorageclient.rclone import read_rclone_config

        read_rclone_config.cache_clear()
        try:
            # Test globbing
            p = EPath("msc://s3/tmp/path/subpath.txt")
            assert str(p) == "msc://s3/tmp/path/subpath.txt", str(p)

            p2 = p / ".." / "subpath2.txt"
            assert str(p2) == "msc://s3/tmp/path/subpath2.txt", str(p2)

            p3 = EPath("msc://s3/tmp/path/.././subpath.txt")
            assert str(p3) == "msc://s3/tmp/subpath.txt", str(p3)

            p4 = p3.parent / "../bla/bla/bla/../../../no/../subpath2.txt"
            assert str(p4) == "msc://s3/subpath2.txt", str(p4)

            # Test warning for deprecated rclone protocol
            with self.assertWarns((DeprecationWarning, FutureWarning)) as warning:
                # Test rclone backwards compatibility
                pr = EPath("rclone://s3/tmp/path/.././subpath.txt")
                assert str(pr) == "msc://s3/tmp/subpath.txt", str(pr)
            assert "deprecated" in str(warning.warnings[0].message)

            # Test pickle / unpickle
            p4serialized = pickle.dumps(p4)
            # No secret must be serialized
            assert b"dummy" not in p4serialized
        finally:
            if orig_xdg_config_home is not None:
                os.environ["XDG_CONFIG_HOME"] = orig_xdg_config_home
            else:
                del os.environ["XDG_CONFIG_HOME"]
            rclone_config_path.unlink()

    def test_multi_storage_client(self):
        """Test the Multi-Storage Client integration"""
        # Test path handling
        p = EPath(f"msc://{DEFAULT_PROFILE_NAME}/etc/resolv.conf")
        assert str(p) == "/etc/resolv.conf", str(p)
        assert p.is_file()

        p2 = p / ".." / "hosts"
        assert str(p2) == "/etc/hosts", str(p2)

        # Test glob
        p3 = EPath(f"msc://{DEFAULT_PROFILE_NAME}/etc/")
        assert p3.is_dir()
        for i in p3.glob("*.conf"):
            assert str(i).endswith(".conf")

        # Test open file
        assert p.size() > 0
        with p.open("r") as fp:
            assert len(fp.read()) > 0

        # Test move and delete
        p4 = EPath(f"msc://{DEFAULT_PROFILE_NAME}/tmp/random_file_0001")
        if p4.is_file():
            p4.unlink()
        with p4.open("w") as fp:
            fp.write("*****")
        assert p4.is_file()
        p5 = EPath(f"msc://{DEFAULT_PROFILE_NAME}/tmp/random_file_0002")
        if p5.is_file():
            p5.unlink()
        assert p5.is_file() is False
        p4.move(p5)
        assert p5.is_file()
        assert p4.is_file() is False
        p5.unlink()
        assert p5.is_file() is False

        # Test pickle / unpickle
        p5serialized = pickle.dumps(p5)
        p5unserialized = pickle.loads(p5serialized)
        assert p5unserialized == p5
        assert str(p5unserialized) == str(p5)

    def test_multiprocessing(self):
        """Test EPath in multiprocessing context"""
        p = EPath("/tmp/path/subpath.txt")

        orig_start_method = multiprocessing.get_start_method()
        try:
            multiprocessing.set_start_method("spawn", force=True)

            proc = multiprocessing.Process(target=_multiproc_test_func, args=(p, True))
            proc.start()
            proc.join()
            assert proc.exitcode == 0

            multiprocessing.set_start_method("fork", force=True)

            proc = multiprocessing.Process(target=_multiproc_test_func, args=(p, True))
            proc.start()
            proc.join()
            assert proc.exitcode == 0
        finally:
            multiprocessing.set_start_method(orig_start_method, force=True)

    def test_multiprocessing_msc(self):
        """Test EPath in multiprocessing context"""
        p = EPath(f"msc://{DEFAULT_PROFILE_NAME}/tmp/random_file_0001")
        with p.open("w") as fp:
            fp.write("*****")

        orig_start_method = multiprocessing.get_start_method()
        try:
            multiprocessing.set_start_method("spawn", force=True)

            proc = multiprocessing.Process(target=_multiproc_test_func, args=(p, True))
            proc.start()
            proc.join()
            assert proc.exitcode == 0

            multiprocessing.set_start_method("fork", force=True)

            proc = multiprocessing.Process(target=_multiproc_test_func, args=(p, True))
            proc.start()
            proc.join()
            assert proc.exitcode == 0
        finally:
            multiprocessing.set_start_method(orig_start_method, force=True)
            p.unlink()

    def test_msc_s3(self):
        # Test S3 with MSC
        with setup_s3_emulator(profile_name="s3test_msc"):
            p = EPath("msc://s3test_msc/test/dir/file.txt")
            assert not p.is_file()
            p.write_text("dummy")
            assert p.is_file()
            assert p.size() > 0
            assert p.read_text() == "dummy"
            assert EPath("msc://s3test_msc/test").is_dir()
            assert EPath("msc://s3test_msc/test/dir").is_dir()
            p.unlink()
            assert not p.is_file()
            assert not EPath("msc://s3test_msc/test").is_dir()
            assert not EPath("msc://s3test_msc/test/dir").is_dir()

    def test_msc_s3_dataprep_path_operations(self):
        """EPath operations used by remote webdataset ``prepare`` (glob, rb, meta, sqlite upload, move).

        Mirrors ``tools/prepare.py`` shard discovery, ``WebdatasetPreparator._preprocess_tar``
        binary reads, and ``SqliteIndexWriterAggregator`` uploading ``index.sqlite`` from disk.
        """
        profile = "s3test_msc_dataprep"
        with setup_s3_emulator(profile_name=profile):
            root = EPath(f"msc://{profile}/dataset_root")
            parts = root / "parts"
            (parts / "data-0.tar").write_bytes(b"shard0-bytes")
            (parts / "data-1.tar").write_bytes(b"shard1-bytes")

            found = sorted(root.glob("**/*.tar"))
            assert [p.name for p in found] == ["data-0.tar", "data-1.tar"]

            with (parts / "data-0.tar").open("rb") as f:
                assert f.read(6) == b"shard0"

            meta_dir = root / MAIN_FOLDER_NAME
            info = meta_dir / INFO_JSON_FILENAME
            info.write_text('{"shard_counts": {"parts/data-0.tar": 1}}')
            assert '"shard_counts"' in info.read_text()

            probe_idx = parts / "probe.idx"
            probe_idx_tmp = parts / "probe.idx.tmp"
            with probe_idx_tmp.open("wb") as out:
                out.write(struct.pack("QQ", 0, 512))
            assert probe_idx_tmp.size() == 16
            assert struct.unpack("QQ", probe_idx_tmp.read_bytes()) == (0, 512)

            probe_idx_tmp.move(probe_idx)

            assert probe_idx.size() == 16
            assert struct.unpack("QQ", probe_idx.read_bytes()) == (0, 512)
            probe_idx.unlink()

            with tempfile.NamedTemporaryFile(delete=False) as lf:
                lf.write(b"sqlite-placeholder")
                local_sqlite = lf.name
            try:
                EPath(local_sqlite).copy(meta_dir / INDEX_SQLITE_FILENAME)
                remote_db = meta_dir / INDEX_SQLITE_FILENAME
                assert remote_db.read_bytes() == b"sqlite-placeholder"
                remote_db.unlink()
            finally:
                Path(local_sqlite).unlink(missing_ok=True)

            info.unlink()
            for p in found:
                p.unlink()

    def test_msc_s3_stat_uses_stored_last_modified(self):
        profile = "s3test_msc_timestamps"
        with setup_s3_emulator(profile_name=profile) as state:
            remote_path = EPath(f"msc://{profile}/bucket/data.bin")
            original_mtime = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
            updated_mtime = datetime(2024, 1, 3, 3, 4, 5, tzinfo=timezone.utc)

            state.put_object("bucket", "data.bin", b"first", last_modified=original_mtime)

            first_stat = remote_path.stat()
            second_stat = remote_path.stat()
            assert int(first_stat.last_modified.timestamp()) == int(original_mtime.timestamp())
            assert second_stat.last_modified == first_stat.last_modified

            state.put_object("bucket", "data.bin", b"second", last_modified=updated_mtime)

            updated_stat = remote_path.stat()
            assert int(updated_stat.last_modified.timestamp()) == int(updated_mtime.timestamp())
            assert updated_stat.content_length == len(b"second")

    def test_dss_path_requires_version(self):
        with self.assertRaisesRegex(
            AssertionError,
            "DSS paths must include a dataset version separated by '@'",
        ):
            EPath("dss://charts1234")

    def test_recipe_dss_path_parsing_str(self):
        """Parse a Recipe config and ensure DSS URLs stringify correctly as EPath."""

        # Ensure DSS paths are supported even when tests are run without NVDATASET_CACHE_DIR set
        # at process start (EPath reads it at import time).
        import megatron.energon.epathlib.epath as epath_mod
        from megatron.energon.recipe.loader import load_dataset

        yaml_text = "\n".join(
            [
                "__module__: megatron.energon",
                "__class__: Recipe",
                "splits:",
                "  train:",
                "    blend:",
                "      - path: dss://charts1234_zh@v0",
                "        weight: 1",
                "        aux:",
                "          media_source: filesystem+dss://charts1234@v0",
            ]
        )

        orig_env_cache_dir = os.environ.get("NVDATASET_CACHE_DIR")
        orig_mod_cache_dir = epath_mod.NVDATASET_CACHE_DIR

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_dir = td_path / "nvds_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)

            # Create dummy DSS datasets in the cache dir so that `load_dataset()` can run
            # post-initialization without hitting missing-path errors.
            #
            # - charts1234_zh/v0: minimal "webdataset" marker (presence of .nv-meta/.info.json)
            # - charts1234/v0: folder with images (aux media source)
            webdataset_root = cache_dir / "charts1234_zh" / "v0"
            (webdataset_root / MAIN_FOLDER_NAME).mkdir(parents=True, exist_ok=True)
            (webdataset_root / MAIN_FOLDER_NAME / INFO_JSON_FILENAME).write_text(
                "{}", encoding="utf-8"
            )

            media_root = cache_dir / "charts1234" / "v0"
            (media_root / "images").mkdir(parents=True, exist_ok=True)
            (media_root / "images" / "000.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (media_root / "images" / "001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (media_root / MAIN_FOLDER_NAME).mkdir(parents=True, exist_ok=True)
            (media_root / MAIN_FOLDER_NAME / INDEX_SQLITE_FILENAME).write_text(
                "{}", encoding="utf-8"
            )

            recipe_yaml_path = td_path / "recipe_dss.yaml"
            recipe_yaml_path.write_text(yaml_text, encoding="utf-8")

            try:
                os.environ["NVDATASET_CACHE_DIR"] = str(cache_dir)
                epath_mod.NVDATASET_CACHE_DIR = EPath(cache_dir)

                recipe_path = EPath(recipe_yaml_path)
                recipe = load_dataset(recipe_path)

                train = recipe.splits["train"]
                from megatron.energon.recipe.recipe import AuxFilesystemReference

                assert isinstance(train.blend[0].path, EPath)
                ds0 = train.blend[0].path

                assert train.blend[0].aux is not None
                aux_ref0 = train.blend[0].aux["media_source"]
                assert isinstance(aux_ref0, AuxFilesystemReference)
                assert isinstance(aux_ref0.fs_path, EPath)
                aux0 = aux_ref0.fs_path

                for p in (ds0, aux0):
                    print(f"Dataset: {str(p)}, url: {p.url}")

                assert ds0.url == "dss://charts1234_zh@v0"
                assert aux0.url == "dss://charts1234@v0"
                assert ds0.local_path() == cache_dir / "charts1234_zh" / "v0"
                assert aux0.local_path() == cache_dir / "charts1234" / "v0"
            finally:
                if orig_env_cache_dir is None:
                    os.environ.pop("NVDATASET_CACHE_DIR", None)
                else:
                    os.environ["NVDATASET_CACHE_DIR"] = orig_env_cache_dir
                epath_mod.NVDATASET_CACHE_DIR = orig_mod_cache_dir


class TestEPathMappedArray(unittest.TestCase):
    def test_backends_open_once_with_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.idx"
            path.write_bytes(b"header!!" + np.asarray([10, 20, 30], dtype=np.int32).tobytes())
            client = EPath(path).fs
            original_open = client.open
            streams = []

            def tracked_open(*args, **kwargs):
                stream = original_open(*args, **kwargs)
                streams.append(stream)
                return stream

            for backend in (EPathReadMappedArray, EPathNumpyMappedArray):
                for shape in (None, 2):
                    with self.subTest(backend=backend.__name__, shape=shape):
                        streams.clear()
                        with (
                            patch.object(client, "open", tracked_open),
                            patch.object(
                                EPath, "size", side_effect=AssertionError("Path size queried")
                            ),
                            patch.object(
                                EPath,
                                "is_file",
                                side_effect=AssertionError("Path metadata queried"),
                            ),
                            patch.object(
                                EPath,
                                "local_path",
                                side_effect=AssertionError("Path reopened for mmap"),
                            ),
                        ):
                            values = backend(EPath(path), dtype=np.int32, shape=shape, offset=8)
                            expected = [10, 20, 30] if shape is None else [10, 20]
                            self.assertEqual(len(streams), 1)
                            self.assertFalse(streams[0].closed)
                            with values:
                                self.assertEqual(values.shape, (len(expected),))
                                self.assertEqual(values[:].tolist(), expected)
                                self.assertEqual(values[::-1].tolist(), expected[::-1])
                                self.assertEqual(len(streams), 1)
                            self.assertTrue(streams[0].closed)
                            with values:
                                self.assertEqual(int(values[-1]), expected[-1])
                                self.assertEqual(len(streams), 2)
                            self.assertTrue(streams[1].closed)

    def test_mapping_borrows_an_existing_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = EPath(Path(tmp) / "values.idx")
            data = np.asarray([10, 20, 30], dtype=np.int32).tobytes()
            path.write_bytes(data)
            with (
                patch.object(path.fs, "open", wraps=path.fs.open) as opened,
                path.open_reader() as reader,
            ):
                for use_mmap in (True, False):
                    with self.subTest(use_mmap=use_mmap):
                        with map_epath(reader, dtype=np.int32, use_mmap=use_mmap) as values:
                            self.assertEqual(values[:].tolist(), [10, 20, 30])
                        self.assertFalse(reader.closed)
                        self.assertEqual(reader.read_at(0, len(data)), data)
                opened.assert_called_once()

    def test_positional_mapping_reads_datetime_and_timedelta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = EPath(Path(tmp) / "values.idx")
            for dtype in ("datetime64[D]", "timedelta64[D]"):
                with self.subTest(dtype=dtype):
                    expected = np.arange(4).astype(dtype)
                    path.write_bytes(expected.tobytes())
                    with path.map(dtype=dtype, use_mmap=False) as values:
                        self.assertEqual(values[1], expected[1])
                        self.assertEqual(values[1].dtype, expected.dtype)
                        np.testing.assert_array_equal(values[::-2], expected[::-2])

    def test_local_mmap_context_manager(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.idx"
            np.asarray([1, 3, 5], dtype=np.uint64).tofile(path)

            with EPath(path).map(dtype=np.uint64) as values:
                assert len(values) == 3
                assert int(values[1]) == 3
                assert isinstance(values, EPathNumpyMappedArray)
                assert values._memmap is not None
            assert values._memmap is None

    def test_file_reader_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.idx"
            expected = np.asarray([2, 4, 6, 8], dtype=np.uint64)
            expected.tofile(path)

            values = EPath(path).map(dtype=np.uint64, use_mmap=False)
            assert int(values[2]) == 6
            assert values[1:3].tolist() == [4, 6]
            for test_slice in (
                slice(None, None, -1),
                slice(3, 0, -2),
                slice(None, None, -2),
                slice(1, 3, -1),
                slice(0, 4, 2),
            ):
                assert values[test_slice].tolist() == expected[test_slice].tolist()
            assert isinstance(values, EPathReadMappedArray)
            assert values._file is not None
            values.close()
            assert values._file is None
            assert int(values[0]) == 2
            values.close()

    def test_backends_use_opened_file_after_path_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.idx"
            client = EPath(path).fs
            original_open = client.open

            def replace_after_open(*args, **kwargs):
                stream = original_open(*args, **kwargs)
                replacement = path.with_suffix(".new")
                np.asarray([99], dtype=np.int32).tofile(replacement)
                os.replace(replacement, path)
                return stream

            for use_mmap in (False, True):
                with self.subTest(use_mmap=use_mmap):
                    np.asarray([10, 20, 30], dtype=np.int32).tofile(path)
                    with patch.object(client, "open", replace_after_open):
                        with EPath(path).map(dtype=np.int32, use_mmap=use_mmap) as values:
                            self.assertEqual(len(values), 3)
                            self.assertEqual(values[:].tolist(), [10, 20, 30])

    def test_numpy_mapping_failure_closes_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = EPath(Path(tmp) / "values.idx")
            path.write_bytes(np.asarray([10, 20], dtype=np.int32).tobytes())
            with path.open("rb") as stream:
                with (
                    patch.object(path.fs, "open", return_value=stream),
                    patch("numpy.memmap", side_effect=OSError("mapping failed")),
                ):
                    with self.assertRaisesRegex(OSError, "mapping failed"):
                        path.map(dtype=np.int32)
                self.assertTrue(stream.closed)

    def test_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.idx"
            path.write_bytes(b"header!!" + np.asarray([10, 20], dtype=np.int32).tobytes())

            with EPath(path).map(dtype=np.int32, shape=2, offset=8) as values:
                assert values[:].tolist() == [10, 20]


def _multiproc_test_func(p: EPath, test_function: bool):
    """Helper function for multiprocessing test"""
    print(f"str: {str(p)}")
    if test_function:
        print(f"is_file: {p.is_file()}")


if __name__ == "__main__":
    unittest.main()
