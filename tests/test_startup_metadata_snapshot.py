# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from megatron.energon import WorkerConfig, get_savable_loader, get_train_dataset
from megatron.energon.epathlib import EPath
from megatron.energon.epathlib.metadata_snapshot import (
    MetadataSnapshot,
    use_metadata_snapshot,
)
from megatron.energon.flavors.jsonl.ijsonl import IJsonlIndexReader
from tests import test_jsonl_dataset


def read_metadata(path: EPath) -> bytes:
    with path.open_metadata() as stream:
        return stream.read()


class SnapshotTest(unittest.TestCase):
    def test_creation_performs_normal_io_and_reading_reuses_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "recipe.yaml"
            metadata.write_text("dataset: test\n")
            path = EPath(metadata)
            missing = EPath(root / "absent.yaml")
            samples = root / "samples.jsonl"
            test_jsonl_dataset.TestJsonlDataset.create_text_test_dataset(
                samples, range(4), range(4)
            )
            samples_path = EPath(samples)
            stale = root / "stale.jsonl"
            test_jsonl_dataset.TestJsonlDataset.create_text_test_dataset(stale, range(1), range(1))
            with stale.open("ab") as stream:
                stream.write(b"\n")
            stale_path = EPath(stale)
            unindexed_path = EPath(root / "unindexed.jsonl")
            package = root / "metadata.snapshot"

            def query_metadata():
                for _ in range(2):
                    self.assertTrue(path.is_file())
                    self.assertFalse(missing.is_file())
                    self.assertEqual(path.size(), metadata.stat().st_size)
                    self.assertEqual(read_metadata(path).decode(), "dataset: test\n")
                    self.assertTrue(IJsonlIndexReader.is_current(samples_path))
                    self.assertFalse(IJsonlIndexReader.is_current(stale_path))
                    self.assertFalse(IJsonlIndexReader.is_current(unindexed_path))
                    self.assertEqual(IJsonlIndexReader.count_samples(samples_path), 4)

            with (
                patch.object(path.fs, "open", wraps=path.fs.open) as opened,
                patch.object(path.fs, "is_file", wraps=path.fs.is_file) as checked,
                patch.object(path.fs, "info", wraps=path.fs.info) as info,
            ):
                query_metadata()
                normal_calls = (opened.call_count, checked.call_count, info.call_count)
                self.assertTrue(all(count > 0 for count in normal_calls))
                for operation in (opened, checked, info):
                    operation.reset_mock()
                with use_metadata_snapshot(package, create=True):
                    query_metadata()
                self.assertEqual(
                    (opened.call_count, checked.call_count, info.call_count), normal_calls
                )
                for operation in (opened, checked, info):
                    operation.reset_mock()
                with (
                    use_metadata_snapshot(package),
                    patch.object(EPath, "open_reader", side_effect=AssertionError("index open")),
                ):
                    query_metadata()
                self.assertEqual(
                    (opened.call_count, checked.call_count, info.call_count), (0, 0, 0)
                )

    def test_public_loader_order_and_resume_with_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "samples.jsonl"
            test_jsonl_dataset.TestJsonlDataset.create_text_test_dataset(
                source, range(64), range(64)
            )
            for num_workers, rank in ((0, 0), (0, 1), (2, 0), (2, 1)):
                with self.subTest(num_workers=num_workers, rank=rank):
                    worker = WorkerConfig(rank=rank, world_size=2, num_workers=num_workers)

                    def dataset():
                        return get_train_dataset(
                            source,
                            worker_config=worker,
                            batch_size=None,
                            shuffle_buffer_size=None,
                            max_samples_per_sequence=None,
                            task_encoder=test_jsonl_dataset.SimpleCookingTaskEncoder(),
                        )

                    package = root / "metadata.snapshot"
                    original = dataset()
                    with use_metadata_snapshot(package, create=True):
                        captured = dataset()
                    with use_metadata_snapshot(package):
                        replayed = dataset()
                    with get_savable_loader(original) as baseline:
                        iterator = iter(baseline)
                        expected = [
                            (sample.idx, sample.text)
                            for sample in (next(iterator) for _ in range(16))
                        ]
                    with get_savable_loader(captured) as loader:
                        iterator = iter(loader)
                        self.assertEqual(
                            [
                                (sample.idx, sample.text)
                                for sample in (next(iterator) for _ in range(16))
                            ],
                            expected,
                        )
                    with get_savable_loader(replayed) as loader:
                        iterator = iter(loader)
                        prefix = [
                            (sample.idx, sample.text)
                            for sample in (next(iterator) for _ in range(5))
                        ]
                        state = loader.save_state_rank()
                        self.assertEqual(prefix, expected[:5])
                    with use_metadata_snapshot(package, create=False):
                        restored = dataset()
                    with get_savable_loader(restored) as loader:
                        loader.restore_state_rank(state)
                        iterator = iter(loader)
                        suffix = [
                            (sample.idx, sample.text)
                            for sample in (next(iterator) for _ in range(11))
                        ]
                        self.assertEqual(suffix, expected[5:])

    def test_capture_replay_without_storage_calls_and_scope_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recipe.yaml"
            source.write_text("dataset: αβ\n")
            path = EPath(source)
            missing = EPath(root / "absent.yaml")
            samples = root / "samples.jsonl"
            test_jsonl_dataset.TestJsonlDataset.create_text_test_dataset(
                samples, range(4), range(4)
            )
            samples_path = EPath(samples)
            index_path = samples_path.with_suffix(".idx", replace=False)
            package = root / "metadata.snapshot"
            with self.assertLogs(
                "megatron.energon.epathlib.metadata_snapshot", level="INFO"
            ) as creation_log:
                with use_metadata_snapshot(package, create=True):
                    self.assertTrue(path.is_file())
                    self.assertFalse(missing.is_file())
                    expected_size = path.size()
                    self.assertEqual(read_metadata(path).decode(), source.read_text())
                    self.assertTrue(IJsonlIndexReader.is_current(samples_path))
                    self.assertEqual(IJsonlIndexReader.count_samples(samples_path), 4)
            self.assertEqual(len(creation_log.records), 1)
            message = creation_log.records[0].getMessage()
            self.assertIn(str(package), message)
            with (
                self.assertNoLogs("megatron.energon.epathlib.metadata_snapshot", level="INFO"),
                use_metadata_snapshot(package),
            ):
                with (
                    patch.object(
                        type(path.fs),
                        "open",
                        side_effect=AssertionError("storage open"),
                    ),
                    patch.object(
                        type(path.fs),
                        "info",
                        side_effect=AssertionError("storage info"),
                    ),
                    patch.object(
                        type(path.fs),
                        "is_file",
                        side_effect=AssertionError("storage is_file"),
                    ),
                ):
                    self.assertTrue(path.is_file())
                    self.assertFalse(missing.is_file())
                    self.assertEqual(path.size(), expected_size)
                    self.assertEqual(read_metadata(path), source.read_bytes())
                    self.assertTrue(IJsonlIndexReader.is_current(samples_path))
                    self.assertEqual(index_path.size(), (root / "samples.jsonl.idx").stat().st_size)
            source.write_text("new dataset revision\n")
            self.assertEqual(read_metadata(path).decode(), "new dataset revision\n")

    def test_invalid_or_missing_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "metadata.snapshot"
            with self.assertRaises(FileNotFoundError):
                with use_metadata_snapshot(package):
                    self.fail("Reading a missing snapshot must not create it")
            with use_metadata_snapshot(str(package), create=True):
                pass
            with use_metadata_snapshot(str(package)):
                pass
            with use_metadata_snapshot(package) as snapshot:
                for create in (False, True):
                    with self.assertRaises(TypeError):
                        with use_metadata_snapshot(snapshot, create=create):
                            self.fail("Both modes require a path before construction starts")
            package.write_bytes(b"not a snapshot file")
            with self.assertRaisesRegex(ValueError, "Invalid metadata snapshot footer"):
                with use_metadata_snapshot(package):
                    self.fail("Reading requires a valid snapshot footer")

    def test_failed_creation_preserves_snapshot_and_nested_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recipe.yaml"
            source.write_text("old revision")
            path = EPath(source)
            package = root / "metadata.snapshot"
            with use_metadata_snapshot(package, create=True):
                self.assertEqual(read_metadata(path).decode(), "old revision")
                self.assertFalse(package.exists())
            original_package = package.read_bytes()
            source.write_text("new revision")
            with use_metadata_snapshot(package):
                for target in (package, root / "new.snapshot"):
                    with (
                        self.assertNoLogs(
                            "megatron.energon.epathlib.metadata_snapshot", level="INFO"
                        ),
                        self.assertRaisesRegex(RuntimeError, "construction failed"),
                    ):
                        with use_metadata_snapshot(target, create=True):
                            self.assertEqual(read_metadata(path).decode(), "new revision")
                            raise RuntimeError("construction failed")
                    self.assertEqual(read_metadata(path).decode(), "old revision")
            self.assertEqual(package.read_bytes(), original_package)
            self.assertFalse((root / "new.snapshot").exists())
            with (
                patch.object(Path, "replace", side_effect=OSError("publication failed")),
                self.assertNoLogs("megatron.energon.epathlib.metadata_snapshot", level="INFO"),
                self.assertRaisesRegex(OSError, "publication failed"),
            ):
                with use_metadata_snapshot(package, create=True):
                    read_metadata(path).decode()
            self.assertEqual(package.read_bytes(), original_package)
            self.assertFalse((root / "metadata.snapshot.tmp").exists())
            with (
                self.assertNoLogs("megatron.energon.epathlib.metadata_snapshot", level="INFO"),
                self.assertRaises(FileNotFoundError),
            ):
                with use_metadata_snapshot(
                    root / "missing-parent" / "metadata.snapshot", create=True
                ):
                    read_metadata(path).decode()
            self.assertEqual(read_metadata(path).decode(), "new revision")
            with use_metadata_snapshot(package):
                with use_metadata_snapshot(package, create=True):
                    self.assertEqual(read_metadata(path).decode(), "new revision")
                self.assertEqual(read_metadata(path).decode(), "old revision")
            with use_metadata_snapshot(package):
                self.assertEqual(read_metadata(path).decode(), "new revision")
            self.assertEqual(
                sorted(p.name for p in root.iterdir()), ["metadata.snapshot", "recipe.yaml"]
            )

    def test_uncaptured_reads_remain_live_and_capture_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "recipe.conf"
            media = root / "sample.json"
            index = root / "shard.idx"
            unseen = root / "unseen.yaml"
            metadata.write_text("first revision")
            media.write_bytes(b"first media")
            index.write_bytes(b"first index")
            unseen.write_text("not captured")
            package = root / "metadata.snapshot"
            with (
                patch(
                    "megatron.energon.epathlib.metadata_snapshot._MAX_CONTENT_BYTES",
                    len(metadata.read_bytes()),
                ),
                use_metadata_snapshot(package, create=True, max_file_bytes=14),
            ):
                # Repeated reads replace an entry; they do not consume extra package space.
                read_metadata(EPath(metadata))
                # Capture a complete file even when the caller only reads a part.
                with EPath(metadata).open_metadata() as stream:
                    stream.seek(6)
                    self.assertEqual(stream.read(4), b"revi")
                with EPath(media).open("rb") as stream:
                    self.assertEqual(stream.read(), b"first media")
                self.assertEqual(EPath(index).read_bytes(), b"first index")
            original_package = package.read_bytes()
            media.write_bytes(b"second media")
            metadata.write_bytes(b"live metadata")
            index.write_bytes(b"second index")
            with use_metadata_snapshot(package) as snapshot:
                self.assertEqual(set(snapshot.contents), {str(EPath(metadata))})
                with EPath(media).open("rb") as stream:
                    self.assertEqual(stream.read(), b"second media")
                self.assertEqual(EPath(metadata).read_bytes(), b"live metadata")
                with (
                    EPath(metadata).open_metadata() as first,
                    EPath(metadata).open_metadata() as second,
                ):
                    first.seek(6)
                    self.assertEqual(first.read(4), b"revi")
                    self.assertEqual(second.read(), b"first revision")
                self.assertEqual(EPath(index).read_bytes(), b"second index")
                self.assertEqual(read_metadata(EPath(unseen)), b"not captured")
                self.assertTrue(EPath(root).is_dir())
            self.assertEqual(package.read_bytes(), original_package)
            with self.assertRaisesRegex(ValueError, "max_file_bytes=4"):
                with use_metadata_snapshot(package, create=True, max_file_bytes=4):
                    read_metadata(EPath(metadata))
            self.assertEqual(package.read_bytes(), original_package)
            with patch("megatron.energon.epathlib.metadata_snapshot._MAX_CONTENT_BYTES", 4):
                with self.assertRaisesRegex(ValueError, "exceeded"):
                    with use_metadata_snapshot(package, create=True):
                        read_metadata(EPath(metadata))
            self.assertEqual(package.read_bytes(), original_package)

    def test_snapshot_opens_only_the_requested_payload_range(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = EPath(root / "first.conf")
            second = EPath(root / "second.conf")
            first.write_bytes(b"a" * (128 * 1024) + b"END")
            second.write_bytes(b"next")
            package = root / "metadata.snapshot"
            with use_metadata_snapshot(package, create=True):
                for path in (first, second):
                    with path.open_metadata() as stream:
                        self.assertTrue(stream.read(1))

            with io.BytesIO(package.read_bytes()) as blob:
                reads = []

                def track_read(size=-1):
                    reads.append((blob.tell(), size))
                    return io.BytesIO.read(blob, size)

                with patch.object(blob, "read", side_effect=track_read):
                    snapshot = MetadataSnapshot.load(blob)
                _, length = snapshot.contents[str(first)]
                index_offset = max(start + size for start, size in snapshot.contents.values())
                footer_offset = len(blob.getvalue()) - 16
                self.assertEqual(
                    reads, [(footer_offset, 16), (index_offset, footer_offset - index_offset)]
                )
                with (
                    snapshot.open(str(first)) as left,
                    snapshot.open(str(second)) as right,
                    patch.object(blob, "readinto", wraps=blob.readinto) as readinto,
                ):
                    left.seek(-3, io.SEEK_END)
                    self.assertEqual(left.tell(), length - 3)
                    self.assertEqual(left.read(8), b"END")
                    self.assertEqual(left.read(1), b"")
                    self.assertEqual(right.read(1), b"n")
                    self.assertEqual(right.read(), b"ext")
                    self.assertEqual(
                        [len(call.args[0]) for call in readinto.call_args_list], [3, 4]
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
