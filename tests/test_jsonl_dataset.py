# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""This module defines tests for recipes."""

import gc
import json
import logging
import os
import random
import sys
import tempfile
import unittest
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterable
from unittest.mock import patch

import torch
import webdataset as wds
from click.testing import CliRunner

from megatron.energon import (
    Cooker,
    CrudeSample,
    DefaultCrudeJsonlShardListDatasetFactory,
    DefaultTaskEncoder,
    Sample,
    WorkerConfig,
    basic_sample_keys,
    edataclass,
    get_loader,
    get_savable_loader,
    get_train_dataset,
    stateless,
)
from megatron.energon.epathlib import EPath, EPathReader
from megatron.energon.epathlib.metadata_snapshot import use_metadata_snapshot
from megatron.energon.flavors.common.manifest.types import ManifestSplits as WebdatasetSplits
from megatron.energon.flavors.dataset_type import EnergonDatasetType, get_dataset_type
from megatron.energon.flavors.jsonl.jsonl_prepare import JsonlPreparator
from megatron.energon.tools.prepare import command as prepare_command
from tests.epath_s3_emulator import setup_s3_emulator

# Speed up tests significantly by reducing the torch status check interval for broken worker shutdown
try:
    torch.utils.data._utils.worker.MP_STATUS_CHECK_INTERVAL = 0.1
    torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 0.1
except AttributeError:
    pass


@edataclass
class TextSample(Sample):
    idx: int
    text: str


@stateless()
def cook_text(sample: CrudeSample) -> TextSample:
    return TextSample(
        **basic_sample_keys(sample), idx=sample["json"]["idx"], text=sample["json"]["txt"]
    )


class SimpleCookingTaskEncoder(DefaultTaskEncoder):
    cookers = [Cooker(cook=cook_text)]


@stateless()
def cook_key(sample: CrudeSample) -> TextSample:
    # The json part is filtered out, so it must not be loaded
    assert "json" not in sample
    return TextSample(**basic_sample_keys(sample), idx=-1, text=sample["__key__"])


def no_part_filter(part: str) -> bool:
    return False


class PartFilterCookingTaskEncoder(DefaultTaskEncoder):
    cookers = [Cooker(cook=cook_key, part_filter=no_part_filter)]


class TestJsonlDataset(unittest.TestCase):
    # Set up the test fixture
    def setUp(self):
        random.seed(42)

        logging.basicConfig(stream=sys.stderr, level=logging.INFO)
        warnings.simplefilter("ignore", ResourceWarning)

        # Create a temporary directory
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_dir.name)
        # self.dataset_path = Path("./test_dataset")

        self.dataset_path.mkdir(exist_ok=True, parents=True)

        # Create a small dummy datasets
        self.create_text_test_dataset(self.dataset_path / "ds1.jsonl", range(55), range(55))
        self.create_text_test_dataset(
            self.dataset_path / "ds2.jsonl", range(100, 155), range(100, 155)
        )
        self.create_text_test_dataset(self.dataset_path / "ds3.jsonl", range(200, 255), range(55))

        self.mds_all_path = self.dataset_path / "recipe_all.yaml"
        with open(self.mds_all_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend:",
                        "      - path: ds1.jsonl",
                        "        tags:",
                        "          ds: ds1",
                        "      - path: ds2.jsonl",
                        "        tags:",
                        "          ds: ds2",
                        "      - path: ds3.jsonl",
                        "        tags:",
                        "          ds: ds3",
                    ]
                )
            )

    def tearDown(self):
        # Remove all temporary files
        gc.collect()
        self.temp_dir.cleanup()

    @staticmethod
    def create_text_test_dataset(
        path: Path,
        txt_range: Iterable[int],
        key_range: Iterable[int],
        prefix: str = "",
        *,
        prepare: bool = True,
    ):
        """Creates a small dummy test dataset for testing purposes."""

        # Write jsonl file
        with open(path, "w") as wf:
            for key, txt in zip(key_range, txt_range):
                # Write JSON entries to the file, one per line.
                wf.write(json.dumps({"idx": key, "txt": f"{prefix}{txt}"}) + "\n")

        if prepare:
            from megatron.energon.flavors import CrudeJsonlDatasetFactory

            CrudeJsonlDatasetFactory.prepare_dataset(path)

    def prepare_jsonl_shard_dir(self, shard_dir: Path, split_ratio: str = "1,0,0"):
        runner = CliRunner()
        result = runner.invoke(
            prepare_command,
            [str(shard_dir), "--split-ratio", split_ratio, "--non-interactive", "--no-progress"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.stdout
        assert "Done" in result.stdout, result.stdout
        return result

    def test_dataset(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Train mode dataset
        train_dataset = get_train_dataset(
            self.dataset_path / "ds1.jsonl",
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
        )
        print(len(train_dataset))
        assert len(train_dataset) == 55, f"Expected 55 samples, got {len(train_dataset)}"

        train_loader1 = get_loader(train_dataset)

        train_order1 = [
            text for idx, data in zip(range(55 * 10), train_loader1) for text in data.text
        ]
        print(train_order1[:10])
        print(Counter(train_order1))
        assert len(Counter(train_order1)) == 55
        assert all(v == 10 for v in Counter(train_order1).values())

        # The cooker part filter omits the json part from the returned sample.
        filtered_loader = get_loader(
            get_train_dataset(
                self.dataset_path / "ds1.jsonl",
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=PartFilterCookingTaskEncoder(),
            )
        )
        filtered_keys = [key for _, data in zip(range(55), filtered_loader) for key in data.text]
        assert len(set(filtered_keys)) == 55

    @unittest.skipUnless(
        hasattr(os, "fork") and (hasattr(os, "pread") or hasattr(os, "preadv")),
        "requires fork and positional reads",
    )
    def test_forked_loader_inherits_local_jsonl_handles(self):
        parent_pid = os.getpid()
        parent_streams = []
        open_stream = EPathReader._open_stream

        def open_in_parent(reader):
            self.assertEqual(os.getpid(), parent_pid, "worker reopened a POSIX handle")
            stream = open_stream(reader)
            parent_streams.append(stream)
            return stream

        with patch.object(EPathReader, "_open_stream", open_in_parent):
            dataset = get_train_dataset(
                self.dataset_path / "ds1.jsonl",
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=2),
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=10,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            retained = [stream for stream in parent_streams if not stream.closed]
            self.assertEqual(len(retained), 2)
            with get_savable_loader(dataset, pin_memory=False) as loader:
                self.assertEqual(
                    sorted(index for batch in loader for index in batch.idx), list(range(55))
                )
                self.assertTrue(all(not stream.closed for stream in retained))
            self.assertTrue(all(stream.closed for stream in retained))

    def test_thread_loader_shares_jsonl_payload_and_reopens_after_close(self):
        path = self.dataset_path / "ds1.jsonl"
        payload_streams = []
        open_stream = EPathReader._open_stream

        def track_payload(reader):
            stream = open_stream(reader)
            if reader._path == EPath(path):
                payload_streams.append(stream)
            return stream

        with patch.object(EPathReader, "_open_stream", track_payload):
            dataset = get_train_dataset(
                path,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=2),
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=10,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            for expected_opens in (1, 2):
                with get_savable_loader(dataset, pin_memory=False, worker_type="thread") as loader:
                    self.assertEqual(
                        sorted(index for batch in loader for index in batch.idx), list(range(55))
                    )
                    self.assertEqual(len(payload_streams), expected_opens)
                    self.assertFalse(payload_streams[-1].closed)
                self.assertTrue(all(stream.closed for stream in payload_streams))

    def test_recipe_all(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
            seed_offset=42,
        )

        # Train mode dataset
        train_dataset = get_train_dataset(
            self.mds_all_path,
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
        )
        print(len(train_dataset))
        assert len(train_dataset) == 55 * 3, f"Expected 55 * 3 samples, got {len(train_dataset)}"

        train_loader1 = get_loader(train_dataset)

        train_order1 = [
            text for idx, data in zip(range(55 * 10), train_loader1) for text in data.text
        ]
        print(train_order1[:10])
        print(Counter(train_order1))
        assert len(Counter(train_order1)) == 55 * 3
        assert all(2 <= v <= 5 for v in Counter(train_order1).values())

    def test_recipe_multirank(self):
        torch.manual_seed(42)

        sample_counts = Counter()
        expected_lens = [19, 19, 17]

        for cur_rank in range(3):
            worker_config = WorkerConfig(
                rank=cur_rank,
                world_size=3,
                num_workers=5,
                seed_offset=42,
            )

            # Train mode dataset
            train_dataset = get_train_dataset(
                self.dataset_path / "ds1.jsonl",
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            print(len(train_dataset))
            assert len(train_dataset) == expected_lens[cur_rank], (
                f"Expected {expected_lens[cur_rank]} samples, got {len(train_dataset)}"
            )

            train_loader1 = get_loader(train_dataset)

            for data in train_loader1:
                sample_counts[int(data.text[0])] += 1

        for i in range(55):
            assert sample_counts[i] == 1, (
                f"Sample {i} should have been seen exactly once, but was seen {sample_counts[i]} times."
            )

    def test_s3(self):
        # Create a dataset configuration
        mixed_recipe_path = self.dataset_path / "recipe_mixed.yaml"
        with open(mixed_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    path: msc://s3test_jsonl_dataset/test/dataset/recipe_all.yaml",
                    ]
                )
            )

        with setup_s3_emulator(profile_name="s3test_jsonl_dataset") as emu:
            # Upload the dataset to the S3 emulator
            # EPath(self.dataset_path).copy(EPath("msc://s3/test/dataset"))
            emu.add_file(self.dataset_path, "test/dataset")

            train_dataset = get_loader(
                get_train_dataset(
                    mixed_recipe_path,
                    worker_config=WorkerConfig(
                        rank=0,
                        world_size=1,
                        num_workers=2,
                    ),
                    batch_size=1,
                    shuffle_buffer_size=10,
                    max_samples_per_sequence=None,
                    task_encoder=SimpleCookingTaskEncoder(),
                ),
                epochize=55 * 10,
            )

            parent_pid = os.getpid()
            open_stream = EPathReader._open_stream

            def open_in_worker(reader):
                self.assertNotEqual(os.getpid(), parent_pid, "remote stream opened before fork")
                return open_stream(reader)

            with patch.object(EPathReader, "_open_stream", open_in_worker), train_dataset:
                data = list(enumerate(train_dataset))
            assert len(data) == 55 * 10, len(data)
            cnt = Counter(t for _, entry in data for t in entry.text)
            assert len(cnt) == 55 * 3
            assert all(2 <= v <= 5 for v in cnt.values())

    def test_preview_skips_blank_jsonl_lines(self):
        path = self.dataset_path / "preview.jsonl"
        records = [b' {"idx": 0}\r\n', b'{"idx": 1}']
        path.write_bytes(b"\n" + records[0] + b" \t\r\n" + records[1])

        self.assertEqual(
            list(JsonlPreparator.iter_dataset_content(EPath(path))),
            [{"json": record} for record in records],
        )

    def test_prepare(self):
        print("Creating new dataset")
        with open(self.dataset_path / "ds_prep.jsonl", "w") as f:
            for i in range(10):
                f.write(json.dumps({"idx": i, "txt": f"{i}"}) + "\n\n")

        runner = CliRunner()
        result = runner.invoke(
            prepare_command,
            [str(self.dataset_path / "ds_prep.jsonl")],
            catch_exceptions=False,
        )
        print(result.stdout)
        assert result.exit_code == 0, "Prepare failed, see output"
        assert "Done" in result.stdout, "Prepare failed, see output"
        assert "Found 10 samples" in result.stdout, "Prepare failed, see output"
        assert (self.dataset_path / "ds_prep.jsonl.idx").exists()

        torch.manual_seed(42)

        # Train mode dataset
        train_loader = get_loader(
            get_train_dataset(
                self.dataset_path / "ds_prep.jsonl",
                worker_config=WorkerConfig(
                    rank=0,
                    world_size=1,
                    num_workers=0,
                    seed_offset=42,
                ),
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
            )
        )
        assert len(train_loader) == 10, f"Expected 10 samples, got {len(train_loader)}"

        train_order1 = [text for _, data in zip(range(50), train_loader) for text in data.text]
        print(train_order1[:10])
        print(Counter(train_order1))
        assert len(Counter(train_order1)) == 10
        assert all(v == 5 for v in Counter(train_order1).values())

    def test_prepared_jsonl_shard_directory(self):
        shard_dir = self.dataset_path / "jsonl_shards"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 3), range(0, 3), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(3, 7), range(3, 7), prepare=False
        )

        self.prepare_jsonl_shard_dir(shard_dir)
        assert (shard_dir / ".nv-meta" / ".info.json").exists()
        with open(shard_dir / ".nv-meta" / ".info.json") as f:
            assert "dataset_type" not in json.load(f)
        assert get_dataset_type(EPath(shard_dir)) == EnergonDatasetType.MANIFEST_DATASET
        assert (shard_dir / ".nv-meta" / "split.yaml").exists()
        assert (shard_dir / ".nv-meta" / "dataset.yaml").exists()
        assert (shard_dir / "shard_0.jsonl.idx").exists()
        assert (shard_dir / "shard_1.jsonl.idx").exists()

        dataset = get_train_dataset(
            shard_dir,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42),
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        assert len(dataset) == 7
        samples = list(get_loader(dataset))
        assert sorted(idx for batch in samples for idx in batch.idx) == list(range(7))
        assert sorted(text for batch in samples for text in batch.text) == [
            str(i) for i in range(7)
        ]

    def test_snapshot_replays_missing_yaml_split_without_storage_io(self):
        shard_dir = self.dataset_path / "jsonl_snapshot"
        shard_dir.mkdir()
        self.create_text_test_dataset(shard_dir / "shard.jsonl", range(3), range(3), prepare=False)
        self.prepare_jsonl_shard_dir(shard_dir)
        meta_dir = shard_dir / ".nv-meta"
        (meta_dir / "split.yaml").unlink()
        (meta_dir / "split.json").write_text(
            json.dumps({"split_parts": {"train": ["shard.jsonl"]}, "exclude": []}),
            encoding="utf-8",
        )
        snapshot = self.dataset_path / "metadata.snapshot"

        def build_dataset():
            return get_train_dataset(
                shard_dir,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
                batch_size=None,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )

        with use_metadata_snapshot(snapshot, create=True):
            original = build_dataset()
        with (
            use_metadata_snapshot(snapshot),
            patch.object(type(EPath(shard_dir).fs), "open", side_effect=AssertionError("open")),
        ):
            replayed = build_dataset()

        expected = [(sample.idx, sample.text) for sample in get_loader(original)]
        self.assertEqual(len(expected), 3)
        self.assertEqual([(sample.idx, sample.text) for sample in get_loader(replayed)], expected)

    def test_prepared_jsonl_shard_directory_multirank(self):
        shard_dir = self.dataset_path / "jsonl_shards_multirank"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(2, 5), range(2, 5), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_2.jsonl", range(5, 9), range(5, 9), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)

        sample_counts = Counter()
        for cur_rank in range(3):
            dataset = get_train_dataset(
                shard_dir,
                worker_config=WorkerConfig(
                    rank=cur_rank,
                    world_size=3,
                    num_workers=0,
                    seed_offset=42,
                ),
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            for batch in get_loader(dataset):
                for idx in batch.idx:
                    sample_counts[int(idx)] += 1

        assert sample_counts == Counter(range(9))

    def test_prepared_jsonl_shard_directory_split_from_recipe(self):
        shard_dir = self.dataset_path / "jsonl_shards_split"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(10, 12), range(10, 12), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_2.jsonl", range(20, 22), range(20, 22), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir, split_ratio="1,1,1")

        recipe_path = self.dataset_path / "jsonl_shard_split_mds.yaml"
        recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: jsonl_shards_split",
                    "    split_part: val",
                ]
            )
        )

        dataset = get_train_dataset(
            recipe_path,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42),
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        samples = list(get_loader(dataset))
        assert [idx for batch in samples for idx in batch.idx] == [10, 11]

    def test_prepared_jsonl_shard_directory_inline_split_config(self):
        shard_dir = self.dataset_path / "jsonl_shards_inline_split"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(10, 12), range(10, 12), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)

        factory = DefaultCrudeJsonlShardListDatasetFactory(
            EPath(shard_dir),
            training=False,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
            split_config=WebdatasetSplits(split_parts={"custom": ["shard_1.jsonl"]}),
            split_part="custom",
        )
        assert len(factory) == 2
        store = factory.as_file_store()
        data, _source = store["0"]
        assert json.loads(data) == {"idx": 10, "txt": "10"}
        store.close()

    def test_prepared_jsonl_shard_directory_excludes_nested_shard(self):
        shard_dir = self.dataset_path / "jsonl_shards_nested_exclude"
        (shard_dir / "train").mkdir(parents=True)
        self.create_text_test_dataset(
            shard_dir / "train" / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "train" / "shard_1.jsonl", range(10, 12), range(10, 12), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)

        dataset = get_train_dataset(
            shard_dir,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42),
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
            split_config=WebdatasetSplits(
                split_parts={"train": ["train/shard_0.jsonl", "train/shard_1.jsonl"]},
                exclude=["train/shard_0.jsonl"],
            ),
        )
        samples = list(get_loader(dataset))
        assert sorted(idx for batch in samples for idx in batch.idx) == [10, 11]

    def test_prepared_jsonl_shard_directory_rejects_stale_index(self):
        shard_dir = self.dataset_path / "jsonl_shards_stale"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)
        with open(shard_dir / "shard_0.jsonl", "a") as f:
            f.write(json.dumps({"idx": 2, "txt": "2"}) + "\n")

        dataset = get_train_dataset(
            shard_dir,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42),
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        with self.assertRaisesRegex(ValueError, "Regenerate the index"):
            list(get_loader(dataset))

    def test_prepared_jsonl_shard_directory_validates_shards_lazily(self):
        shard_dir = self.dataset_path / "jsonl_shards_lazy"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(2, 4), range(2, 4), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)
        (shard_dir / "shard_1.jsonl.idx").unlink()

        # Building the factory and store relies on the manifest.
        with patch.object(EPathReader, "_open_stream") as opened:
            factory = DefaultCrudeJsonlShardListDatasetFactory(
                EPath(shard_dir),
                training=False,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
                split_part="train",
            )
            assert len(factory) == 4
            store = factory.as_file_store()
            opened.assert_not_called()
        self.addCleanup(store.close)
        data, _source = store["1"]
        assert json.loads(data) == {"idx": 1, "txt": "1"}
        with self.assertRaisesRegex(ValueError, "Regenerate the index"):
            store["2"]

    def test_index_freshness_ignores_mtime(self):
        shard_dir = self.dataset_path / "jsonl_shards_copied"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)
        # Copies and uploads without preserved timestamps make data files newer than their index.
        for jsonl_path in (shard_dir / "shard_0.jsonl", self.dataset_path / "ds1.jsonl"):
            newer = os.stat(f"{jsonl_path}.idx").st_mtime + 60
            os.utime(jsonl_path, (newer, newer))

        for path, expected in (
            (shard_dir, [0, 1]),
            (self.dataset_path / "ds1.jsonl", list(range(55))),
        ):
            dataset = get_train_dataset(
                path,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42),
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            assert sorted(idx for batch in get_loader(dataset) for idx in batch.idx) == expected

    def test_prepared_jsonl_shard_directory_restore_sample(self):
        shard_dir = self.dataset_path / "jsonl_shards_restore"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 3), range(0, 3), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(3, 6), range(3, 6), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)

        for num_workers in (0, 2):
            with self.subTest(num_workers=num_workers):
                with get_savable_loader(
                    get_train_dataset(
                        shard_dir,
                        worker_config=WorkerConfig(
                            rank=0, world_size=1, num_workers=num_workers, seed_offset=42
                        ),
                        batch_size=2,
                        shuffle_buffer_size=None,
                        max_samples_per_sequence=None,
                        task_encoder=SimpleCookingTaskEncoder(),
                    ),
                    worker_type="thread",
                ) as loader:
                    batches = [batch for _, batch in zip(range(4), loader)]
                    assert loader.can_restore_sample()
                    for batch in batches:
                        restored = loader.restore_sample(batch.__restore_key__)
                        assert restored.idx == batch.idx
                        assert restored.text == batch.text

    def test_prepare_prefers_tars_over_jsonl_files(self):
        mixed_dir = self.dataset_path / "tars_with_jsonl"
        mixed_dir.mkdir()
        with wds.TarWriter(str(mixed_dir / "data-0.tar")) as writer:
            for i in range(4):
                writer.write({"__key__": f"{i:04d}", "txt": str(i)})
        self.create_text_test_dataset(
            mixed_dir / "captions.jsonl", range(1), range(1), prepare=False
        )

        result = CliRunner().invoke(
            prepare_command,
            [str(mixed_dir), "--split-ratio", "1,0,0", "--non-interactive", "--no-progress"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.stdout
        assert "Ignoring 1 JSONL file" in result.stdout, result.stdout
        with open(mixed_dir / ".nv-meta" / ".info.json") as f:
            assert json.load(f)["shard_counts"] == {"data-0.tar": 4}
        assert not (mixed_dir / "captions.jsonl.idx").exists()

    def test_prepare_jsonl_shard_directory_declined_overwrite(self):
        shard_dir = self.dataset_path / "jsonl_shards_reprepare"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)

        result = CliRunner().invoke(
            prepare_command,
            [str(shard_dir), "--no-progress"],
            input="n\n",
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.stdout
        assert "Done" not in result.stdout, result.stdout

    def test_prepare_jsonl_shard_directory_skip_dataset_yaml(self):
        shard_dir = self.dataset_path / "jsonl_shards_skip_yaml"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)
        dataset_yaml = shard_dir / ".nv-meta" / "dataset.yaml"
        custom_yaml = dataset_yaml.read_text() + "# customized\n"
        dataset_yaml.write_text(custom_yaml)

        result = CliRunner().invoke(
            prepare_command,
            [
                str(shard_dir),
                "--split-ratio",
                "1,0,0",
                "--non-interactive",
                "--no-progress",
                "--force-overwrite",
                "--skip-dataset-yaml",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.stdout
        assert dataset_yaml.read_text() == custom_yaml

    def test_prepare_jsonl_shard_directory_index_only(self):
        shard_dir = self.dataset_path / "jsonl_shards_index_only"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(2, 4), range(2, 4), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir, split_ratio="1,1,0")
        meta_dir = shard_dir / ".nv-meta"
        (meta_dir / "dataset.yaml").write_text(
            (meta_dir / "dataset.yaml").read_text() + "# customized\n"
        )
        meta_before = {f.name: f.read_text() for f in meta_dir.iterdir()}
        (shard_dir / "shard_0.jsonl.idx").unlink()

        result = CliRunner().invoke(
            prepare_command,
            [str(shard_dir), "--tar-index-only", "--non-interactive", "--no-progress"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.stdout
        assert (shard_dir / "shard_0.jsonl.idx").exists()
        assert {f.name: f.read_text() for f in meta_dir.iterdir()} == meta_before

        dataset = get_train_dataset(
            shard_dir,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42),
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        assert sorted(idx for batch in get_loader(dataset) for idx in batch.idx) == [0, 1]

    def test_prepared_jsonl_shard_directory_file_store(self):
        shard_dir = self.dataset_path / "jsonl_shards_filestore"
        shard_dir.mkdir()
        self.create_text_test_dataset(
            shard_dir / "shard_0.jsonl", range(0, 2), range(0, 2), prepare=False
        )
        self.create_text_test_dataset(
            shard_dir / "shard_1.jsonl", range(2, 4), range(2, 4), prepare=False
        )
        self.prepare_jsonl_shard_dir(shard_dir)

        factory = DefaultCrudeJsonlShardListDatasetFactory(
            EPath(shard_dir),
            training=False,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
            split_part="train",
        )
        store = factory.as_file_store()
        data, source = store["2"]
        assert json.loads(data) == {"idx": 2, "txt": "2"}
        assert source.dataset_path == str(EPath(shard_dir))
        store.close()


if __name__ == "__main__":
    unittest.main()
