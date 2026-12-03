# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""This module defines tests for recipes."""

import gc
import json
import logging
import random
import sys
import tempfile
import time
import unittest
import warnings
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable
from unittest.mock import patch

import torch
import webdataset as wds

from megatron.energon import (
    AuxFileStoreReference,
    PackingGroupConfig,
    Sample,
    SystemFileStore,
    TextSample,
    WorkerConfig,
    get_loader,
    get_processing_dataset,
    get_processing_datasets,
    get_savable_loader,
    get_train_dataset,
    get_val_dataset,
    load_dataset,
    register_aux_filestore_protocol,
)
from megatron.energon.edataclass import edataclass
from megatron.energon.epathlib.epath import EPath
from megatron.energon.flavors.common.manifest.paths import MAIN_FOLDER_NAME
from megatron.energon.recipe.loader import traverse_recipe
from megatron.energon.recipe.loader_interface import DatasetBlendMode, LoadedDataset
from megatron.energon.recipe.recipe import (
    AuxDatasetReference,
    AuxFilesystemReference,
    DatasetReference,
)
from megatron.energon.task_encoder.base import (
    DefaultTaskEncoder,
    PackingBufferSize,
    sample_size_metric,
    stateless,
)
from megatron.energon.wrappers.blend_dataset import BlendDataset
from megatron.energon.wrappers.watchdog_dataset import WatchdogDataset
from tests.epath_s3_emulator import setup_s3_emulator

# Speed up tests significantly by reducing the torch status check interval for broken worker shutdown
try:
    torch.utils.data._utils.worker.MP_STATUS_CHECK_INTERVAL = 0.1
    torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 0.1
except AttributeError:
    pass


def _norng_state(state):
    if isinstance(state, bytes):
        if len(state) > 100:
            return state[:5] + f"...<len={len(state)}>".encode()
        return state
    elif isinstance(state, str):
        if len(state) > 100:
            return state[:5] + f"...<len={len(state)}>"
        return state
    elif isinstance(state, dict):
        return {k: _norng_state(v) for k, v in state.items()}
    elif isinstance(state, (list, tuple)):
        if len(state) > 100:
            state = state[:5]
        return type(state)(_norng_state(v) for v in state)
    else:
        return state


def get_blend_dataset(ds):
    if isinstance(ds, BlendDataset):
        return ds
    if hasattr(ds, "dataset"):
        return get_blend_dataset(ds.dataset)
    raise ValueError("No blend dataset found")


class SizeBlendTaskEncoder(DefaultTaskEncoder):
    blend_sample_size_alpha: float = 0.8
    blend_sample_size_epsilon: float = 0.7

    @sample_size_metric("text_chars")
    @stateless
    def text_chars(self, sample: TextSample) -> int:
        return len(sample.text)


@edataclass
class PackedTextSample(Sample):
    texts: list[str]


def build_pair_packing_groups(
    self,
    datasets: list[LoadedDataset],
    packing_buffer_size: PackingBufferSize,
    shuffle_buffer_size: int | None,
) -> list[PackingGroupConfig]:
    """Puts every two consecutive datasets into one packing group."""
    return [
        PackingGroupConfig(
            datasets=datasets[idx : idx + 2],
            packing_buffer_size=packing_buffer_size,
            shuffle_buffer_size=shuffle_buffer_size,
        )
        for idx in range(0, len(datasets), 2)
    ]


class GroupedSizeBlendTaskEncoder(DefaultTaskEncoder):
    """Packs pairs of datasets in one group each and blends by text characters."""

    build_packing_groups = build_pair_packing_groups

    @sample_size_metric("text_chars")
    @stateless
    def text_chars(self, sample: TextSample) -> int:
        assert isinstance(sample, TextSample), type(sample)
        return len(sample.text)

    @sample_size_metric("text_chars", stage="encoded")
    @stateless
    def packed_text_chars(self, sample: PackedTextSample) -> int:
        assert isinstance(sample, PackedTextSample), type(sample)
        return sum(len(text) for text in sample.texts)

    def select_samples_to_pack(self, samples: list[TextSample]) -> list[list[TextSample]]:
        return [samples]

    @stateless
    def pack_selected_samples(self, samples: list[TextSample]) -> PackedTextSample:
        return PackedTextSample.derive_from(
            samples[0],
            __key__=",".join(sample.__key__ for sample in samples),
            __restore_key__=None,
            texts=[sample.text for sample in samples],
        )


@edataclass
class CustomAuxFileStoreReference(AuxFileStoreReference):
    path: str | EPath

    def _resolve_path(self, recipe_path: EPath | None) -> EPath:
        assert recipe_path is not None
        if not isinstance(self.path, EPath):
            self.path = recipe_path.parent / self.path
        return self.path

    def get_file_store(self) -> SystemFileStore:
        assert isinstance(self.path, EPath), "Missing call to post_initialize"
        return SystemFileStore(self.path)

    def get_traversed_path(self) -> EPath:
        assert isinstance(self.path, EPath), "Missing call to post_initialize"
        return self.path


class TestDataset(unittest.TestCase):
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
        self.create_text_test_dataset(self.dataset_path / "ds1", range(55), range(55))
        self.create_text_test_dataset(self.dataset_path / "ds2", range(100, 155), range(100, 155))
        self.create_text_test_dataset(self.dataset_path / "ds3", range(200, 255), range(55))

        self.recipe_path = self.dataset_path / "recipe.yaml"
        with open(self.recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend:",
                        "      - weight: 1",
                        "        path: ds1",
                        "        tags:",
                        "          source: recipe.yaml",
                        "          number: 43",
                        "          recipe: recipe",
                        "        shuffle_over_epochs_multiplier: 3",
                        "      - weight: 1",
                        "        path: ds2",
                        "        tags:",
                        "          source: recipe.yaml",
                        "          number: 44",
                        "          recipe: recipe",
                        "  val:",
                        "    blend:",
                        "      - weight: 1",
                        "        path: ds1",
                        "        split_part: train",
                        "      - weight: 1",
                        "        path: ds2",
                        "        split_part: train",
                    ]
                )
            )
        self.nested_recipe_path = self.dataset_path / "nested_recipe.yaml"
        with open(self.nested_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend:",
                        "      - weight: 4",
                        "        path: ./recipe.yaml",
                        "        split_part: train",
                        "        tags:",
                        "          source: nested_recipe.yaml",
                        "          recipe: nested_train",
                        "      - path: ./recipe.yaml",
                        "        split_part: val",
                        "        tags:",
                        "          source: nested_recipe.yaml",
                        "          recipe: nested_val",
                    ]
                )
            )
        print(self.dataset_path)

    def tearDown(self):
        # Remove all temporary files
        gc.collect()
        self.temp_dir.cleanup()

    @staticmethod
    def create_text_test_dataset(
        path: Path, txt_range: Iterable[int], key_range: Iterable[int], prefix: str = ""
    ):
        """Creates a small dummy test dataset for testing purposes."""

        # Create num_samples unique captions
        (path / "parts").mkdir(exist_ok=True, parents=True)

        # Initialize the ShardWriter
        with wds.ShardWriter(f"{path}/parts/data-%d.tar", maxcount=10) as shard_writer:
            for key, txt in zip(key_range, txt_range):
                # Write individual files to shards
                shard_writer.write(
                    {
                        "__key__": f"{key:06d}",
                        "txt": f"{prefix}{txt}".encode(),
                    },
                )
            total_shards = shard_writer.shard

        from megatron.energon.flavors import BaseWebdatasetFactory

        BaseWebdatasetFactory.prepare_dataset(
            path,
            [f"parts/data-{{0..{total_shards - 1}}}.tar"],
            split_parts_ratio=[("train", 1.0)],
            shuffle_seed=None,
        )

        with open(path / MAIN_FOLDER_NAME / "dataset.yaml", "w") as f:
            f.write(
                "\n".join(
                    [
                        "sample_type:",
                        "  __module__: megatron.energon",
                        "  __class__: TextSample",
                        "field_map:",
                        "  text: txt",
                        "tags:",
                        "  source: dataset.yaml",
                        "  dataset.yaml: true",
                        "  number: 42",
                    ]
                )
            )

    @staticmethod
    def create_fixed_size_text_dataset(path: Path, key_range: Iterable[int], text_size: int):
        """Creates a text dataset where every sample has the same byte length."""
        (path / "parts").mkdir(exist_ok=True, parents=True)
        with wds.ShardWriter(f"{path}/parts/data-%d.tar", maxcount=10) as shard_writer:
            for key in key_range:
                shard_writer.write(
                    {
                        "__key__": f"{key:06d}",
                        "txt": ("x" * text_size).encode(),
                    },
                )
            total_shards = shard_writer.shard

        from megatron.energon.flavors import BaseWebdatasetFactory

        BaseWebdatasetFactory.prepare_dataset(
            path,
            [f"parts/data-{{0..{total_shards - 1}}}.tar"],
            split_parts_ratio=[("train", 1.0)],
            shuffle_seed=None,
        )

        with open(path / MAIN_FOLDER_NAME / "dataset.yaml", "w") as f:
            f.write(
                "\n".join(
                    [
                        "sample_type:",
                        "  __module__: megatron.energon",
                        "  __class__: TextSample",
                        "field_map:",
                        "  text: txt",
                    ]
                )
            )

    def test_recipe(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Train mode dataset
        train_dataset = get_train_dataset(
            self.recipe_path,
            worker_config=worker_config,
            batch_size=10,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
        )
        print(len(train_dataset))
        assert len(train_dataset) == 11

        train_loader1 = get_loader(train_dataset)

        train_order1 = [
            text for idx, data in zip(range(55 * 10), train_loader1) for text in data.text
        ]
        print(train_order1[:10])
        print(Counter(train_order1))
        assert len(Counter(train_order1)) == 110
        assert all(48 <= v <= 52 for v in Counter(train_order1).values())

    def test_recipe_dict_config(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Same train split as recipe.yaml, but passed as dict
        train_dataset = get_train_dataset(
            {
                "__module__": "megatron.energon",
                "__class__": "Recipe",
                "splits": {
                    "train": {
                        "blend": [
                            {"weight": 1, "path": str(self.dataset_path / "ds1")},
                            {"weight": 1, "path": str(self.dataset_path / "ds2")},
                        ],
                    },
                },
            },
            worker_config=worker_config,
            batch_size=10,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
        )
        assert len(train_dataset) == 11

        train_order = [
            text
            for idx, data in zip(range(55 * 10), get_loader(train_dataset))
            for text in data.text
        ]
        assert len(Counter(train_order)) == 110

    def test_processing_dataset_ignores_recipe_blend_weights(self):
        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)

        dataset = get_processing_dataset(
            self.recipe_path,
            worker_config=worker_config,
        )
        texts = [sample.text for sample in get_loader(dataset)]

        assert texts == [str(idx) for idx in range(55)] + [str(idx) for idx in range(100, 155)]

    def test_processing_datasets_returns_each_recipe_leaf(self):
        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)

        datasets = get_processing_datasets(
            self.recipe_path,
            worker_config=worker_config,
        )

        assert len(datasets) == 2
        assert [sample.text for sample in get_loader(datasets[0][0])] == [
            str(idx) for idx in range(55)
        ]
        assert [sample.text for sample in get_loader(datasets[1][0])] == [
            str(idx) for idx in range(100, 155)
        ]
        assert datasets[0][1].tags["number"] == 43
        assert datasets[1][1].tags["number"] == 44

    def test_processing_dataset_logs_sample_keys(self):
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            worker_log_level=3,
            worker_debug_path=str(self.dataset_path) + "/worker_debug/{worker_id}.jsonl",
        )

        dataset = get_processing_dataset(
            self.recipe_path,
            worker_config=worker_config,
        )
        keys = [sample.__key__ for sample in get_loader(dataset)]

        with (self.dataset_path / "worker_debug" / "0.jsonl").open() as rf:
            log_entries = [json.loads(line) for line in rf]
        logged_keys = [
            entry["keys"]
            for entry in log_entries
            if entry["t"] == "yield_batch" and entry["m"] == "processing"
        ]
        assert len(keys) == 110
        assert logged_keys == [[key] for key in keys]

    def test_deprecated_v2_aliases(self):
        from megatron.energon.recipe.recipe import Recipe

        with self.assertWarns(DeprecationWarning):
            from megatron.energon import MetadatasetV2
        with self.assertWarns(DeprecationWarning):
            from megatron.energon import prepare_metadataset
        with self.assertWarns(DeprecationWarning):
            from megatron.energon import traverse_metadataset
        with self.assertWarns(DeprecationWarning):
            from megatron.energon.flavors.dataset_type import is_metadataset
        from megatron.energon.flavors.dataset_type import is_recipe

        legacy_recipe_path = self.dataset_path / "legacy_recipe_alias.yaml"
        legacy_recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: MetadatasetV2",
                    "splits:",
                    "  train:",
                    "    path: ds1",
                ]
            )
        )

        with self.assertWarns((DeprecationWarning, FutureWarning)):
            recipe = load_dataset(legacy_recipe_path)
        assert isinstance(recipe, Recipe)
        assert isinstance(recipe, MetadatasetV2)

        refs = traverse_metadataset(self.recipe_path, split_part="train")
        assert [ref.path.name for ref in refs] == ["ds1", "ds2"]
        assert is_metadataset(EPath(self.recipe_path)) == is_recipe(EPath(self.recipe_path))

        prepare_metadataset(EPath(self.recipe_path))

    def test_subflavors_recipe_alias(self):
        legacy_recipe_path = self.dataset_path / "legacy_tags_recipe.yaml"
        legacy_recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: ds1",
                    "    subflavors:",
                    "      source: legacy",
                ]
            )
        )

        recipe = load_dataset(legacy_recipe_path)
        leaves = traverse_recipe(legacy_recipe_path, split_part="train")
        assert leaves[0].tags == {"source": "legacy"}
        assert leaves[0].subflavors is leaves[0].tags

        loaded = recipe.get_datasets(
            training=False,
            split_part="train",
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
        )
        assert loaded.datasets[0].dataset.tags["source"] == "legacy"
        assert loaded.datasets[0].dataset.subflavors is loaded.datasets[0].dataset.tags

        invalid_recipe_path = self.dataset_path / "conflicting_tags_recipe.yaml"
        invalid_recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: ds1",
                    "    tags:",
                    "      source: canonical",
                    "    subflavors:",
                    "      source: legacy",
                ]
            )
        )
        with self.assertRaisesRegex(ValueError, "Cannot set both"):
            load_dataset(invalid_recipe_path)

    def test_group(self):
        """Task-defined packing groups keep returned samples source-homogeneous."""
        recipe_path = self.dataset_path / "group_blend.yaml"
        with open(recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend:",
                        "      - weight: 1",
                        "        path: ds1",
                        "        tags:",
                        "          packing_source: ds1",
                        "      - weight: 1",
                        "        path: ds2",
                        "        tags:",
                        "          packing_source: ds2",
                    ]
                )
            )

        leaves = traverse_recipe(recipe_path, split_part="train")
        assert len(leaves) == 2
        assert {ref.tags["packing_source"] for ref in leaves} == {"ds1", "ds2"}

        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=0)
        loaded = load_dataset(recipe_path).get_datasets(
            training=True,
            split_part="train",
            worker_config=worker_config,
        )
        assert loaded.blend_mode == DatasetBlendMode.DATASET_WEIGHT
        assert {d.dataset.tags["packing_source"] for d in loaded.datasets} == {"ds1", "ds2"}

        class GroupIsolationEncoder(DefaultTaskEncoder):
            """Each returned packed sample must come from exactly one packing source."""

            def build_packing_groups(
                self,
                datasets: list[LoadedDataset],
                packing_buffer_size: PackingBufferSize,
                shuffle_buffer_size: int | None,
            ) -> list[PackingGroupConfig]:
                return [
                    PackingGroupConfig(
                        datasets=[
                            dataset
                            for dataset in datasets
                            if dataset.dataset.tags["packing_source"] == packing_source
                        ],
                        packing_buffer_size=packing_buffer_size,
                        shuffle_buffer_size=shuffle_buffer_size,
                    )
                    for packing_source in sorted(
                        {dataset.dataset.tags["packing_source"] for dataset in datasets}
                    )
                ]

            @stateless
            def encode_sample(self, sample: TextSample) -> TextSample:
                return sample

            def select_samples_to_pack(self, samples: list[TextSample]) -> list[list[TextSample]]:
                return [samples]

            @stateless
            def pack_selected_samples(self, samples: list[TextSample]) -> TextSample:
                packing_sources = {
                    sample.__tags__.get("packing_source")
                    for sample in samples
                    if sample.__tags__ is not None
                }
                assert len(packing_sources) == 1, (
                    "Mixed sources in one packed sample: "
                    f"{packing_sources} for keys {[sample.__key__ for sample in samples]}"
                )
                return TextSample.derive_from(
                    samples[0],
                    __key__=",".join(s.__key__ for s in samples),
                    __restore_key__=None,
                    text=f"{next(iter(packing_sources))}:" + " | ".join(s.text for s in samples),
                )

        torch.manual_seed(42)
        packed_ds = get_train_dataset(
            recipe_path,
            worker_config=worker_config,
            batch_size=2,
            packing_buffer_size=8,
            shuffle_buffer_size=8,
            max_samples_per_sequence=None,
            task_encoder=GroupIsolationEncoder(),
        )
        list(get_loader(packed_ds, epochize=10))

    def test_nested_recipe(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
        )

        dataset = load_dataset(self.nested_recipe_path)

        raw_datasets = dataset.get_datasets(
            training=False, split_part="train", worker_config=worker_config
        )
        assert raw_datasets.blend_mode == DatasetBlendMode.DATASET_WEIGHT
        assert [raw_dataset.weight for raw_dataset in raw_datasets.datasets] == [
            0.4,
            0.4,
            0.1,
            0.1,
        ], [raw_dataset.weight for raw_dataset in raw_datasets.datasets]
        assert [raw_dataset.dataset.paths[0].name for raw_dataset in raw_datasets.datasets] == [
            "ds1",
            "ds2",
            "ds1",
            "ds2",
        ]
        print([raw_dataset.dataset.tags for raw_dataset in raw_datasets.datasets])
        assert [raw_dataset.dataset.tags for raw_dataset in raw_datasets.datasets] == [
            {
                "source": "nested_recipe.yaml",
                "dataset.yaml": True,
                "number": 43,
                "recipe": "nested_train",
            },
            {
                "source": "nested_recipe.yaml",
                "dataset.yaml": True,
                "number": 44,
                "recipe": "nested_train",
            },
            {
                "source": "nested_recipe.yaml",
                "dataset.yaml": True,
                "number": 42,
                "recipe": "nested_val",
            },
            {
                "source": "nested_recipe.yaml",
                "dataset.yaml": True,
                "number": 42,
                "recipe": "nested_val",
            },
        ]

        # Check explicit and default group factors, including their effect on loaded samples.
        for blend_key, factor_key in (("blend", "weight"), ("blend_epochized", "repetitions")):
            with self.subTest(blend=blend_key):
                inline_config = {
                    "__module__": "megatron.energon",
                    "__class__": "Recipe",
                    "splits": {
                        "train": {
                            blend_key: [
                                {
                                    factor_key: 3,
                                    blend_key: [
                                        {"path": str(self.dataset_path / "ds1")},
                                        {factor_key: 2, "path": str(self.dataset_path / "ds2")},
                                    ],
                                },
                                {blend_key: [{"path": str(self.dataset_path / "ds3")}]},
                            ]
                        }
                    },
                }
                inline_dataset = load_dataset(inline_config)
                inline_refs = inline_dataset.traverse(split_part="train")
                assert [ref.path for ref in inline_refs] == [
                    EPath(self.dataset_path / "ds1"),
                    EPath(self.dataset_path / "ds2"),
                    EPath(self.dataset_path / "ds3"),
                ]
                assert [ref.split_part for ref in inline_refs] == ["train"] * 3
                inline_datasets = inline_dataset.get_datasets(
                    training=True, split_part="train", worker_config=worker_config
                )
                if blend_key == "blend":
                    assert inline_datasets.blend_mode == DatasetBlendMode.DATASET_WEIGHT
                    assert [ds.weight for ds in inline_datasets.datasets] == [0.25, 0.5, 0.25]
                else:
                    assert inline_datasets.blend_mode == DatasetBlendMode.SAMPLE_REPETITIONS
                    assert [ds.repetitions for ds in inline_datasets.datasets] == [3, 6, 1]

                inline_train_dataset = get_train_dataset(
                    inline_config,
                    worker_config=worker_config,
                    batch_size=1,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                    repeat=blend_key == "blend",
                )
                inline_loader = get_loader(inline_train_dataset)
                if blend_key == "blend":
                    assert get_blend_dataset(inline_train_dataset).weights == (0.25, 0.5, 0.25)
                    texts = [batch.text[0] for _, batch in zip(range(550), inline_loader)]
                    assert len(texts) == 550
                    assert {int(text) // 100 for text in texts} == {0, 1, 2}
                else:
                    texts = [batch.text[0] for batch in inline_loader]
                    assert Counter(texts) == Counter(
                        {
                            str(idx): repetitions
                            for start, repetitions in ((0, 3), (100, 6), (200, 1))
                            for idx in range(start, start + 55)
                        }
                    )

    def test_blend_zero_weight_excludes_datasets(self):
        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)
        ds1, ds2, ds3 = (str(self.dataset_path / name) for name in ("ds1", "ds2", "ds3"))

        def loaded_datasets(blend: list[dict]) -> set[int]:
            """Returns the indexes of the datasets which the samples of the blend come from."""
            train_dataset = get_train_dataset(
                {
                    "__module__": "megatron.energon",
                    "__class__": "Recipe",
                    "splits": {"train": {"blend": blend}},
                },
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            )
            texts = [batch.text[0] for _, batch in zip(range(300), get_loader(train_dataset))]
            return {int(text) // 100 for text in texts}

        assert loaded_datasets(
            [{"path": ds1}, {"weight": 0, "path": ds2}, {"weight": 2, "path": ds3}]
        ) == {0, 2}
        # A zero weight excludes all datasets of a nested blend.
        assert loaded_datasets(
            [{"path": ds1}, {"weight": 0, "blend": [{"path": ds2}, {"path": ds3}]}]
        ) == {0}
        # All datasets of a nested blend may have a zero weight.
        assert loaded_datasets(
            [{"path": ds1}, {"blend": [{"weight": 0, "path": ds2}, {"weight": 0, "path": ds3}]}]
        ) == {0}

        with self.assertRaisesRegex(ValueError, "All datasets have a zero weight"):
            loaded_datasets([{"weight": 0, "path": ds1}, {"weight": 0, "path": ds2}])

    def test_traverse_recipe_recurses_nested_v2_references(self):
        """Traversed tags only reflect recipe hierarchy merges.

        They intentionally do not include the leaf dataset's own `dataset.yaml` tags, which
        are only applied later when `get_datasets()` loads the concrete dataset factory.
        """

        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
        )
        refs = traverse_recipe(self.nested_recipe_path, split_part="train")
        dataset = load_dataset(self.nested_recipe_path)
        raw_datasets = dataset.get_datasets(
            training=False,
            split_part="train",
            worker_config=worker_config,
        )

        assert [ref.path for ref in refs] == [
            EPath(self.dataset_path / "ds1"),
            EPath(self.dataset_path / "ds2"),
            EPath(self.dataset_path / "ds1"),
            EPath(self.dataset_path / "ds2"),
        ]
        assert [ref.split_part for ref in refs] == ["train", "train", "train", "train"]
        assert all(ref.aux == {} for ref in refs)
        # Traversal records only hierarchy-derived tags, not the loaded leaf dataset.yaml.
        assert [ref.tags for ref in refs] == [
            {
                "source": "nested_recipe.yaml",
                "number": 43,
                "recipe": "nested_train",
            },
            {
                "source": "nested_recipe.yaml",
                "number": 44,
                "recipe": "nested_train",
            },
            {
                "source": "nested_recipe.yaml",
                "recipe": "nested_val",
            },
            {
                "source": "nested_recipe.yaml",
                "recipe": "nested_val",
            },
        ]

        for ref, raw_dataset in zip(refs, raw_datasets.datasets):
            for key, value in ref.tags.items():
                assert raw_dataset.dataset.tags[key] == value

    def test_traverse_recipe_preserves_missing_v2_leaf_and_aux(self):
        missing_leaf_recipe_path = self.dataset_path / "missing_leaf_recipe.yaml"
        missing_leaf_recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: missing_ds",
                    "    tags:",
                    "      source: missing_leaf_recipe.yaml",
                    "      number: 42",
                    "      recipe: nested_val",
                    "    aux:",
                    "      labels: missing_aux",
                    "      media: filesystem://media",
                    "      blobs: byterange://byte_blobs",
                    "    shuffle_over_epochs_multiplier: 2",
                ]
            ),
            encoding="utf-8",
        )

        refs = traverse_recipe(missing_leaf_recipe_path, split_part="train")

        assert len(refs) == 1
        assert refs[0].path == EPath(self.dataset_path / "missing_ds")
        assert refs[0].split_part == "train"
        assert refs[0].aux == {
            "labels": EPath(self.dataset_path / "missing_aux"),
            "media": EPath(self.dataset_path / "media"),
            "blobs": EPath(self.dataset_path / "byte_blobs"),
        }
        assert refs[0].tags == {
            "source": "missing_leaf_recipe.yaml",
            "number": 42,
            "recipe": "nested_val",
        }
        assert refs[0].shuffle_over_epochs_multiplier == 2

    def test_register_custom_aux_filestore_protocol(self):
        media_path = self.dataset_path / "media"
        media_path.mkdir()
        (media_path / "hello.txt").write_bytes(b"hello custom aux")

        register_aux_filestore_protocol(
            "test-custom",
            lambda path: CustomAuxFileStoreReference(path=path),
            override=True,
        )

        recipe_path = self.dataset_path / "custom_aux_recipe.yaml"
        recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: ds1",
                    "    aux:",
                    "      media: test-custom://media",
                ]
            ),
            encoding="utf-8",
        )

        recipe = load_dataset(recipe_path)
        train = recipe.splits["train"]
        assert train.aux is not None
        aux_ref = train.aux["media"]

        assert isinstance(aux_ref, CustomAuxFileStoreReference)
        assert aux_ref.path == EPath(media_path)
        assert aux_ref.get_file_store().get("hello.txt") == b"hello custom aux"

        refs = traverse_recipe(recipe_path, split_part="train")
        assert refs[0].aux == {"media": EPath(media_path)}

    def test_custom_aux_filestore_protocol_with_wrapped_epath_protocol(self):
        captured_paths: list[str | EPath] = []

        def factory(path: str | EPath) -> CustomAuxFileStoreReference:
            captured_paths.append(path)
            return CustomAuxFileStoreReference(path=path)

        register_aux_filestore_protocol("test-custom-wrapped", factory, override=True)

        aux_ref = DatasetReference._normalize_aux_reference(
            "test-custom-wrapped+msc://profile/bucket/media"
        )

        assert isinstance(aux_ref, CustomAuxFileStoreReference)
        assert captured_paths == ["msc://profile/bucket/media"]

    def test_unregistered_aux_protocol_remains_dataset_reference(self):
        aux_ref = DatasetReference._normalize_aux_reference("msc://profile/bucket/ds")

        assert isinstance(aux_ref, AuxDatasetReference)
        assert aux_ref.path == "msc://profile/bucket/ds"

    def test_unregistered_wrapped_aux_protocol_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown auxiliary filestore protocol"):
            DatasetReference._normalize_aux_reference("filesytem+msc://profile/bucket/media")

    def test_aux_reference_from_mapping(self):
        media_path = self.dataset_path / "media"
        media_path.mkdir()

        recipe_path = self.dataset_path / "mapping_aux_recipe.yaml"
        recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: ds1",
                    "    aux:",
                    "      media:",
                    "        fs_path: media",
                ]
            ),
            encoding="utf-8",
        )

        train = load_dataset(recipe_path).splits["train"]
        assert train.aux is not None
        aux_ref = train.aux["media"]
        assert isinstance(aux_ref, AuxFilesystemReference)
        assert aux_ref.fs_path == EPath(media_path)

    def test_register_aux_filestore_protocol_rejects_duplicate_without_override(self):
        register_aux_filestore_protocol(
            "test-duplicate",
            lambda path: CustomAuxFileStoreReference(path=path),
            override=True,
        )

        with self.assertRaisesRegex(ValueError, "already registered"):
            register_aux_filestore_protocol(
                "test-duplicate",
                lambda path: CustomAuxFileStoreReference(path=path),
            )

    def test_recipe_fixed_epochs(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Create a recipe configuration
        fixed_epochs_recipe_path = self.dataset_path / "recipe_fixed_epochs.yaml"
        with open(fixed_epochs_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend_epochized:",
                        "      - repetitions: 2",
                        "        path: ds1",
                        "        tags:",
                        "          source: ds1",
                        "          number: 43",
                        "      - repetitions: 3",
                        "        path: ds2",
                        "        tags:",
                        "          source: ds2",
                        "          number: 42",
                    ]
                )
            )

        # Train mode dataset
        train_dataset = get_train_dataset(
            fixed_epochs_recipe_path,
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            repeat=False,
        )
        print(len(train_dataset))
        assert len(train_dataset) == 5 * 55, len(train_dataset)

        train_loader = get_savable_loader(
            train_dataset,
        )

        data = list(enumerate(train_loader))
        txt_order = [data.text[0] for idx, data in data]
        key_order = [data.__tags__[0]["source"] + "/" + data.__key__[0] for idx, data in data]
        print("txt1:", txt_order)
        print("key:", key_order)
        assert len(txt_order) == 5 * 55, Counter(txt_order)
        ds1_keys = [key for key in key_order if key.startswith("ds1/")]
        ds2_keys = [key for key in key_order if key.startswith("ds2/")]
        txt_cnt = Counter(txt_order)
        ds1_key_cnt = Counter(ds1_keys)
        ds2_key_cnt = Counter(ds2_keys)
        assert len(ds1_keys) == 2 * 55, (len(ds1_keys), ds1_key_cnt)
        assert len(ds2_keys) == 3 * 55, (len(ds2_keys), ds2_key_cnt)
        assert all(ds1_key_cnt[key] == 2 for key in ds1_keys)
        assert all(ds2_key_cnt[key] == 3 for key in ds2_keys)
        assert all(txt_cnt[key] in (2, 3) for key in txt_order)

        # Next epoch
        data = list(enumerate(train_loader))
        print([data.text[0] for idx, data in data])
        assert len(data) == 5 * 55, len(data)

        # Next epoch
        data1 = list(zip(range(3 * 55), train_loader))
        assert len(data1) == 3 * 55, len(data1)
        # Save state mid epoch
        state1 = train_loader.save_state_rank()
        print(state1)

        data2 = list(enumerate(train_loader))
        assert len(data2) == 2 * 55
        txt_order = [data.text[0] for idx, data in data1 + data2]
        key_order = [
            data.__tags__[0]["source"] + "/" + data.__key__[0] for idx, data in data1 + data2
        ]
        assert len(txt_order) == 5 * 55, Counter(txt_order)
        ds1_keys = [key for key in key_order if key.startswith("ds1/")]
        ds2_keys = [key for key in key_order if key.startswith("ds2/")]
        txt_cnt = Counter(txt_order)
        ds1_key_cnt = Counter(ds1_keys)
        ds2_key_cnt = Counter(ds2_keys)
        assert len(ds1_keys) == 2 * 55, (len(ds1_keys), ds1_key_cnt)
        assert len(ds2_keys) == 3 * 55, (len(ds2_keys), ds2_key_cnt)
        assert all(ds1_key_cnt[key] == 2 for key in ds1_keys)
        assert all(ds2_key_cnt[key] == 3 for key in ds2_keys)
        assert all(txt_cnt[key] in (2, 3) for key in txt_order)

        # Restore state
        train_loader = get_savable_loader(
            get_train_dataset(
                fixed_epochs_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                repeat=False,
            ),
        )
        train_loader.restore_state_rank(state1)
        data2_restore = list(enumerate(train_loader))
        assert len(data2_restore) == 2 * 55
        txt_order_rst = [data.text[0] for idx, data in data1 + data2_restore]
        key_order_rst = [
            data.__tags__[0]["source"] + "/" + data.__key__[0]
            for idx, data in data1 + data2_restore
        ]
        assert len(txt_order_rst) == 5 * 55, Counter(txt_order_rst)
        assert txt_order_rst == txt_order
        assert key_order_rst == key_order
        ds1_keys_rst = [key for key in key_order_rst if key.startswith("ds1/")]
        ds2_keys_rst = [key for key in key_order_rst if key.startswith("ds2/")]
        txt_cnt_rst = Counter(txt_order_rst)
        ds1_key_cnt_rst = Counter(ds1_keys_rst)
        ds2_key_cnt_rst = Counter(ds2_keys_rst)
        assert len(ds1_keys_rst) == 2 * 55, (len(ds1_keys_rst), ds1_key_cnt_rst)
        assert len(ds2_keys_rst) == 3 * 55, (len(ds2_keys_rst), ds2_key_cnt_rst)
        assert all(ds1_key_cnt_rst[key] == 2 for key in ds1_keys_rst)
        assert all(ds2_key_cnt_rst[key] == 3 for key in ds2_keys_rst)
        assert all(txt_cnt_rst[key] in (2, 3) for key in txt_order_rst)

    def test_recipe_fixed_fractional_epochs(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Create a recipe configuration
        fixed_epochs_recipe_path = self.dataset_path / "recipe_fixed_epochs.yaml"
        with open(fixed_epochs_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend_epochized:",
                        "      - repetitions: 0.7",
                        "        path: ds1",
                        "        tags:",
                        "          source: ds1",
                        "          number: 43",
                        "      - repetitions: 1.5",
                        "        path: ds2",
                        "        tags:",
                        "          source: ds2",
                        "          number: 42",
                    ]
                )
            )

        # ===== Part 1: Verify fractions =====

        # Train mode dataset
        train_dataset = get_train_dataset(
            fixed_epochs_recipe_path,
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            shuffle_over_epochs_multiplier=None,
            parallel_shard_iters=1,
            max_samples_per_sequence=None,
            repeat=False,
        )

        train_loader = get_savable_loader(
            train_dataset,
        )

        assert len(train_loader) == 38 + 55 + 27, len(train_loader)

        data = list(enumerate(train_loader))

        # Check the overall number of samples
        # Should be 0.7*len(ds1) + 1.5*len(ds2) = 0.7*55 + 1.5*55 = 38 + 55 + 27 (floor rounding)
        assert len(data) == 38 + 55 + 27, len(data)

        sample_counts = Counter([int(s[1].text[0]) for s in data])

        # The first 70% of samples from ds1 (0 to incl. 37) should be repeated only once
        assert all(sample_counts[sample] == 1 for sample in range(38))

        # Since ds2 is repeated 1.5 times, the first 50% of samples from ds2 (100 to incl. 126) should be repeated twice
        assert all(sample_counts[sample] == 2 for sample in range(100, 127))

        # The remaining samples from ds2 (127 to incl. 154) should be repeated only once
        assert all(sample_counts[sample] == 1 for sample in range(127, 155))

        # ===== Part 2: Save and restore state =====

        # Now let's check if the state is stored and restored correctly

        train_loader = get_savable_loader(
            get_train_dataset(
                fixed_epochs_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            ),
        )

        data1 = list(zip(range(95), train_loader))
        state1 = train_loader.save_state_rank()

        train_loader = get_savable_loader(
            get_train_dataset(
                fixed_epochs_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            ),
        )
        train_loader.restore_state_rank(state1)
        data2_restore = list(enumerate(train_loader))

        total_samples_save_restore = len(data1) + len(data2_restore)

        assert total_samples_save_restore == len(data), (
            "Total number of samples do not match when using save/restore"
        )

        sample_counts_save_restore = Counter(
            [int(s[1].text[0]) for d in [data1, data2_restore] for s in d]
        )

        assert sample_counts_save_restore == sample_counts, (
            "Sample counts do not match when using save/restore"
        )

        # ===== Part 3: Check if the state is restored correctly when saving right at the end of a dataset =====

        torch.manual_seed(42)

        train_loader = get_savable_loader(
            get_train_dataset(
                fixed_epochs_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            ),
        )

        ds1_counter = 0
        data1 = []
        for idx, sample in enumerate(train_loader):
            data1.append((idx, sample))
            if sample.__tags__[0]["source"] == "ds1":
                ds1_counter += 1
                if ds1_counter == 38:
                    # Stop right after the last sample from ds1
                    break

        state1 = train_loader.save_state_rank()

        train_loader = get_savable_loader(
            get_train_dataset(
                fixed_epochs_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            ),
        )
        train_loader.restore_state_rank(state1)
        data2_restore = list(enumerate(train_loader))

        total_samples_save_restore = len(data1) + len(data2_restore)

        assert total_samples_save_restore == len(data), (
            "Total number of samples do not match when using save/restore"
        )

        sample_counts_save_restore = Counter(
            [int(s[1].text[0]) for d in [data1, data2_restore] for s in d]
        )

        assert sample_counts_save_restore == sample_counts, (
            "Sample counts do not match when using save/restore"
        )

        # Try in repeat mode
        # Train mode dataset
        train_loader = get_savable_loader(
            get_train_dataset(
                fixed_epochs_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
            ),
        )

        data = list(zip(range(200), train_loader))
        assert len(train_loader) == 38 + 55 + 27, len(train_loader)

        # Check the overall number of samples
        # Should be 0.7*len(ds1) + 1.5*len(ds2) = 38 + 55 + 27 (floor rounding)
        assert len(data) == 200, len(data)

        # ===== Part 4: Test count for multiple workers =====

        worker_config = WorkerConfig(
            rank=0,
            world_size=2,
            num_workers=2,
            seed_offset=42,
        )

        # Train mode dataset
        train_loader = get_savable_loader(
            get_train_dataset(
                fixed_epochs_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            ),
        )

        # TODO: This should be exactly 60. There is a corresponding TODO in the repeat_dataset.py
        assert len(train_loader) == 58, len(train_loader)

        data = list(enumerate(train_loader))

        # Check the overall number of samples
        # Should be 0.7*len(ds1)55 + 1.5*len(ds2)55 = 38 + 55 + 27 (floor rounding)
        # TODO: This should be exactly 60. There is a corresponding TODO in the repeat_dataset.py
        assert len(data) == 58, len(data)

    def test_recipe_fractional_epochs_restore_at_dataset_end(self):
        """A loader restored right after the last sample a dataset contributes to an epoch must
        continue like the uninterrupted loader, also in the following epochs."""
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        fractional_epochs_recipe_path = self.dataset_path / "recipe_fractional_epochs.yaml"
        with open(fractional_epochs_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend_epochized:",
                        "      - repetitions: 0.7",
                        "        path: ds1",
                        "      - repetitions: 1.5",
                        "        path: ds2",
                    ]
                )
            )

        def new_loader():
            return get_savable_loader(
                get_train_dataset(
                    fractional_epochs_recipe_path,
                    worker_config=worker_config,
                    batch_size=1,
                    shuffle_buffer_size=None,
                    shuffle_over_epochs_multiplier=None,
                    parallel_shard_iters=1,
                    max_samples_per_sequence=None,
                ),
            )

        # Per epoch, ds1 (texts 0..54) yields 0.7 * 55 = 38 samples and ds2 (texts 100..154)
        # yields 1.5 * 55 = 82 samples.
        epoch_size = 38 + 82
        for name, is_from_dataset, samples_per_epoch in (
            ("ds1", lambda text: int(text) < 100, 38),
            ("ds2", lambda text: int(text) >= 100, 82),
        ):
            with self.subTest(dataset=name):
                loader = new_loader()
                dataset_samples = 0
                for sample in loader:
                    dataset_samples += is_from_dataset(sample.text[0])
                    if dataset_samples == samples_per_epoch:
                        # Stop right after the last sample of the dataset in the first epoch
                        break
                state = loader.save_state_rank()
                # Continue for the rest of the epoch and two more epochs
                order = [data.text for idx, data in zip(range(3 * epoch_size), loader)]

                loader = new_loader()
                loader.restore_state_rank(state)
                order_rest = [data.text for idx, data in zip(range(len(order)), loader)]
                assert order == order_rest

    @patch.object(WatchdogDataset, "_watchdog_trigger")
    def test_watchdog_dataset(self, mock_watchdog_trigger):
        class TestTaskEncoder(DefaultTaskEncoder):
            def __init__(self):
                super().__init__()
                self.did_sleep = False

            def encode_sample(self, sample: TextSample) -> TextSample:
                if sample.text == "13":
                    import time

                    if not self.did_sleep:
                        print("Sleeping for 5 seconds on encode_sample to simulate stuck worker")
                        time.sleep(5)
                        self.did_sleep = True

                return sample

        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Train mode dataset
        train_dataset = get_train_dataset(
            self.recipe_path,
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=TestTaskEncoder(),
        )

        train_loader = get_loader(
            train_dataset,
            watchdog_timeout_seconds=3,
            fail_on_timeout=False,
        )

        for idx, data in enumerate(train_loader):
            print(idx, data.text[0])
            if idx > 255:
                break

        mock_watchdog_trigger.assert_called()

    def test_worker_sample_balance(self):
        torch.manual_seed(42)

        for num_workers in [6, 30]:
            samples_per_global_worker = Counter()

            for rank in range(2):
                wc = WorkerConfig(
                    rank=rank,
                    world_size=2,
                    num_workers=num_workers,
                )

                train_dataset = get_train_dataset(
                    self.nested_recipe_path,
                    worker_config=wc,
                    batch_size=1,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                )

                blend_dataset = get_blend_dataset(train_dataset)
                assert isinstance(blend_dataset, BlendDataset)

                ds_weights = blend_dataset.dataset_weights
                assert len(ds_weights) == 4  # 4 datasets

                # We are now going to count the number of samples that was assigned to each
                # globally unique worker. This corresponds to the shard_ranges that energon
                # prints out when the dataset is built.

                for ds, w in ds_weights:
                    worker_slice_offsets = ds.dataset.dataset.workers_slice_offsets
                    assert len(worker_slice_offsets) == num_workers

                    for worker_idx, slice_offsets in enumerate(worker_slice_offsets):
                        samples_per_global_worker[(rank, worker_idx)] += (
                            slice_offsets[-1] - slice_offsets[0]
                        )
            print(samples_per_global_worker)

            # Check the sample assignnent is balanced across all global workers
            if num_workers == 6:
                assert list(samples_per_global_worker.values()) == [
                    19,  # rank 0
                    18,
                    18,
                    19,
                    18,
                    18,
                    19,  # rank 1
                    18,
                    18,
                    19,
                    18,
                    18,
                ]
            elif num_workers == 30:
                # This should match the pattern of the first 40 items of a generalized bit
                # reversal sequence of length 60.
                # Given 4 * 55 = 220 samples modulo 60 workers, is 40 remaining samples
                assert list(samples_per_global_worker.values()) == [
                    4,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    3,
                    4,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    3,
                    4,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    3,
                    4,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    4,
                    4,
                    3,
                    4,
                    3,
                    4,
                    3,
                ]

    def test_save_restore_state_train(self):
        torch.manual_seed(42)

        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        def new_loader():
            return get_savable_loader(
                get_train_dataset(
                    self.recipe_path,
                    worker_config=worker_config,
                    batch_size=10,
                    parallel_shard_iters=2,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                    shuffle_over_epochs_multiplier=2,
                ),
            )

        # Train mode dataset
        loader = new_loader()
        state_0 = loader.save_state_rank()
        order_0 = [data.text for idx, data in zip(range(10), loader)]
        state_1 = loader.save_state_rank()
        # print("save state done")
        order_1 = [data.text for idx, data in zip(range(20), loader)]

        state_2 = loader.save_state_rank()
        # print("save state done")
        # Iterated 30 samples, afterwards 50 samples. Checkpoint should be around that
        order_2 = [data.text for idx, data in zip(range(20), loader)]

        state_3 = loader.save_state_rank()
        # print("save state done")
        # Iterated 50 samples, afterwards 53 samples. Checkpoint should be around that
        order_3 = [data.text for idx, data in zip(range(3), loader)]

        state_4 = loader.save_state_rank()
        # print("save state done")
        # Dataset size is 55, want to save one sample before end of epoch
        # Iterated 53 samples, afterwards 54 samples. Checkpoint should be around that
        order_4 = [data.text for idx, data in zip(range(1), loader)]

        state_5 = loader.save_state_rank()
        # print("save state done")
        # Dataset size is 55, want to save one sample before end of epoch
        # Iterated 54 samples, afterwards 55 samples. Checkpoint should be around that
        order_5 = [data.text for idx, data in zip(range(1), loader)]

        state_6 = loader.save_state_rank()
        # print("save state done")
        # Dataset size is 55, want to save one sample before end of epoch
        # Iterated 55 samples, afterwards 75 samples. Checkpoint should be around that
        order_6 = [data.text for idx, data in zip(range(70), loader)]

        loader = new_loader()
        print("state_1:", _norng_state(state_1))
        loader.restore_state_rank(state_1)
        order_1_rest = [data.text for idx, data in zip(range(len(order_1)), loader)]
        assert order_1 == order_1_rest

        loader = new_loader()
        loader.restore_state_rank(state_0)
        order_0_rest = [data.text for idx, data in zip(range(len(order_0)), loader)]
        assert order_0 == order_0_rest

        loader = new_loader()
        print("state_2:", _norng_state(state_2))
        loader.restore_state_rank(state_2)
        order_2_rest = [data.text for idx, data in zip(range(len(order_2)), loader)]
        print("order_2:", order_2)
        print("order_2_rest:", order_2_rest)
        assert order_2 == order_2_rest

        loader = new_loader()
        print("state_3:", _norng_state(state_3))
        loader.restore_state_rank(state_3)
        order_3_rest = [data.text for idx, data in zip(range(len(order_3)), loader)]
        print("order_3:", order_3)
        print("order_3_rest:", order_3_rest)
        assert order_3 == order_3_rest

        loader = new_loader()
        print("state_4:", _norng_state(state_4))
        loader.restore_state_rank(state_4)
        order_4_rest = [data.text for idx, data in zip(range(len(order_4)), loader)]
        print("order_4:", order_4)
        print("order_4_rest:", order_4_rest)
        assert order_4 == order_4_rest

        loader = new_loader()
        print("state_5:", _norng_state(state_5))
        loader.restore_state_rank(state_5)
        order_5_rest = [data.text for idx, data in zip(range(len(order_5)), loader)]
        print("order_5:", order_5)
        print("order_5_rest:", order_5_rest)
        assert order_5 == order_5_rest

        loader = new_loader()
        print("state_6:", _norng_state(state_6))
        loader.restore_state_rank(state_6)
        order_6_rest = [data.text for idx, data in zip(range(len(order_6)), loader)]
        print("order_6:", order_6)
        print("order_6_rest:", order_6_rest)
        assert order_6 == order_6_rest

    def test_save_restore_state_train_workers(self):
        torch.manual_seed(42)

        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=1,
            seed_offset=42,
        )

        def new_loader():
            return get_savable_loader(
                get_train_dataset(
                    self.recipe_path,
                    worker_config=worker_config,
                    batch_size=10,
                    parallel_shard_iters=2,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                ),
            )

        # Train mode dataset
        loader = new_loader()
        state_0 = loader.save_state_rank()
        order_0 = [data.text for idx, data in zip(range(10), loader)]
        time.sleep(0.5)
        state_1 = loader.save_state_rank()
        # print("save state done")
        order_1 = [data.text for idx, data in zip(range(20), loader)]

        # Ensure a checkpoint is created on next()
        time.sleep(1.5)

        state_2 = loader.save_state_rank()
        # print("save state done")
        # Iterated 30 samples, afterwards 50 samples. Checkpoint should be around that
        order_2 = [data.text for idx, data in zip(range(20), loader)]

        state_3 = loader.save_state_rank()
        # print("save state done")
        # Iterated 50 samples, afterwards 53 samples. Checkpoint should be around that
        order_3 = [data.text for idx, data in zip(range(3), loader)]

        # Ensure a checkpoint is created on next()
        time.sleep(1.5)

        state_4 = loader.save_state_rank()
        # print("save state done")
        # Dataset size is 55, want to save one sample before end of epoch
        # Iterated 1 samples, afterwards 54 samples. Checkpoint should be around that
        order_4 = [data.text for idx, data in zip(range(1), loader)]

        # Ensure a checkpoint is created on next()
        time.sleep(1.5)

        state_5 = loader.save_state_rank()
        # print("save state done")
        # Dataset size is 55, want to save one sample before end of epoch
        # Iterated 1 samples, afterwards 55 samples. Checkpoint should be around that
        order_5 = [data.text for idx, data in zip(range(1), loader)]

        # Ensure a checkpoint is created on next()
        time.sleep(1.5)

        state_6 = loader.save_state_rank()
        # print("save state done")
        # Dataset size is 55, want to save one sample before end of epoch
        # Iterated 1 samples, afterwards 55 samples. Checkpoint should be around that
        order_6 = [data.text for idx, data in zip(range(10), loader)]

        loader = new_loader()
        print("state_1:", _norng_state(state_1))
        loader.restore_state_rank(state_1)
        order_1_rest = [data.text for idx, data in zip(range(len(order_1)), loader)]
        print("order_1:", order_1)
        print("order_1_rest:", order_1_rest)
        assert order_1 == order_1_rest

        loader = new_loader()
        loader.restore_state_rank(state_0)
        order_0_rest = [data.text for idx, data in zip(range(len(order_0)), loader)]
        assert order_0 == order_0_rest

        loader = new_loader()
        print("state_2:", _norng_state(state_2))
        loader.restore_state_rank(state_2)
        order_2_rest = [data.text for idx, data in zip(range(len(order_2)), loader)]
        print("order_2:", order_2)
        print("order_2_rest:", order_2_rest)
        assert order_2 == order_2_rest

        loader = new_loader()
        print("state_3:", _norng_state(state_3))
        loader.restore_state_rank(state_3)
        order_3_rest = [data.text for idx, data in zip(range(len(order_3)), loader)]
        print("order_3:", order_3)
        print("order_3_rest:", order_3_rest)
        assert order_3 == order_3_rest

        loader = new_loader()
        print("state_4:", _norng_state(state_4))
        loader.restore_state_rank(state_4)
        order_4_rest = [data.text for idx, data in zip(range(len(order_4)), loader)]
        print("order_4:", order_4)
        print("order_4_rest:", order_4_rest)
        assert order_4 == order_4_rest

        loader = new_loader()
        print("state_5:", _norng_state(state_5))
        loader.restore_state_rank(state_5)
        order_5_rest = [data.text for idx, data in zip(range(len(order_5)), loader)]
        print("order_5:", order_5)
        print("order_5_rest:", order_5_rest)
        assert order_5 == order_5_rest

        loader = new_loader()
        print("state_6:", _norng_state(state_6))
        loader.restore_state_rank(state_6)
        order_6_rest = [data.text for idx, data in zip(range(len(order_6)), loader)]
        print("order_6:", order_6)
        print("order_6_rest:", order_6_rest)
        assert order_6 == order_6_rest

    def test_save_restore_state_train_epochize_workers(self):
        torch.manual_seed(42)
        psi = 2
        vel = 19
        sbs = 10

        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
            seed_offset=42,
        )

        # Train mode dataset
        torch.manual_seed(42)
        loader = get_savable_loader(
            get_train_dataset(
                self.recipe_path,
                worker_config=worker_config,
                batch_size=1,
                parallel_shard_iters=psi,
                shuffle_buffer_size=sbs,
                max_samples_per_sequence=sbs,
            ),
            epochize=vel,
        )
        state_0 = loader.save_state_rank()
        order_1 = [data.text[0] for data in loader]
        state_1 = loader.save_state_rank()
        order_2 = [data.text[0] for data in loader]
        state_2 = loader.save_state_rank()
        order_3 = [data.text[0] for idx, data in zip(range(17), loader)]

        torch.manual_seed(42)
        loader = get_savable_loader(
            get_train_dataset(
                self.recipe_path,
                worker_config=worker_config,
                batch_size=1,
                parallel_shard_iters=psi,
                shuffle_buffer_size=sbs,
                max_samples_per_sequence=sbs,
            ),
            epochize=vel,
        )
        print("state_0:", _norng_state(state_0))
        loader.restore_state_rank(state_0)
        order_5 = [data.text[0] for data in loader]
        print("order_1:", order_1)
        print("order_5:", order_5)
        assert order_1 == order_5

        torch.manual_seed(42)
        loader = get_savable_loader(
            get_train_dataset(
                self.recipe_path,
                worker_config=worker_config,
                batch_size=1,
                parallel_shard_iters=psi,
                shuffle_buffer_size=sbs,
                max_samples_per_sequence=sbs,
            ),
            epochize=vel,
        )
        print("state_1:", _norng_state(state_1))
        loader.restore_state_rank(state_1)
        order_6 = [data.text[0] for data in loader]
        print("order_2:", order_2)
        print("order_6:", order_6)
        assert order_2 == order_6

        torch.manual_seed(42)
        loader = get_savable_loader(
            get_train_dataset(
                self.recipe_path,
                worker_config=worker_config,
                batch_size=1,
                parallel_shard_iters=psi,
                shuffle_buffer_size=sbs,
                max_samples_per_sequence=sbs,
            ),
            epochize=vel,
        )
        print("state_2:", _norng_state(state_2))
        loader.restore_state_rank(state_2)
        order_7 = [data.text[0] for idx, data in zip(range(17), loader)]
        print("order_3:", order_3)
        print("order_7:", order_7)
        assert order_3 == order_7

    def test_save_restore_state_val(self):
        torch.manual_seed(42)

        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Train mode dataset
        loader = get_savable_loader(
            get_val_dataset(self.recipe_path, worker_config=worker_config, batch_size=10),
        )
        state_0 = loader.save_state_rank()
        order_1 = [data.text for idx, data in zip(range(55 * 20), loader)]
        state_1 = loader.save_state_rank()
        # print("save state done")
        order_2 = [data.text for idx, data in zip(range(55 * 20), loader)]

        loader = get_savable_loader(
            get_val_dataset(self.recipe_path, worker_config=worker_config, batch_size=10),
        )
        loader.restore_state_rank(state_1)
        order_3 = [data.text for idx, data in zip(range(55 * 20), loader)]
        assert order_2 == order_3

        loader = get_savable_loader(
            get_val_dataset(self.recipe_path, worker_config=worker_config, batch_size=10),
        )
        loader.restore_state_rank(state_0)
        order_4 = [data.text for idx, data in zip(range(55 * 20), loader)]
        assert order_1 == order_4

    def test_blending_randomness(self):
        import random

        import numpy

        for num_workers in [0, 1, 2]:  # Especially also check the num_workers=0 case
            world_size = 4
            micro_batch_size = 1
            seed = 42

            configs = (
                WorkerConfig(rank=0, world_size=world_size, num_workers=num_workers),
                WorkerConfig(rank=1, world_size=world_size, num_workers=num_workers),
                WorkerConfig(rank=2, world_size=world_size, num_workers=num_workers),
            )

            all_ranks_tags = []
            for rank_config in configs:
                torch.manual_seed(seed)
                numpy.random.seed(seed)
                random.seed(seed)

                ds = get_train_dataset(
                    self.recipe_path,
                    split_part="train",
                    worker_config=rank_config,
                    batch_size=micro_batch_size,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                )
                loader = get_loader(ds)

                tags = [data.__tags__[0].get("number") for idx, data in zip(range(25), loader)]

                all_ranks_tags.append(tags)

                print(f"Tags for rank {rank_config.rank}:", tags)

            # Assert that all ranks got different data
            for i in range(len(all_ranks_tags)):
                for j in range(i + 1, len(all_ranks_tags)):
                    assert all_ranks_tags[i] != all_ranks_tags[j], (
                        f"Rank {i} and rank {j} got the same tags."
                    )

            # Delete all locals, otherwise loaders might be kept alive
            locals().clear()
            gc.collect()

    def test_slice_iter_shuffle_over_epochs(self):
        torch.manual_seed(42)

        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        def new_loader():
            return get_savable_loader(
                get_train_dataset(
                    self.recipe_path,
                    worker_config=worker_config,
                    batch_size=10,
                    parallel_shard_iters=2,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                    shuffle_over_epochs_multiplier=-1,
                ),
            )

        # Train mode dataset
        loader = new_loader()
        _ = [data.text for idx, data in zip(range(1000), loader)]

    def test_save_restore_next(self):
        torch.manual_seed(42)

        wc = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=6,
        )

        initial_loader = get_savable_loader(
            get_train_dataset(
                self.nested_recipe_path,
                worker_config=wc,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            ),
        )
        skip_initial = 9

        previous_cp = initial_loader.save_state_rank()
        print("initial_samples:")
        for i, sample in zip(range(skip_initial), initial_loader):
            print(f"sample[@{i}]: {sample.text}")
            print("previous_cp:", previous_cp)
            rst_loader = get_savable_loader(
                get_train_dataset(
                    self.nested_recipe_path,
                    worker_config=wc,
                    batch_size=1,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                ),
            )
            rst_loader.restore_state_rank(previous_cp)
            for i, rst_sample in zip(range(1), rst_loader):
                print(f"rst_sample[@{i}]: {rst_sample.text}")
            assert sample.text == rst_sample.text, f"{sample} != {rst_sample}"
            assert sample.__key__ == rst_sample.__key__, f"{sample} != {rst_sample}"
            assert sample.__restore_key__ == rst_sample.__restore_key__, f"{sample} != {rst_sample}"
            previous_cp = initial_loader.save_state_rank()

        # Iterate 10 samples, the save state and store the next 10 samples for reference.
        state_initial = initial_loader.save_state_rank()
        print("state_initial:", str(state_initial))
        initial_samples = [sample for _, sample in zip(range(20), initial_loader)]
        print(
            "initial_samples:"
            + "".join(
                f"\n [@{idx}] {sample.text}"
                for idx, sample in enumerate(initial_samples, start=skip_initial)
            )
        )

        del initial_loader
        gc.collect()

        second_loader = get_savable_loader(
            get_train_dataset(
                self.nested_recipe_path,
                worker_config=wc,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            ),
        )
        second_loader.restore_state_rank(state_initial)

        # Save the state again, to check that it is the same as the just restored state
        same_state = second_loader.save_state_rank()
        print("same_state:", same_state)
        assert same_state == state_initial

        for offset in range(10):
            try:
                # Save state and restore in next loader
                state_offset = second_loader.save_state_rank()
                # Get 1 sample from the current loader
                samples = [sample for _, sample in zip(range(1), second_loader)]
                assert len(samples) == 1
                sample = samples[0]

                # Check that the sample is the same as the initial loader's reference sample
                print(f"sample[@{offset + skip_initial}]: {sample.text}")
                try:
                    assert sample.text == initial_samples[offset].text, (
                        f"{sample} != {initial_samples[offset]}"
                    )
                    assert sample.__key__ == initial_samples[offset].__key__, (
                        f"{sample} != {initial_samples[offset]}"
                    )
                    assert sample.__restore_key__ == initial_samples[offset].__restore_key__, (
                        f"{sample} != {initial_samples[offset]}"
                    )
                except Exception as e:
                    print(
                        "samples:"
                        + f"\n [@{offset + skip_initial}] {sample.text}"
                        + "".join(
                            f"\n [@{idx}] {sample.text}"
                            for idx, sample in zip(
                                range(skip_initial + offset + 1, skip_initial + offset + 6),
                                second_loader,
                            )
                        )
                    )
                    raise ValueError(f"Failed to iterate @{offset + skip_initial} samples") from e

                # Restore state in a new loader
                ref_loader = get_savable_loader(
                    get_train_dataset(
                        self.nested_recipe_path,
                        worker_config=wc,
                        batch_size=1,
                        shuffle_buffer_size=None,
                        max_samples_per_sequence=None,
                    ),
                )
                ref_loader.restore_state_rank(state_offset)

                # Get 1 sample from the restored loader
                next_loader_samples = [sample for _, sample in zip(range(6), ref_loader)]
                assert len(next_loader_samples) == 6
                next_loader_sample = next_loader_samples[0]
                print(
                    "next_loader_samples:"
                    + f"\n [@{offset + skip_initial}] {sample.text}"
                    + "".join(
                        f"\n [@{idx}] {sample}"
                        for idx, sample in zip(
                            range(skip_initial + offset, skip_initial + offset + 6),
                            next_loader_samples,
                        )
                    )
                )
                assert next_loader_sample.text == sample.text, f"{next_loader_sample} != {sample}"
                assert next_loader_sample.__key__ == sample.__key__, (
                    f"{next_loader_sample} != {sample}"
                )
                assert next_loader_sample.__restore_key__ == sample.__restore_key__, (
                    f"{next_loader_sample} != {sample}"
                )
            except Exception as e:
                raise ValueError(f"Failed to iterate @{skip_initial}+{offset} samples") from e

    def test_dataset_absolute_nested_subset_fail(self):
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )
        ratio_recipe_path = self.dataset_path / "recipe_ratio.yaml"
        with open(ratio_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        # Absolute range on outer level should fail
                        "    subset: {range: [50, 55]}",
                        "    blend_epochized:",
                        "      - path: ds1",
                        "        tags:",
                        "          source: ds1",
                        "          number: 43",
                        "      - repetitions: 2",
                        "        path: ds2",
                        "        tags:",
                        "          source: ds2",
                        "          number: 42",
                    ]
                )
            )

        try:
            get_loader(
                get_train_dataset(
                    ratio_recipe_path,
                    worker_config=worker_config,
                    batch_size=1,
                    shuffle_buffer_size=None,
                    shuffle_over_epochs_multiplier=None,
                    parallel_shard_iters=1,
                    max_samples_per_sequence=None,
                    repeat=False,
                )
            )
            assert False, "Should have failed"
        except Exception as e:
            assert "only allowed for a leaf dataset" in str(
                e
            ) or "only use absolute subset ranges for a leaf dataset" in str(e), str(e)
            return

    def test_dataset_with_subset_end_keyword(self):
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )
        ratio_recipe_path = self.dataset_path / "recipe_ratio.yaml"
        with open(ratio_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        # Absolute range: [50, end]
                        # I.e. corresponds to sample range: [50, 55] (end is not included, so up to 54)
                        "    subset: {range: [50, end]}",
                        "    path: ds1",
                        "    tags:",
                        "      source: ds1",
                        "      number: 43",
                    ]
                )
            )

        loader = get_loader(
            get_train_dataset(
                ratio_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            )
        )

        all_numbers = [int(s.text[0]) for s in loader]

        assert all_numbers == [50, 51, 52, 53, 54], "Subset range [50, end] should be [50, 55]"

    def test_dataset_with_subset_ratio(self):
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )
        ratio_recipe_path = self.dataset_path / "recipe_ratio.yaml"
        with open(ratio_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        # 20% of the dataset will be from ds1, 80% from ds2
                        # I.e. sample range: [0.2*55, 0.8*55] = [11, 44]
                        "    subset: {range: [20%, 80%]}",
                        "    blend_epochized:",
                        "      - path: ds1",
                        "        tags:",
                        "          source: ds1",
                        "          number: 43",
                        "      - repetitions: 2",
                        "        path: ds2",
                        "        tags:",
                        "          source: ds2",
                        "          number: 42",
                    ]
                )
            )

        loader = get_loader(
            get_train_dataset(
                ratio_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            )
        )

        data = list(enumerate(loader))
        assert len(data) == 33 + 33 * 2, len(data)

        sample_counts = Counter([int(s[1].text[0]) for s in data])
        assert all(sample_counts[sample] == 0 for sample in range(11)), sample_counts
        assert all(sample_counts[sample] == 1 for sample in range(11, 44)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(44, 55)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(100, 111)), sample_counts
        assert all(sample_counts[sample] == 2 for sample in range(111, 144)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(144, 155)), sample_counts
        assert sample_counts.total() == 33 + 33 * 2, sample_counts.total()

        # Combine with subset_samples

        ratio2_recipe_path = self.dataset_path / "recipe_ratio2.yaml"
        with open(ratio2_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        # take [10, 30] from ds1, [20, 40] from ds2 and then only [20%, 80%]
                        # I.e. sample range: [14, 26], 2 * [124, 136]
                        "    subset: {range: [20%, 80%]}",
                        "    blend_epochized:",
                        "      - path: ds1",
                        "        subset: {range: [10, 30]}",
                        "        tags:",
                        "          source: ds1",
                        "          number: 43",
                        "      - repetitions: 2",
                        "        subset: {range: [20, 40]}",
                        "        path: ds2",
                        "        tags:",
                        "          source: ds2",
                        "          number: 42",
                    ]
                )
            )

        loader = get_loader(
            get_train_dataset(
                ratio2_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            )
        )

        data = list(enumerate(loader))
        assert len(data) == 12 + 12 * 2, len(data)

        sample_counts = Counter([int(s[1].text[0]) for s in data])
        assert all(sample_counts[sample] == 0 for sample in range(14)), sample_counts
        assert all(sample_counts[sample] == 1 for sample in range(14, 26)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(26, 55)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(100, 124)), sample_counts
        assert all(sample_counts[sample] == 2 for sample in range(124, 136)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(136, 155)), sample_counts
        assert sample_counts.total() == 12 + 12 * 2, sample_counts.total()

        # Combine with subset_ratio and subset_samples and nested recipe
        nested_recipe_path = self.dataset_path / "recipe_nested_subset.yaml"
        with open(nested_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    subset: {range: [0%, 50%]}",
                        "    blend_epochized:",
                        "      - path: ds3",
                        # take [30, 50] from ds3, then first 50%, resulting in samples [230, 240]
                        "        subset: {range: [30, 50]}",
                        "        tags:",
                        "          source: ds3",
                        "          number: 45",
                        "      - repetitions: 2",
                        # Inner sample range: [14, 26], 2 * [124, 136], total=12*3=36
                        # Applying subset ratio 25%-75%: [17, 23], 2*[127, 133], total=3*6=18
                        # Applying outer 50%: [17, 20], 2*[127, 130], total=3*3=9
                        # Applying repetition: 2*[17, 20], 4*[127, 130], total=2*9=18
                        "        subset: {range: [25%, 75%]}",
                        "        path: recipe_ratio2.yaml",
                    ]
                )
            )

        loader = get_loader(
            get_train_dataset(
                nested_recipe_path,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                shuffle_over_epochs_multiplier=None,
                parallel_shard_iters=1,
                max_samples_per_sequence=None,
                repeat=False,
            )
        )

        data = list(enumerate(loader))
        assert len(data) == 10 + 9 * 2, len(data)
        sample_counts = Counter([int(s[1].text[0]) for s in data])
        assert all(sample_counts[sample] == 0 for sample in range(17)), sample_counts
        assert all(sample_counts[sample] == 2 for sample in range(17, 20)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(20, 55)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(100, 127)), sample_counts
        assert all(sample_counts[sample] == 4 for sample in range(127, 130)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(130, 155)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(200, 230)), sample_counts
        assert all(sample_counts[sample] == 1 for sample in range(230, 240)), sample_counts
        assert all(sample_counts[sample] == 0 for sample in range(240, 255)), sample_counts
        assert sample_counts.total() == 10 + 9 * 2, sample_counts.total()

    def test_blend_sample_size_based_distribution(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        short_size = 2
        long_size = 50
        self.create_fixed_size_text_dataset(
            self.dataset_path / "ds_short", range(55), text_size=short_size
        )
        self.create_fixed_size_text_dataset(
            self.dataset_path / "ds_long", range(100, 155), text_size=long_size
        )

        def write_blend_recipe(path: Path, *, blend_weight_unit: str | None = None) -> None:
            lines = [
                "__module__: megatron.energon",
                "__class__: Recipe",
                "splits:",
                "  train:",
            ]
            if blend_weight_unit is not None:
                lines.append(f"    blend_weight_unit: {blend_weight_unit}")
            lines.extend(
                [
                    "    blend:",
                    "      - weight: 1",
                    "        path: ds_short",
                    "        tags:",
                    "          source: ds_short",
                    "      - weight: 1",
                    "        path: ds_long",
                    "        tags:",
                    "          source: ds_long",
                ]
            )
            with open(path, "w") as f:
                f.write("\n".join(lines))

        sample_blend_recipe_path = self.dataset_path / "recipe_sample_blend.yaml"
        sample_blend2_recipe_path = self.dataset_path / "recipe_sample_blend2.yaml"
        size_blend_recipe_path = self.dataset_path / "recipe_size_blend.yaml"
        write_blend_recipe(sample_blend_recipe_path)
        write_blend_recipe(sample_blend2_recipe_path, blend_weight_unit="samples")
        write_blend_recipe(size_blend_recipe_path, blend_weight_unit="text_chars")

        def load_samples(
            recipe_path: Path,
            task_encoder: DefaultTaskEncoder,
            n_samples: int,
            size_fn: Callable[[TextSample], int] | None,
        ):
            dataset = get_train_dataset(
                recipe_path,
                worker_config=worker_config,
                batch_size=None,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=task_encoder,
            )
            blend_dataset = get_blend_dataset(dataset)
            assert isinstance(blend_dataset, BlendDataset)
            assert blend_dataset.sample_size_fn == size_fn
            loader = get_loader(dataset)
            return list(zip(range(n_samples), loader))

        n_samples = 2000
        default_samples = load_samples(
            sample_blend_recipe_path, DefaultTaskEncoder(), n_samples, None
        )
        default2_samples = load_samples(
            sample_blend2_recipe_path, DefaultTaskEncoder(), n_samples, None
        )
        sbte = SizeBlendTaskEncoder()
        size_samples = load_samples(size_blend_recipe_path, sbte, n_samples, sbte.text_chars)

        assert default_samples == default2_samples

        def tally(samples):
            sample_counts: Counter[str] = Counter()
            size_totals: Counter[str] = Counter()
            for _, sample in samples:
                source = sample.__tags__["source"]
                sample_counts[source] += 1
                size_totals[source] += len(sample.text)
            return sample_counts, size_totals

        default_counts, default_sizes = tally(default_samples)
        size_counts, size_totals = tally(size_samples)

        default_sample_ratio = default_counts["ds_short"] / default_counts.total()
        size_sample_ratio = size_counts["ds_short"] / size_counts.total()
        default_size_ratio = default_sizes["ds_short"] / default_sizes.total()
        size_size_ratio = size_totals["ds_short"] / size_totals.total()
        assert 0.45 <= default_sample_ratio <= 0.55, default_counts
        assert default_size_ratio < 0.15, (default_sizes, default_size_ratio)
        assert 0.45 <= size_size_ratio <= 0.55, size_totals
        assert size_sample_ratio > 0.85, size_counts
        assert size_sample_ratio > default_sample_ratio + 0.15, (
            size_sample_ratio,
            default_sample_ratio,
        )

    def test_blend_sample_size_save_restore(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        short_size = 2
        long_size = 50
        self.create_fixed_size_text_dataset(
            self.dataset_path / "ds_short", range(55), text_size=short_size
        )
        self.create_fixed_size_text_dataset(
            self.dataset_path / "ds_long", range(100, 155), text_size=long_size
        )

        size_blend_recipe_path = self.dataset_path / "recipe_size_blend.yaml"
        with open(size_blend_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    blend_weight_unit: text_chars",
                        "    blend:",
                        "      - weight: 1",
                        "        path: ds_short",
                        "        tags:",
                        "          source: ds_short",
                        "      - weight: 1",
                        "        path: ds_long",
                        "        tags:",
                        "          source: ds_long",
                    ]
                )
            )

        def new_loader():
            return get_savable_loader(
                get_train_dataset(
                    size_blend_recipe_path,
                    worker_config=worker_config,
                    batch_size=None,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                    task_encoder=SizeBlendTaskEncoder(),
                ),
            )

        loader = new_loader()
        list(zip(range(20), loader))
        state = loader.save_state_rank()
        order_1 = [sample.text for _, sample in zip(range(30), loader)]

        loader = new_loader()
        loader.restore_state_rank(state)
        order_1_rest = [sample.text for _, sample in zip(range(len(order_1)), loader)]
        assert order_1 == order_1_rest

        blend_dataset = get_blend_dataset(loader.dataset.dataset)
        assert isinstance(blend_dataset, BlendDataset)
        assert blend_dataset.sample_size_fn is not None
        assert sum(blend_dataset._emitted_sizes) > 0

    def test_blend_sample_size_packing_groups(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Two packing groups of two datasets each, every dataset with its own text size.
        text_sizes = {"ds_2": 2, "ds_50": 50, "ds_10": 10, "ds_200": 200}
        for idx, (name, text_size) in enumerate(text_sizes.items()):
            self.create_fixed_size_text_dataset(
                self.dataset_path / name, range(idx * 100, idx * 100 + 55), text_size=text_size
            )

        size_blend_recipe_path = self.dataset_path / "recipe_size_blend_groups.yaml"
        lines = [
            "__module__: megatron.energon",
            "__class__: Recipe",
            "splits:",
            "  train:",
            "    blend_weight_unit: text_chars",
            "    blend:",
        ]
        for name in text_sizes:
            lines += ["      - weight: 1", f"        path: {name}"]
        size_blend_recipe_path.write_text("\n".join(lines))

        def new_loader():
            return get_savable_loader(
                get_train_dataset(
                    size_blend_recipe_path,
                    worker_config=worker_config,
                    batch_size=None,
                    packing_buffer_size=4,
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                    task_encoder=GroupedSizeBlendTaskEncoder(),
                ),
            )

        # The dataset blends use the sample metric, the group blend uses the encoded metric. Both
        # metrics assert their input type, so every dataset reaches its character share.
        loader = new_loader()
        group_blend = get_blend_dataset(loader.dataset.dataset)
        assert group_blend.sample_size_fn is not None
        assert group_blend.sample_size_fn.__func__ is GroupedSizeBlendTaskEncoder.packed_text_chars
        char_totals: Counter[int] = Counter()
        for _, pack in zip(range(2000), loader):
            assert isinstance(pack, PackedTextSample)
            for text in pack.texts:
                char_totals[len(text)] += len(text)
        for text_size in text_sizes.values():
            char_ratio = char_totals[text_size] / char_totals.total()
            assert 0.2 <= char_ratio <= 0.3, char_totals

        loader = new_loader()
        list(zip(range(20), loader))
        state = loader.save_state_rank()
        order_1 = [pack.__key__ for _, pack in zip(range(30), loader)]

        loader = new_loader()
        loader.restore_state_rank(state)
        order_1_rest = [pack.__key__ for _, pack in zip(range(len(order_1)), loader)]
        assert order_1 == order_1_rest

    def test_blend_sample_size_packing_groups_missing_metric(self):
        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)

        class MissingEncodedMetricTaskEncoder(SizeBlendTaskEncoder):
            build_packing_groups = build_pair_packing_groups

        recipe_path = self.dataset_path / "recipe_size_blend_groups.yaml"
        recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    blend_weight_unit: text_chars",
                    "    blend:",
                    "      - path: ds1",
                    "      - path: ds2",
                    "      - path: ds3",
                ]
            )
        )

        # Three datasets give two groups, so the group blend needs an encoded metric.
        with self.assertRaisesRegex(ValueError, "stage='encoded'"):
            get_train_dataset(
                recipe_path,
                worker_config=worker_config,
                batch_size=None,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=MissingEncodedMetricTaskEncoder(),
            )

    def test_s3(self):
        # Create a recipe configuration
        mixed_recipe_path = self.dataset_path / "recipe_mixed.yaml"
        with open(mixed_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    path: msc://s3test_recipe/test/dataset/nested_recipe.yaml",
                    ]
                )
            )

        with setup_s3_emulator(profile_name="s3test_recipe") as emu:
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
                ),
                epochize=10,
            )

            data = list(enumerate(train_dataset))
            assert len(data) == 10, len(data)


if __name__ == "__main__":
    unittest.main()
