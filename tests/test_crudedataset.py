# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""This module defines tests for crude datasets."""

import gc
import io
import logging
import os
import pickle
import random
import re
import shutil
import sys
import tarfile
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import List
from unittest.mock import patch

import torch
import webdataset as wds
from click.testing import CliRunner

import megatron.energon.epathlib.epath as epath_mod
from megatron.energon import (
    Batch,
    Cooker,
    DefaultTaskEncoder,
    TextSample,
    WorkerConfig,
    basic_sample_keys,
    get_loader,
    get_processing_dataset,
    get_savable_loader,
    get_train_dataset,
    get_val_dataset,
    stateless,
)
from megatron.energon.cache import ByteRangeStore, FileStore, FileStoreCachePool, Lazy
from megatron.energon.cache.base import CachePool
from megatron.energon.cli.main import prepare_media_command
from megatron.energon.decoders import SampleDecoder
from megatron.energon.edataclass import edataclass
from megatron.energon.epathlib import EPathReader
from megatron.energon.epathlib.epath import EPath
from megatron.energon.errors import reraise_exception
from megatron.energon.flavors.base_dataset import Sample
from megatron.energon.flavors.common.manifest.paths import (
    INDEX_SQLITE_FILENAME,
    MAIN_FOLDER_NAME,
)
from megatron.energon.flavors.webdataset.file_store import WebdatasetFileStore
from megatron.energon.media.extractor import MediaFilterConfig, MediaFilterStrategy
from megatron.energon.media.filesystem_prepare import prepare_filesystem_dataset
from megatron.energon.media.metadata import AVMetadata, ImageMetadata
from megatron.energon.source_info import SourceInfo
from megatron.energon.task_encoder.cooking import cooker
from megatron.energon.worker_local import thread_worker_scope
from tests.epath_s3_emulator import setup_s3_emulator


def _noise_image_bytes(size: tuple[int, int], fmt: str, seed: int) -> bytes:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(data.astype(np.uint8), "RGB")
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def _open_files_in(directory: str | os.PathLike) -> int:
    """Count the file descriptors of this process that point into the directory."""
    prefix = os.path.realpath(directory) + os.sep
    count = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        count += target.startswith(prefix)
    return count


def _metadata_description(metadata) -> str:
    if isinstance(metadata, ImageMetadata):
        return f"IMG-{metadata.width}x{metadata.height}-{metadata.format}"
    if isinstance(metadata, AVMetadata):
        if metadata.video_fps is not None:
            return f"VIDEO-{metadata.video_width}x{metadata.video_height}@{metadata.video_fps}fps-{metadata.video_duration:0.1f}s"
        elif metadata.audio_sample_rate is not None:
            return f"AUDIO-{metadata.audio_duration:0.1f}s@{metadata.audio_sample_rate}Hz"
        else:
            return "AV-UNKNOWN"
    return "UNKNOWN"


@edataclass
class LazyTextSample(Sample):
    txt: str
    next_txt: Lazy[str]


# Speed up tests significantly by reducing the torch status check interval for broken worker shutdown
try:
    torch.utils.data._utils.worker.MP_STATUS_CHECK_INTERVAL = 0.1
    torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 0.1
except AttributeError:
    pass


@edataclass
class TextBatch(Batch):
    txts: List[str]


def txt_part_filter(part: str) -> bool:
    return part == "txt"


@stateless
def cook_text(sample: dict) -> TextSample:
    # Only used with txt_part_filter, the pkl part must not be loaded
    assert "pkl" not in sample
    return TextSample(
        **basic_sample_keys(sample),
        text=f"<{sample['txt']}>",
    )


@stateless
def cook_other(sample: dict) -> TextSample:
    pkl_value = sample["pkl"]
    d = pickle.loads(pkl_value) if isinstance(pkl_value, (bytes, str)) else pkl_value
    return TextSample(
        **basic_sample_keys(sample),
        text=f"<{sample['txt']}|{d['idx']}>",
    )


@stateless
def cook_aux(sample: dict, pkl_source: FileStore, fs_source: FileStore) -> TextSample:
    # ds2 is offset by 100
    d = pkl_source.get(f"{int(sample['txt']) + 100:06d}.txt", sample)
    return TextSample(
        **basic_sample_keys(sample),
        text=f"<{sample['txt']}|aux|{d}>",
    )


@stateless
@cooker(need_primary=True)
def cook_media_metadata(sample: dict, primary: FileStore, media: FileStore) -> TextSample:
    """This cooker loads the media from the primary and auxiliary datasets and
    returns a text sample with the metadata descriptions of each."""

    # print(f"Cooking media metadata for {sample}")
    filename = sample["__sources__"][0].file_names[0]

    primary_media_metadata = primary.get_media_metadata(filename)
    aux_media_metadata = media.get_media_metadata(filename)

    return TextSample(
        **basic_sample_keys(sample),
        text="|".join(
            [
                _metadata_description(primary_media_metadata),
                _metadata_description(aux_media_metadata),
            ]
        ),
    )


class CookingTaskEncoder(DefaultTaskEncoder[TextSample, TextSample, TextBatch, TextBatch]):
    """A simple task encoder for captioning."""

    cookers = [
        Cooker(cook_text, has_tags={"crude_type": "txtpkl"}, part_filter=txt_part_filter),
        Cooker(cook_other, has_tags={"crude_type": "otherpkl"}),
        Cooker(cook_aux, has_tags={"crude_type": "aux_random_access"}),
        Cooker(cook_media_metadata, has_tags={"crude_type": "media_metadata"}),
    ]

    def batch(self, samples: List[TextSample]) -> TextBatch:
        return TextBatch.from_samples(
            samples,
            txts=[sample.text for sample in samples],
        )

    def select_samples_to_pack(self, samples):
        return [[sample] for sample in samples]

    @stateless
    def pack_selected_samples(self, samples):
        return samples[0]


@stateless
def cook_aux_filesystem_reference(
    sample: dict, pkl_source: FileStore, fs_source: FileStore
) -> TextSample:
    d = fs_source.get("aux_recipe.yaml", sample)[:25].decode()
    return TextSample(
        **basic_sample_keys(sample),
        text=f"<{sample['txt']}|aux|{d}>",
    )


@stateless
def cook_aux_byterange_reference(sample: dict, byte_source: FileStore) -> TextSample:
    byte_offset = int(sample["txt"]) % 4
    range_bytes = byte_source.get(f"bundle.bin#bytes={byte_offset}:2", sample)
    return TextSample(
        **basic_sample_keys(sample),
        text=f"<{byte_offset}|range|{range_bytes.decode()}>",
    )


class CookingTaskEncoderWithAuxFilesystemReference(CookingTaskEncoder):
    cookers = [
        Cooker(cook_aux_filesystem_reference, has_tags={"crude_type": "aux_random_access"}),
    ]


class CookingTaskEncoderWithAuxByteRangeReference(CookingTaskEncoder):
    cookers = [
        Cooker(cook_aux_byterange_reference, has_tags={"crude_type": "aux_byte_range"}),
    ]


@stateless
def cook_aux_open_files(sample: dict, pkl_source: FileStore, byte_source: FileStore) -> TextSample:
    idx = int(sample["txt"])
    # The tar files of ds3 and the blob files each hold two consecutive indices.
    d = pkl_source.get(f"{idx + 100:06d}.txt", sample)
    blob = byte_source.get(f"blob{idx // 2:02d}.bin#bytes=0:2", sample)
    open_tar_files = _open_files_in(os.path.join(pkl_source.get_path(), "parts"))
    open_blob_files = _open_files_in(byte_source.get_path())
    return TextSample(
        **basic_sample_keys(sample),
        text=f"<{idx}|{d}|{blob.decode()}|{os.getpid()}|{open_tar_files}|{open_blob_files}>",
    )


class CookingTaskEncoderWithOpenFiles(CookingTaskEncoder):
    cookers = [Cooker(cook_aux_open_files, has_tags={"crude_type": "aux_open_files"})]


@stateless
@cooker(need_cache=True, need_primary=True)
def cook_aux_primary_cache(
    sample: dict, primary: FileStore, pkl_source: FileStore, fs_source: FileStore, cache: CachePool
) -> LazyTextSample:
    # ds2 is offset by 100
    d = pkl_source.get(f"{int(sample['txt']) + 100:06d}.txt", sample)
    my_lazy_next_txt = cache.get_lazy(primary, f"{(int(sample['txt']) + 1) % 55:06d}.txt")
    return LazyTextSample(
        **basic_sample_keys(sample),
        txt=f"<{sample['txt']}|aux|{d}>",
        next_txt=my_lazy_next_txt,
    )


class LazyCookingTaskEncoder(
    DefaultTaskEncoder[LazyTextSample, LazyTextSample, TextBatch, TextBatch]
):
    # Classvar is fine here.
    decoder = SampleDecoder(image_decode="pilrgb")

    cookers = [
        Cooker(cook_aux_primary_cache, has_tags={"crude_type": "aux_random_access"}),
    ]

    def select_samples_to_pack(self, samples: List[LazyTextSample]) -> List[List[LazyTextSample]]:
        return [[sample] for sample in samples]

    @stateless
    def pack_selected_samples(self, samples: List[LazyTextSample]) -> TextSample:
        assert len(samples) == 1, f"Expected 1 sample, got {len(samples)}"
        next_txt = samples[0].next_txt.get(samples[0])
        return TextSample.derive_from(
            samples[0],
            text=samples[0].txt + "|" + next_txt,
        )

    def batch(self, samples: List[TextSample]) -> TextBatch:
        return TextBatch.from_samples(
            samples,
            txts=[sample.text for sample in samples],
        )


class LazyCookingTaskEncoderWithPostencode(
    DefaultTaskEncoder[LazyTextSample, LazyTextSample, TextBatch, TextBatch]
):
    # Classvar is fine here.
    decoder = SampleDecoder(image_decode="pilrgb")

    cookers = [
        Cooker(cook_aux_primary_cache, has_tags={"crude_type": "aux_random_access"}),
    ]

    @stateless
    def postencode_sample(self, sample: LazyTextSample) -> TextSample:
        assert isinstance(sample, LazyTextSample)
        return TextSample.derive_from(
            sample,
            text=sample.txt + "|" + sample.next_txt.get(sample),
        )

    def select_samples_to_pack(self, samples: List[LazyTextSample]) -> List[List[LazyTextSample]]:
        return [[sample] for sample in samples]

    @stateless
    def pack_selected_samples(self, samples: List[TextSample]) -> TextSample:
        assert len(samples) == 1
        return samples[0]

    def batch(self, samples: List[TextSample]) -> TextBatch:
        return TextBatch.from_samples(
            samples,
            txts=[sample.text for sample in samples],
        )


class GenericCookingTaskEncoder(DefaultTaskEncoder[TextSample, TextSample, TextBatch, TextBatch]):
    """A simple task encoder for captioning."""

    cookers = [Cooker(cook_text, part_filter=txt_part_filter)]

    def batch(self, samples: List[TextSample]) -> TextBatch:
        return TextBatch.from_samples(
            samples,
            txts=[sample.text for sample in samples],
        )


class ProcessingTaskEncoder(CookingTaskEncoder):
    """Marks every sample in the encode and post-encode stages."""

    @stateless
    def encode_sample(self, sample: TextSample) -> TextSample:
        return TextSample.derive_from(sample, text=f"enc:{sample.text}")

    @stateless
    def postencode_sample(self, sample: TextSample) -> TextSample:
        return TextSample.derive_from(sample, text=f"{sample.text}:post")


class TestDataset(unittest.TestCase):
    # Set up the test fixture
    def setUp(self):
        logging.basicConfig(stream=sys.stderr, level=logging.INFO)
        warnings.simplefilter("ignore", ResourceWarning)

        # Create a temporary directory
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_dir.name)
        # self.dataset_path = Path("./test_dataset")

        self.dataset_path.mkdir(exist_ok=True, parents=True)

        (self.dataset_path / "ds1").mkdir(exist_ok=True, parents=True)
        (self.dataset_path / "ds2").mkdir(exist_ok=True, parents=True)

        # Create a small dummy captioning dataset
        self.create_crude_text_test_dataset(self.dataset_path / "ds1", 0)
        self.create_crude_text_test_dataset(self.dataset_path / "ds2", 100)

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
                        "          crude_type: txtpkl",
                        "        shuffle_over_epochs_multiplier: 3",
                        "      - weight: 1",
                        "        path: ds2",
                        "        tags:",
                        "          source: recipe.yaml",
                        "          number: 44",
                        "          recipe: recipe",
                        "          crude_type: otherpkl",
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

        self.aux_recipe_path = self.dataset_path / "aux_recipe.yaml"
        with open(self.aux_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    path: ds1",
                        "    aux:",
                        "      pkl_source: ds2",
                        "      fs_source: filesystem://.",
                        "    tags:",
                        "      crude_type: aux_random_access",
                    ]
                )
            )

        self.multimedia_wds_path = self.dataset_path / "multimedia_wds"
        self.create_multimedia_webdataset(self.multimedia_wds_path)

        self.multimedia_fs_path = self.dataset_path / "multimedia_fs"
        self.create_multimedia_filesystem_dataset(self.multimedia_fs_path)

        self.media_recipe_path = self.dataset_path / "media_recipe.yaml"
        with open(self.media_recipe_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    path: multimedia_wds",
                        "    aux:",
                        "      media: filesystem://multimedia_fs",
                        "    tags:",
                        "      crude_type: media_metadata",
                    ]
                )
            )

        print(self.dataset_path)

    def tearDown(self):
        # Remove all temporary files
        gc.collect()
        self.temp_dir.cleanup()

    @staticmethod
    def create_crude_text_test_dataset(path: Path, offset: int, samples_per_shard: int = 10):
        """Creates a small dummy test dataset for testing purposes."""

        # Create num_samples unique captions
        (path / "parts").mkdir(exist_ok=True, parents=True)

        # Initialize the ShardWriter
        with wds.ShardWriter(
            f"{path}/parts/data-%d.tar", maxcount=samples_per_shard
        ) as shard_writer:
            for idx in range(55):
                # Write individual files to shards
                shard_writer.write(
                    {
                        "__key__": f"{idx + offset:06d}",
                        "txt": f"{idx + offset}".encode(),
                        "pkl": pickle.dumps({"idx": idx + offset}),
                    },
                )
            total_shards = shard_writer.shard

        from megatron.energon.flavors import BaseWebdatasetFactory

        BaseWebdatasetFactory.prepare_dataset(
            path,
            [f"parts/data-{{0..{total_shards - 1}}}.tar"],
            split_parts_ratio=[("train", 1.0)],
            shuffle_seed=None,
            workers=1,
            media_filter=None,
        )

        with open(path / MAIN_FOLDER_NAME / "dataset.yaml", "w") as f:
            # Keep this fixture on the legacy spelling to verify strict config compatibility.
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: CrudeWebdataset",
                        "subflavors:",
                        "  dataset.yaml: true",
                        "  number: 42",
                    ]
                )
            )

    @staticmethod
    def create_multimedia_webdataset(path: Path):
        path.mkdir(exist_ok=True, parents=True)
        (path / "parts").mkdir(exist_ok=True, parents=True)

        jpg_bytes = _noise_image_bytes((32, 16), "JPEG", seed=0)
        png_bytes = _noise_image_bytes((24, 24), "PNG", seed=1)
        video_bytes = Path("tests/data/sync_test.mp4").read_bytes()
        audio_bytes = Path("tests/data/test_audio.flac").read_bytes()

        with wds.ShardWriter(f"{path}/parts/data-%d.tar", maxcount=10) as shard_writer:
            shard_writer.write({"__key__": "image000", "jpg": jpg_bytes})
            shard_writer.write({"__key__": "image001", "png": png_bytes})
            shard_writer.write({"__key__": "audio001", "flac": audio_bytes})
            shard_writer.write({"__key__": "video001", "mp4": video_bytes})
            total_shards = shard_writer.shard

        from megatron.energon.flavors import BaseWebdatasetFactory

        BaseWebdatasetFactory.prepare_dataset(
            path,
            [f"parts/data-{{0..{total_shards - 1}}}.tar"],
            split_parts_ratio=[("train", 1.0)],
            shuffle_seed=None,
            workers=1,
            media_filter=MediaFilterConfig(strategy=MediaFilterStrategy.EXTENSION),
        )

        with open(path / MAIN_FOLDER_NAME / "dataset.yaml", "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: CrudeWebdataset",
                        "tags:",
                        "  crude_type: media_metadata",
                    ]
                )
            )

    @staticmethod
    def create_multimedia_filesystem_dataset(path: Path):
        path.mkdir(exist_ok=True, parents=True)

        (path / "image000.jpg").write_bytes(_noise_image_bytes((32, 16), "JPEG", seed=0))
        (path / "image001.png").write_bytes(_noise_image_bytes((24, 24), "PNG", seed=1))
        shutil.copyfile("tests/data/sync_test.mp4", path / "video001.mp4")
        shutil.copyfile("tests/data/test_audio.flac", path / "audio001.flac")

        prepare_filesystem_dataset(
            EPath(path), MediaFilterConfig(strategy=MediaFilterStrategy.EXTENSION), progress=False
        )

    def test_recipe(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            global_error_handler=reraise_exception,
        )

        # Train mode dataset
        torch.manual_seed(42)
        train_dataset = get_train_dataset(
            self.recipe_path,
            worker_config=worker_config,
            batch_size=3,
            task_encoder=CookingTaskEncoder(),
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
        )
        loader = get_savable_loader(
            train_dataset,
        )

        print(len(train_dataset))
        # assert len(train_dataset) == 11

        for idx, data in enumerate(loader):
            if idx >= len(train_dataset):
                break

            assert isinstance(data, TextBatch)

            print("Batch", idx)
            for txt, key in zip(data.txts, data.__key__):
                key_int = int(key.split("/")[-1])
                if key_int < 100:
                    assert txt == f"<{key_int}>"
                else:
                    assert txt == f"<{key_int}|{key_int}>"

                print(key, txt)

    def test_processing_dataset(self):
        """Cooks, encodes and post-encodes every sample exactly once across workers."""
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
            global_error_handler=reraise_exception,
        )

        def build_loader():
            return get_savable_loader(
                get_processing_dataset(
                    self.recipe_path,
                    worker_config=worker_config,
                    task_encoder=ProcessingTaskEncoder(),
                ),
            )

        loader = build_loader()
        texts = []
        states = {}
        for step, sample in enumerate(loader):
            texts.append(sample.text)
            if step in (0, 40):
                states[step] = loader.save_state_rank()

        assert sorted(texts) == sorted(
            [f"enc:<{idx}>:post" for idx in range(55)]
            + [f"enc:<{idx}|{idx}>:post" for idx in range(100, 155)]
        )

        for step, state in states.items():
            restored_loader = build_loader()
            restored_loader.restore_state_rank(state)
            assert [sample.text for sample in restored_loader] == texts[step + 1 :], (
                f"Restored after sample {step}"
            )

    def test_processing_dataset_without_cookers(self):
        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)

        with self.assertRaisesRegex(AssertionError, "no cookers registered"):
            get_processing_dataset(self.recipe_path, worker_config=worker_config)

    def test_val_dataset_without_cookers(self):
        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)

        with self.assertRaisesRegex(AssertionError, "no cookers registered"):
            get_val_dataset(self.recipe_path, batch_size=2, worker_config=worker_config)

    def test_loader(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
        )

        loader = get_savable_loader(
            get_train_dataset(
                self.recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=CookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
        )
        samples = [s.__key__ for idx, s in zip(range(100), loader)]

        print(samples)

        state = loader.save_state_rank()

        samples_after = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_after)

        loader = get_savable_loader(
            get_train_dataset(
                self.recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=CookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
        )

        loader.restore_state_rank(state)

        samples_restored = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_restored)

        assert all([a == b for a, b in zip(samples_after, samples_restored)])

    def test_aux_random_access(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
        )

        print("Initializing dataset")

        loader = get_savable_loader(
            get_train_dataset(
                self.aux_recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=CookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
        )

        print("Iterating from dataset")
        samples = [s.txts for idx, s in zip(range(100), loader)]
        for idx, txts in enumerate(samples):
            for txt in txts:
                m = re.fullmatch(r"<([0-9]*)\|aux\|([0-9]*)>", txt)
                assert m, f"Invalid aux text: {txt}"
                assert int(m.group(2)) == int(m.group(1)) + 100

        print(samples)

        state = loader.save_state_rank()

        samples_after = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_after)

        loader = get_savable_loader(
            get_train_dataset(
                self.aux_recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=CookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
        )

        loader.restore_state_rank(state)

        samples_restored = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_restored)

        assert all([a == b for a, b in zip(samples_after, samples_restored)])

    def test_dss_path(self):
        dss_dataset_name = "crude_text"
        dss_dataset_version = "v1"
        dss_dataset_root = self.dataset_path / dss_dataset_name
        dss_dataset_root.mkdir(parents=True, exist_ok=True)
        (dss_dataset_root / dss_dataset_version).symlink_to(
            self.dataset_path / "ds1",
            target_is_directory=True,
        )

        dss_recipe_path = self.dataset_path / "recipe_dss.yaml"
        dss_recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    f"    path: dss://{dss_dataset_name}@{dss_dataset_version}",
                    "    tags:",
                    "      crude_type: txtpkl",
                ]
            )
        )

        orig_env_cache_dir = os.environ.get("NVDATASET_CACHE_DIR")
        orig_mod_cache_dir = epath_mod.NVDATASET_CACHE_DIR

        try:
            os.environ["NVDATASET_CACHE_DIR"] = str(self.dataset_path)
            epath_mod.NVDATASET_CACHE_DIR = EPath(self.dataset_path)

            torch.manual_seed(42)
            worker_config = WorkerConfig(
                rank=0,
                world_size=1,
                num_workers=0,
            )

            loader = get_savable_loader(
                get_train_dataset(
                    dss_recipe_path,
                    batch_size=1,
                    worker_config=worker_config,
                    task_encoder=CookingTaskEncoder(),
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                ),
            )

            texts = [batch.txts[0] for _, batch in zip(range(3), loader)]
            assert len(texts) == 3
            assert len(set(texts)) == 3
            assert all(re.fullmatch(r"<\d+>", txt) for txt in texts)
            assert all(0 <= int(txt.removeprefix("<").removesuffix(">")) < 55 for txt in texts)
        finally:
            if orig_env_cache_dir is None:
                os.environ.pop("NVDATASET_CACHE_DIR", None)
            else:
                os.environ["NVDATASET_CACHE_DIR"] = orig_env_cache_dir
            epath_mod.NVDATASET_CACHE_DIR = orig_mod_cache_dir

    def test_aux_random_access_with_cache(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
        )

        print("Initializing dataset")

        loader = get_savable_loader(
            get_train_dataset(
                self.aux_recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=LazyCookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
            cache_pool=FileStoreCachePool(
                parent_cache_dir=self.dataset_path / "cache",
                num_workers=1,
            ),
        )

        print("Iterating from dataset")
        samples = [s.txts for idx, s in zip(range(100), loader)]
        for idx, txts in enumerate(samples):
            for txt in txts:
                m = re.fullmatch(r"<([0-9]*)\|aux\|([0-9]*)>\|([0-9]*)", txt)
                assert m, f"Invalid aux text: {txt}"
                assert int(m.group(2)) == int(m.group(1)) + 100
                assert int(m.group(3)) == (int(m.group(1)) + 1) % 55

        print(samples)

        state = loader.save_state_rank()

        samples_after = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_after)

        loader = get_savable_loader(
            get_train_dataset(
                self.aux_recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=CookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
            cache_pool=FileStoreCachePool(
                parent_cache_dir=self.dataset_path / "cache",
                num_workers=1,
            ),
        )

        loader.restore_state_rank(state)

        samples_restored = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_restored)

        assert all([a == b for a, b in zip(samples_after, samples_restored)])

    def test_aux_random_access_with_cache_and_postencode(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
        )

        print("Initializing dataset")

        loader = get_savable_loader(
            get_train_dataset(
                self.aux_recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=LazyCookingTaskEncoderWithPostencode(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
            cache_pool=FileStoreCachePool(
                parent_cache_dir=self.dataset_path / "cache",
                num_workers=1,
            ),
        )

        print("Iterating from dataset")
        samples = [s.txts for idx, s in zip(range(100), loader)]
        for idx, txts in enumerate(samples):
            for txt in txts:
                m = re.fullmatch(r"<([0-9]*)\|aux\|([0-9]*)>\|([0-9]*)", txt)
                assert m, f"Invalid aux text: {txt}"
                assert int(m.group(2)) == int(m.group(1)) + 100
                assert int(m.group(3)) == (int(m.group(1)) + 1) % 55

        print(samples)

        state = loader.save_state_rank()

        samples_after = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_after)

        loader = get_savable_loader(
            get_train_dataset(
                self.aux_recipe_path,
                batch_size=2,
                worker_config=worker_config,
                task_encoder=LazyCookingTaskEncoderWithPostencode(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                packing_buffer_size=2,
            ),
            cache_pool=FileStoreCachePool(
                parent_cache_dir=self.dataset_path / "cache",
                num_workers=1,
            ),
        )

        loader.restore_state_rank(state)

        samples_restored = [s.__key__ for idx, s in zip(range(100, 200), loader)]
        print(samples_restored)

        assert all([a == b for a, b in zip(samples_after, samples_restored)])

        # Verify that the sources are correct
        sample_src_check = [s.__sources__ for idx, s in zip(range(1), loader)][0]
        print(sample_src_check)
        # NOTE: Auxiliary sources have string as index, not int
        assert sample_src_check == (
            # Primary source for the sample, reading all source files
            SourceInfo(
                dataset_path=EPath(self.dataset_path / "ds1"),
                index=21,
                shard_name="parts/data-2.tar",
                file_names=("000021.pkl", "000021.txt"),
            ),
            # Auxiliary source for the sample, reading from ds2
            SourceInfo(
                dataset_path=EPath(self.dataset_path / "ds2"),
                index="000121.txt",
                shard_name="parts/data-2.tar",
                file_names=("000121.txt",),
            ),
            # Auxiliary source for the sample, reading from ds1, but next sample
            SourceInfo(
                dataset_path=EPath(self.dataset_path / "ds1"),
                index="000022.txt",
                shard_name="parts/data-2.tar",
                file_names=("000022.txt",),
            ),
            SourceInfo(
                dataset_path=EPath(self.dataset_path / "ds1"),
                index=11,
                shard_name="parts/data-1.tar",
                file_names=("000011.pkl", "000011.txt"),
            ),
            SourceInfo(
                dataset_path=EPath(self.dataset_path / "ds2"),
                index="000111.txt",
                shard_name="parts/data-1.tar",
                file_names=("000111.txt",),
            ),
            SourceInfo(
                dataset_path=EPath(self.dataset_path / "ds1"),
                index="000012.txt",
                shard_name="parts/data-1.tar",
                file_names=("000012.txt",),
            ),
        )

    def test_aux_filesystem_reference(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
        )

        loader = get_savable_loader(
            get_train_dataset(
                self.aux_recipe_path,
                batch_size=1,
                worker_config=worker_config,
                task_encoder=CookingTaskEncoderWithAuxFilesystemReference(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            ),
        )

        sample = next(iter(loader))

        assert sample.txts[0].endswith("|aux|__module__: megatron.ener>")

    def test_byte_range_store(self):
        blob_path = self.dataset_path / "byte_blobs"
        blob_path.mkdir()
        (blob_path / "bundle.bin").write_bytes(b"0123456789abcdef")

        store = ByteRangeStore(blob_path)
        self.addCleanup(store.close)
        assert store.get("bundle.bin#bytes=2:4") == b"2345"
        assert store.read_range("bundle.bin", 6, 3) == b"678"

        sample = {}
        assert store.read_range("bundle.bin", 1, 2, sample=sample) == b"12"
        assert sample["__sources__"] == (
            SourceInfo(
                dataset_path=EPath(blob_path),
                index="bundle.bin#bytes=1:2",
                shard_name=str(EPath(blob_path / "bundle.bin")),
                file_names=("bundle.bin#bytes=1:2",),
            ),
        )

        cache_pool = FileStoreCachePool(parent_cache_dir=self.dataset_path / "cache", num_workers=1)
        try:
            assert cache_pool.get_lazy(store, "bundle.bin#bytes=4:4").get() == b"4567"
        finally:
            cache_pool.close()

        with self.assertRaises(AssertionError):
            store.read_range("bundle.bin", -1, 1)
        assert store.read_range("bundle.bin", 1, 0) == b""
        with self.assertRaises(FileNotFoundError):
            store.read_range("missing.bin", 0, 0)
        with self.assertRaises(ValueError):
            store.read_range("../outside.bin", 0, 1)
        with self.assertRaises(IOError):
            store.read_range("bundle.bin", 15, 2)

    def test_byte_range_store_reuses_readers_until_eviction_or_close(self):
        root = EPath(self.dataset_path)
        (root / "first.bin").write_bytes(b"abcdef")
        (root / "second.bin").write_bytes(b"123456")
        store = ByteRangeStore(root, max_open_files=1)
        self.addCleanup(store.close)
        with patch.object(root.fs, "open", wraps=root.fs.open) as opened:
            assert store.read_range("first.bin", 0, 2) == b"ab"
            assert store.get("first.bin#bytes=3:2") == b"de"
            assert opened.call_count == 1

            with thread_worker_scope():
                assert store.read_range("first.bin", 1, 2) == b"bc"
                store.worker_close()
            assert store.read_range("first.bin", 4, 2) == b"ef"
            assert opened.call_count == 2

            assert store.read_range("second.bin", 1, 2) == b"23"
            assert store.read_range("first.bin", 0, 2) == b"ab"
            assert opened.call_count == 4

            store.close()
            assert store.read_range("first.bin", 0, 2) == b"ab"
            assert opened.call_count == 5

    def test_byte_range_store_keeps_active_reads_open(self):
        root = EPath(self.dataset_path)
        (root / "first.bin").write_bytes(b"abcdef")
        (root / "second.bin").write_bytes(b"123456")
        store = ByteRangeStore(root, max_open_files=1)
        self.addCleanup(store.close)
        read_at = EPathReader.read_at

        for close_store in (False, True):
            with self.subTest(close_store=close_store):
                started, resume = Event(), Event()
                active = []

                def pause_read(reader, offset, size):
                    if offset == 1:
                        active.append(reader)
                        started.set()
                        assert resume.wait(5), "Timed out waiting to finish the range read"
                    return read_at(reader, offset, size)

                with (
                    patch.object(EPathReader, "read_at", pause_read),
                    ThreadPoolExecutor(max_workers=1) as executor,
                ):
                    first = executor.submit(store.read_range, "first.bin", 1, 2)
                    try:
                        assert started.wait(5), "Timed out waiting for the range read"
                        if close_store:
                            store.close()
                        else:
                            assert store.read_range("second.bin", 0, 2) == b"12"
                        assert not active[0].closed
                    finally:
                        resume.set()
                    assert first.result(timeout=5) == b"bc"
                    assert active[0].closed

    def test_byte_range_cache_open_does_not_block_other_files(self):
        root = EPath(self.dataset_path)
        (root / "slow.bin").write_bytes(b"abc")
        (root / "cached.bin").write_bytes(b"xyz")
        store = ByteRangeStore(root)
        self.addCleanup(store.close)
        self.assertEqual(store.read_range("cached.bin", 0, 1), b"x")
        opening, resume = Event(), Event()
        original_open = root.fs.open

        def open_file(path, *args, **kwargs):
            if path.endswith("/slow.bin"):
                opening.set()
                if not resume.wait(10):
                    raise TimeoutError("Timed out waiting to open slow.bin")
            return original_open(path, *args, **kwargs)

        with (
            patch.object(root.fs, "open", side_effect=open_file) as opened,
            ThreadPoolExecutor(3) as threads,
        ):
            first = threads.submit(store.read_range, "slow.bin", 0, 1)
            try:
                self.assertTrue(opening.wait(5))
                second = threads.submit(store.read_range, "slow.bin", 1, 1)
                cached = threads.submit(store.read_range, "cached.bin", 1, 1)
                self.assertEqual(cached.result(5), b"y")
            finally:
                resume.set()
            self.assertEqual(first.result(5), b"a")
            self.assertEqual(second.result(5), b"b")
            opened.assert_called_once()

    def test_webdataset_file_store_reuses_readers_until_eviction_or_worker_close(self):
        root = EPath(self.dataset_path / "ds2")
        store = WebdatasetFileStore(root, max_open_files=1)
        self.addCleanup(store.close)
        with patch.object(root.fs, "open", wraps=root.fs.open) as opened:
            # Each tar file of ds2 holds ten samples, the first one holds 000100 to 000109.
            assert store.get("000100.txt") == b"100"
            assert store.get("000105.pkl") == pickle.dumps({"idx": 105})
            assert opened.call_count == 1

            assert store.get("000110.txt") == b"110"
            assert store.get("000101.txt") == b"101"
            assert opened.call_count == 3

            store.worker_close()
            assert store.get("000101.txt") == b"101"
            assert opened.call_count == 4

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"), "Needs /proc/self/fd")
    def test_webdataset_file_store_shares_readers_across_threads(self):
        root = EPath(self.dataset_path / "ds2")
        parts = self.dataset_path / "ds2" / "parts"
        tar_paths = sorted(parts.glob("*.tar"))
        expected = {}
        for tar_path in tar_paths:
            with tarfile.open(tar_path) as tar:
                for member in tar:
                    expected[member.name] = tar.extractfile(member).read()
        keys = sorted(expected) * 4
        random.Random(0).shuffle(keys)

        for max_open_files in (len(tar_paths), 2):
            with self.subTest(max_open_files=max_open_files):
                store = WebdatasetFileStore(root, max_open_files=max_open_files)
                self.addCleanup(store.close)
                with (
                    patch.object(root.fs, "open", wraps=root.fs.open) as opened,
                    ThreadPoolExecutor(8) as threads,
                ):
                    results = list(threads.map(store.get, keys))
                assert results == [expected[key] for key in keys]
                if max_open_files == len(tar_paths):
                    # Without evictions, each tar file is opened once, even by concurrent reads.
                    assert opened.call_count == len(tar_paths)
                assert _open_files_in(parts) <= max_open_files

                # Lowering the limit closes the least recently used readers right away.
                store.set_max_open_files(1)
                assert _open_files_in(parts) == 1
                with self.assertRaises(ValueError):
                    store.set_max_open_files(0)

                store.close()
                assert _open_files_in(parts) == 0

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"), "Needs /proc/self/fd")
    def test_loader_file_store_max_open_files(self):
        # 28 tar files and 28 blob files, each holding two consecutive indices of ds1.
        self.create_crude_text_test_dataset(self.dataset_path / "ds3", 100, samples_per_shard=2)
        blob_path = self.dataset_path / "blobs"
        blob_path.mkdir()
        for blob_idx in range(28):
            (blob_path / f"blob{blob_idx:02d}.bin").write_bytes(f"{blob_idx:02d}".encode())
        recipe_path = self.dataset_path / "aux_open_files_recipe.yaml"
        recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: ds1",
                    "    aux:",
                    "      pkl_source: ds3",
                    "      byte_source: byterange://blobs",
                    "    tags:",
                    "      crude_type: aux_open_files",
                ]
            )
        )

        def get_dataset():
            return get_train_dataset(
                recipe_path,
                batch_size=2,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=2),
                task_encoder=CookingTaskEncoderWithOpenFiles(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            )

        with get_dataset() as dataset:
            for value in (0, -1, True, 1.5):
                with self.subTest(file_store_max_open_files=value):
                    with self.assertRaises(ValueError):
                        get_loader(dataset, file_store_max_open_files=value)
                    with self.assertRaises(ValueError):
                        get_savable_loader(dataset, file_store_max_open_files=value)

        for get_loader_fn, worker_type, max_open_files in (
            (get_loader, "fork", 2),
            (get_savable_loader, "fork", None),
            (get_savable_loader, "fork", 16),
            (get_savable_loader, "thread", 2),
        ):
            with self.subTest(
                get_loader=get_loader_fn.__name__,
                worker_type=worker_type,
                max_open_files=max_open_files,
            ):
                kwargs = {"file_store_max_open_files": max_open_files} if max_open_files else {}
                if worker_type == "thread":
                    kwargs["worker_type"] = "thread"
                # Per process: the files read from, and the most files open after a lookup.
                files_read, max_open = {}, {}
                with get_loader_fn(get_dataset(), **kwargs) as loader:
                    # Each worker yields 15 batches of two, more than its 27 or 28 samples.
                    for _, batch in zip(range(30), loader):
                        for txt in batch.txts:
                            idx, aux, blob, pid, tars, blobs = map(int, txt[1:-1].split("|"))
                            assert aux == idx + 100 and blob == idx // 2, txt
                            files_read.setdefault(pid, set()).add(blob)
                            max_tars, max_blobs = max_open.get(pid, (0, 0))
                            max_open[pid] = (max(max_tars, tars), max(max_blobs, blobs))
                assert _open_files_in(self.dataset_path / "ds3" / "parts") == 0
                assert _open_files_in(blob_path) == 0

                if worker_type == "thread":
                    # The workers share this process, and another worker may be opening a file.
                    assert list(max_open) == [os.getpid()]
                    assert all(count <= 2 * max_open_files + 1 for count in max_open[os.getpid()])
                else:
                    assert len(max_open) == 2 and os.getpid() not in max_open
                    for pid, (tars, blobs) in max_open.items():
                        assert len(files_read[pid]) > 8
                        expected = min(max_open_files or 8, len(files_read[pid]))
                        assert tars == blobs == expected, (tars, blobs, expected)

    def test_aux_byterange_reference(self):
        blob_path = self.dataset_path / "byte_blobs"
        blob_path.mkdir()
        (blob_path / "bundle.bin").write_bytes(b"abcdef")

        recipe_path = self.dataset_path / "byte_range_recipe.yaml"
        recipe_path.write_text(
            "\n".join(
                [
                    "__module__: megatron.energon",
                    "__class__: Recipe",
                    "splits:",
                    "  train:",
                    "    path: ds1",
                    "    aux:",
                    "      byte_source: byterange://byte_blobs",
                    "    tags:",
                    "      crude_type: aux_byte_range",
                ]
            ),
            encoding="utf-8",
        )

        loader = get_savable_loader(
            get_train_dataset(
                recipe_path,
                batch_size=1,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
                task_encoder=CookingTaskEncoderWithAuxByteRangeReference(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            ),
        )

        for _, sample in zip(range(10), loader):
            byte_offset = int(sample.txts[0][1 : sample.txts[0].index("|")])
            expected = "abcdef"[byte_offset : byte_offset + 2]
            assert sample.txts[0] == f"<{byte_offset}|range|{expected}>", sample.txts[0]

    def test_aux_msc(self):
        """Recipe aux supports msc:// and filesystem+msc:// (issue #211). Same aux keys as aux_recipe.yaml, ds2 and fs content uploaded to S3."""
        with setup_s3_emulator(profile_name="s3test_aux_msc") as emu:
            recipe_path = self.dataset_path / "aux_recipe_msc.yaml"
            with open(recipe_path, "w") as f:
                f.write(
                    "\n".join(
                        [
                            "__module__: megatron.energon",
                            "__class__: Recipe",
                            "splits:",
                            "  train:",
                            "    path: ds1",
                            "    aux:",
                            "      pkl_source: msc://s3test_aux_msc/bucket/ds2",
                            "      fs_source: filesystem+msc://s3test_aux_msc/bucket",
                            "    tags:",
                            "      crude_type: aux_random_access",
                        ]
                    )
                )
            mds_rel_path = self.dataset_path / "aux_recipe_msc_rel.yaml"
            with open(mds_rel_path, "w") as f:
                f.write(
                    "\n".join(
                        [
                            "__module__: megatron.energon",
                            "__class__: Recipe",
                            "splits:",
                            "  train:",
                            "    path: ds1",
                            "    aux:",
                            "      pkl_source: ./ds2",
                            "      fs_source: filesystem://./",
                            "    tags:",
                            "      crude_type: aux_random_access",
                        ]
                    )
                )
            emu.add_file(self.dataset_path, "bucket")

            torch.manual_seed(42)
            loader = get_savable_loader(
                get_train_dataset(
                    recipe_path,
                    batch_size=1,
                    worker_config=WorkerConfig(
                        rank=0,
                        world_size=1,
                        num_workers=0,
                    ),
                    task_encoder=CookingTaskEncoderWithAuxFilesystemReference(),
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                ),
            )
            sample = next(iter(loader))
            assert sample.txts[0].endswith("|aux|__module__: megatron.ener>")

            torch.manual_seed(42)
            loader = get_savable_loader(
                get_train_dataset(
                    "msc://s3test_aux_msc/bucket/aux_recipe_msc_rel.yaml",
                    batch_size=1,
                    worker_config=WorkerConfig(
                        rank=0,
                        world_size=1,
                        num_workers=0,
                    ),
                    task_encoder=CookingTaskEncoderWithAuxFilesystemReference(),
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                ),
            )
            sample = next(iter(loader))
            assert sample.txts[0].endswith("|aux|__module__: megatron.ener>")

    def test_media_metadata_webdataset(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
        )

        loader = get_savable_loader(
            get_train_dataset(
                self.media_recipe_path,
                batch_size=1,
                worker_config=worker_config,
                task_encoder=CookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            )
        )

        descriptions = []
        for _, batch in zip(range(4), loader):
            descriptions.extend(batch.txts)

        # from pprint import pprint
        # pprint(descriptions, indent=4)

        # The descriptions are like "A|B", where A is the format
        # in the WebDataset and B is the format in the auxiliary dataset.

        assert descriptions == [
            "IMG-32x16-JPEG|IMG-32x16-JPEG",
            "IMG-24x24-PNG|IMG-24x24-PNG",
            "AUDIO-10.0s@32000Hz|AUDIO-10.0s@32000Hz",
            "VIDEO-192x108@30.0fps-63.0s|VIDEO-192x108@30.0fps-63.0s",
        ]

    def test_prepare_dataset_s3_cmdline(self):
        """Tar shards live on S3 (emulator); `energon prepare` writes `.nv-meta` to the same prefix."""
        bucket = "energon-prepare-s3-cmdline-media-metadata"
        profile_name = "s3test_dataset_prepare_cmdline_media_metadata"
        with setup_s3_emulator(profile_name=profile_name) as state:
            state.create_bucket(bucket)
            state.add_file(self.multimedia_fs_path, dst=f"{bucket}/multimedia_fs/")
            state.add_file(self.multimedia_wds_path, dst=f"{bucket}/multimedia_wds/")
            s3_root = EPath(f"msc://{profile_name}/{bucket}")
            info_path = s3_root / "multimedia_fs" / MAIN_FOLDER_NAME / INDEX_SQLITE_FILENAME
            # assert not info_path.is_file(), f"index.sqlite already exists: {info_path}"
            print(f"S3 root: {s3_root}")
            runner = CliRunner()
            result = runner.invoke(
                prepare_media_command,
                [
                    str(s3_root / "multimedia_fs"),
                    "--num-workers",
                    "2",
                    "--media-metadata-by-extension",
                ],
                catch_exceptions=False,
            )
            print(result.stdout)
            assert result.exit_code == 0, result.stdout
            assert "Done" in result.stdout, result.stdout
            assert info_path.is_file(), f"missing {info_path}"

            print("Done preparing media metadata, iterating now")

            state.put_object(
                bucket,
                "s3_media_recipe.yaml",
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: Recipe",
                        "splits:",
                        "  train:",
                        "    path: multimedia_wds",
                        "    aux:",
                        f"      media: filesystem+msc://{profile_name}/{bucket}/multimedia_fs",
                        "    tags:",
                        "      crude_type: media_metadata",
                    ]
                ).encode("utf-8"),
            )

            # Iterate over the new dataset
            worker_config = WorkerConfig(
                rank=0,
                world_size=1,
                num_workers=0,
            )

            loader = get_savable_loader(
                get_train_dataset(
                    s3_root / "s3_media_recipe.yaml",
                    batch_size=1,
                    worker_config=worker_config,
                    task_encoder=CookingTaskEncoder(),
                    shuffle_buffer_size=None,
                    max_samples_per_sequence=None,
                )
            )

            descriptions = []
            for _, batch in zip(range(4), loader):
                descriptions.extend(batch.txts)

            # from pprint import pprint
            # pprint(descriptions, indent=4)

            # The descriptions are like "A|B", where A is the format
            # in the WebDataset and B is the format in the auxiliary dataset.

            assert descriptions == [
                "IMG-32x16-JPEG|IMG-32x16-JPEG",
                "IMG-24x24-PNG|IMG-24x24-PNG",
                "AUDIO-10.0s@32000Hz|AUDIO-10.0s@32000Hz",
                "VIDEO-192x108@30.0fps-63.0s|VIDEO-192x108@30.0fps-63.0s",
            ]

    def test_nomds(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
        )

        loader = get_savable_loader(
            get_train_dataset(
                self.dataset_path / "ds1",
                batch_size=2,
                worker_config=worker_config,
                task_encoder=GenericCookingTaskEncoder(),
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
            ),
        )
        samples = [s.__key__ for idx, s in zip(range(100), loader)]

        print(samples)
        assert len(samples) == 100


if __name__ == "__main__":
    unittest.main()
