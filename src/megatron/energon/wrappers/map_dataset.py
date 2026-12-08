# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import inspect
from contextlib import ExitStack
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    Generic,
    Iterator,
    Optional,
    TypeVar,
    Union,
    cast,
)

from megatron.energon.cache.base import FileStore
from megatron.energon.errors import (
    ErrorContext,
    handle_restore_errors,
)
from megatron.energon.flavors.base_dataset import RestoreKey, SavableDataset, set_sample_restore_key
from megatron.energon.worker import WorkerConfig
from megatron.energon.wrappers.base import (
    BaseWrapperDataset,
    SampleIndex,
    WrappedRestoreKey,
    get_sample_restore_key,
)

T_sample = TypeVar("T_sample")
T_sample_out = TypeVar("T_sample_out")


@dataclass(frozen=True, slots=True, kw_only=True)
class MapRestoreKey(WrappedRestoreKey):
    sample_idx: int


@dataclass(frozen=True, slots=True, kw_only=True)
class MapGenRestoreKey(MapRestoreKey):
    #: Output position within the generator for this input sample.
    gen_idx: int


class MapDataset(BaseWrapperDataset[T_sample, T_sample_out], Generic[T_sample, T_sample_out]):
    """This dataset wrapper applies a custom function to transform each sample."""

    map_fn: Callable[[T_sample], Union[T_sample_out, Generator[T_sample_out, None, None]]]
    stateless_map_fn: bool
    map_fn_skip_safe: bool
    _skip_mode: bool
    _worker_local_fields = ("_skip_mode",)
    map_fn_config: Optional[Union[Dict[str, Any], Callable[[], Dict[str, Any]]]]
    failure_tolerance: int
    #: Stores used by the mapping function and managed with its dataset lifecycle.
    auxiliary_stores: tuple[FileStore, ...] = ()
    _sample_index: SampleIndex
    _generator_sample_key: RestoreKey | None
    _generator_offset: Optional[int]
    _map_failure_handler: ErrorContext

    _savable_fields = (
        "_sample_index",
        "_generator_sample_key",
        "_generator_offset",
    )

    def __init__(
        self,
        dataset: SavableDataset[T_sample],
        map_fn: Callable[[T_sample], Union[T_sample_out, Generator[T_sample_out, None, None]]],
        *,
        stateless_map_fn: bool = False,
        map_fn_skip_safe: bool = False,
        map_fn_config: Optional[Union[Dict[str, Any], Callable[[], Dict[str, Any]]]] = None,
        failure_tolerance: int = 100,
        worker_config: WorkerConfig,
    ):
        """Construct a MapDataset.

        If this should be savable, the map_fn must only return a sample, or a generator yielding
        0 or 1 sample per input sample. Otherwise this will be broken (see `IterMapDataset`).

        Args:
            dataset: The input dataset to wrap
            map_fn: The function to apply to each sample. May raise
                :exc:`megatron.energon.SkipSample` to skip a sample. Alternatively, may return a
                generator to yield multiple or no samples.
            stateless_map_fn: If true, the map_fn is deterministic and stateless
                (thus key for random access can propagate to inner dataset). Defaults to False.
            map_fn_config: Configuration for the map_fn function. If callable, it should return the
                configuration. Defaults to None.
            failure_tolerance: The number of consecutive failures after which the dataset is considered broken. Set to 0 to disable.
            worker_config: Worker configuration.
        """
        super().__init__(dataset, worker_config=worker_config)
        self.map_fn = map_fn
        self.stateless_map_fn = stateless_map_fn
        self.map_fn_skip_safe = map_fn_skip_safe
        self.map_fn_config = map_fn_config
        self.failure_tolerance = failure_tolerance
        self._map_failure_handler = ErrorContext(
            name=f"MapDataset.{self.map_fn}",
            tolerance=failure_tolerance,
            handler=worker_config.global_error_handler,
        )

        self.reset_state_own()

    def worker_init(self) -> None:
        super().worker_init()
        for store in self.auxiliary_stores:
            store.worker_init()

    def worker_close(self) -> None:
        with ExitStack() as stack:
            stack.callback(super().worker_close)
            for store in self.auxiliary_stores:
                stack.callback(store.worker_close)

    def close(self) -> None:
        with ExitStack() as stack:
            stack.callback(super().close)
            for store in self.auxiliary_stores:
                stack.callback(store.close)

    def set_file_store_max_open_files(self, max_open_files: int) -> None:
        super().set_file_store_max_open_files(max_open_files)
        for store in self.auxiliary_stores:
            store.set_max_open_files(max_open_files)

    def reset_state_own(self) -> None:
        self._sample_index = SampleIndex(self.worker_config, src=self)
        self._generator_sample_key = None
        self._generator_offset = None
        self._skip_mode = False

    def len_worker(self, worker_idx: int | None = None) -> int:
        return self.dataset.len_worker(worker_idx)

    def set_skip_mode(self, active: bool) -> None:
        if self.map_fn_skip_safe and not inspect.isgeneratorfunction(self.map_fn):
            self.dataset.set_skip_mode(active)
        else:
            self.dataset.set_skip_mode(False)
        self._skip_mode = active

    def __iter__(self) -> Iterator[T_sample_out]:
        if self._generator_sample_key is not None:
            assert self._generator_offset is not None
            sample = self.dataset.restore_sample(self._generator_sample_key)
            # Do not increment the sample index, use previous index
            with self._sample_index.ctx(self._sample_index.current_idx - 1) as sample_idx:
                mapped_sample = self.map_fn(sample)
            assert isinstance(mapped_sample, Generator)
            assert inspect.isgeneratorfunction(self.map_fn), (
                f"Generator in {self.map_fn} but not marked as such."
            )
            target_offset = self._generator_offset
            self._generator_offset = 0
            for idx, (sample_idx, inner_sample) in enumerate(
                self._sample_index.iter_ctx(mapped_sample, sample_idx)
            ):
                # Skip other samples
                if idx >= target_offset:
                    self._generator_offset = idx + 1
                    yield set_sample_restore_key(
                        inner_sample,
                        MapGenRestoreKey(
                            sample_idx=sample_idx, gen_idx=idx, inner=self._generator_sample_key
                        ),
                    )
            self._generator_sample_key = None
            self._generator_offset = None

        for sample in self.dataset:
            if (
                self._skip_mode
                and self.map_fn_skip_safe
                and not inspect.isgeneratorfunction(self.map_fn)
            ):
                self._sample_index.skip(1)
                yield cast(T_sample_out, None)
                continue
            restore_key = get_sample_restore_key(sample)
            with self._map_failure_handler.handle_errors(
                sample,
                skip_safe=self.map_fn_skip_safe
                and (self._skip_mode or self.worker_config.logical_workers is not None),
            ):
                with self._sample_index.ctx() as sample_idx:
                    mapped_sample = self.map_fn(sample)
                if isinstance(mapped_sample, Generator):
                    assert not self.map_fn_skip_safe, "Generator in map_fn but skip_mode is active"
                    assert inspect.isgeneratorfunction(self.map_fn), (
                        f"Generator in {self.map_fn} but not marked as such."
                    )
                    self._generator_sample_key = restore_key
                    self._generator_offset = 0
                    # In case of a generator, additionally store the index of the yielded samples
                    # per input sample
                    for idx, (sample_idx, inner_sample) in enumerate(
                        self._sample_index.iter_ctx(mapped_sample, sample_idx)
                    ):
                        self._generator_offset = idx + 1
                        self._map_failure_handler.reset()
                        yield (
                            inner_sample
                            if restore_key is None
                            else set_sample_restore_key(
                                inner_sample,
                                MapGenRestoreKey(
                                    sample_idx=sample_idx, gen_idx=idx, inner=restore_key
                                ),
                            )
                        )
                    self._generator_sample_key = None
                    self._generator_offset = None
                else:
                    self._map_failure_handler.reset()
                    yield (
                        mapped_sample
                        if restore_key is None
                        else set_sample_restore_key(
                            mapped_sample, MapRestoreKey(sample_idx=sample_idx, inner=restore_key)
                        )
                    )

    def can_restore_sample(self) -> bool:
        return super().can_restore_sample() and self.stateless_map_fn

    def assert_can_restore(self) -> None:
        assert self.stateless_map_fn, (
            f"MapDataset can only restore samples if map_fn {self.map_fn} is stateless."
        )
        super().assert_can_restore()

    def restore_sample(self, restore_key: RestoreKey) -> T_sample_out:
        self.assert_can_restore()
        key = cast(MapRestoreKey, restore_key)
        inner_sample = self.dataset.restore_sample(key.inner)

        with handle_restore_errors(self.worker_config.restore_error_handler, inner_sample):
            with self._sample_index.ctx(key.sample_idx):
                mapped_sample = self.map_fn(inner_sample)
            if isinstance(key, MapGenRestoreKey):
                assert isinstance(mapped_sample, Generator)
                for idx, (_, sample) in enumerate(
                    self._sample_index.iter_ctx(mapped_sample, key.sample_idx)
                ):
                    if idx == key.gen_idx:
                        return set_sample_restore_key(sample, key)
                raise ValueError(f"Generator output {key.gen_idx} is missing for {key!r}")
            return set_sample_restore_key(mapped_sample, key)

    def config(self) -> Dict[str, Any]:
        return {
            "type": type(self).__qualname__,
            "dataset": self.dataset.config(),
            "map_fn": self._function_config(self.map_fn),
            **(
                {
                    "map_fn_config": (
                        self.map_fn_config() if callable(self.map_fn_config) else self.map_fn_config
                    )
                }
                if self.map_fn_config
                else {}
            ),
            "map_fn_stateless": self.stateless_map_fn,
        }

    def __str__(self):
        return f"MapDataset(map_fn={self.map_fn}, dataset={self.dataset})"
