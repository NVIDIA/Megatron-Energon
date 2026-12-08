# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

from inspect import isabstract
from typing import Literal, Optional, TypeVar

from megatron.energon.cache import CachePool
from megatron.energon.dataloader import (
    DataLoader,
    DataLoaderWorker,
    ForkDataLoaderWorker,
    ThreadDataLoaderWorker,
)
from megatron.energon.deprecation import warn_deprecated
from megatron.energon.flavors import SavableDataset
from megatron.energon.worker import WorkerConfig
from megatron.energon.wrappers.gc_dataset import GC_DEFAULT_EVERY_N_ITER

T = TypeVar("T")


def get_savable_loader(
    dataset: SavableDataset[T],
    *,
    worker_config: Optional[WorkerConfig] = None,
    epochize: int | None = None,
    limit: int | None = None,
    worker_type: Literal["fork", "thread"] | type[DataLoaderWorker] = "fork",
    gc_freeze_at_start: bool = True,
    gc_collect_every_n_steps: int = GC_DEFAULT_EVERY_N_ITER,
    prefetch_factor: int = 2,
    cache_pool: Optional[CachePool] = None,
    file_store_max_open_files: int | None = None,
    watchdog_timeout_seconds: Optional[float] = 60,
    watchdog_initial_timeout_seconds: Optional[float] = None,
    fail_on_timeout: bool = False,
    worker_request_timeout: float | None = 60,
    worker_shutdown_timeout: float | None = None,
    pin_memory: bool = True,
) -> DataLoader[T]:
    """

    Get a dataloader for the given dataset.

    Args:
        dataset: The dataset to create a loader for.
        epochize: Positive output budget per rank; continue the source on the next pass.
        limit: Positive output budget per rank; reset the source when the pass completes.
        worker_config: Deprecated. Please pass this to the dataset instead.
        worker_type: Use "fork" (default) for processes, "thread" for threads, or a concrete
            worker class. Set ``WorkerConfig.num_workers=0`` to iterate in the calling process.
        gc_freeze_at_start: If True, the garbage collector is frozen at the start of the loader.
        gc_collect_every_n_steps: The number of steps after which the garbage collector is called.
        prefetch_factor: Number of pending samples per worker. Use zero for recipe migration.
            Savable datasets without deterministic sample restoration use zero automatically.
        cache_pool: If set, the cache pool to use for the dataset.
        file_store_max_open_files: If set, limits the files each file store of the dataset keeps
            open per worker, e.g. the tar files of an auxiliary WebDataset. If None, the stores
            keep their own limit, eight by default.
        watchdog_timeout_seconds: The timeout in seconds. If None, the watchdog is disabled.
        watchdog_initial_timeout_seconds: The initial timeout in seconds. If None, the timeout is the same as watchdog_timeout_seconds.
        fail_on_timeout: If True, stops the whole process upon timeout, after printing a stack trace.
        worker_request_timeout: Seconds to wait for an asynchronous startup or checkpoint request.
            Set to None to wait without a deadline.
        worker_shutdown_timeout: Seconds to allow in-flight work and cleanup during shutdown.
            The built-in async workers use a 15-second grace period by default.
        pin_memory: If True, the data iterated by the dataset is pinned to memory, such that it can be quickly used by CUDA.

    Returns:
        The instantiated :class:`megatron.energon.DataLoader`, yielding batches from the dataset.
    """
    if worker_config is not None:
        if worker_config != dataset.worker_config:
            raise AssertionError(
                "The worker_config passed to get_savable_loader() does not match the one of the dataset. "
                "Also note, it is deprecated to pass one to get_savable_loader() and it will have no effect."
            )
        else:
            warn_deprecated(
                "Passing a worker_config to get_savable_loader() is deprecated and will have no effect."
            )

    if worker_type == "fork":
        worker_type = ForkDataLoaderWorker
    elif worker_type == "thread":
        worker_type = ThreadDataLoaderWorker
    elif (
        not isinstance(worker_type, type)
        or not issubclass(worker_type, DataLoaderWorker)
        or isabstract(worker_type)
    ):
        raise ValueError(f"Invalid worker type: {worker_type}")
    if dataset.worker_config.num_workers == 0:
        prefetch_factor = 1
        pin_memory_arg = None
    else:
        if not dataset.can_restore_sample():
            prefetch_factor = 0
        pin_memory_arg = "automatic" if pin_memory else None

    loader = DataLoader(
        dataset,
        prefetch_factor=prefetch_factor,
        epochize=epochize,
        limit=limit,
        worker_type=worker_type,
        cache_pool=cache_pool,
        file_store_max_open_files=file_store_max_open_files,
        gc_collect_every_n_steps=gc_collect_every_n_steps,
        gc_freeze_at_start=gc_freeze_at_start,
        watchdog_timeout_seconds=watchdog_timeout_seconds,
        watchdog_initial_timeout_seconds=watchdog_initial_timeout_seconds,
        fail_on_timeout=fail_on_timeout,
        worker_request_timeout=worker_request_timeout,
        worker_shutdown_timeout=worker_shutdown_timeout,
        pin_memory=pin_memory_arg,
    )
    loader._config_pin_memory = pin_memory
    return loader


def get_loader(
    dataset: SavableDataset[T],
    *,
    worker_config: Optional[WorkerConfig] = None,
    epochize: int | None = None,
    limit: int | None = None,
    prefetch_factor: int = 2,
    cache_pool: Optional[CachePool] = None,
    file_store_max_open_files: int | None = None,
    watchdog_timeout_seconds: Optional[float] = 60,
    watchdog_initial_timeout_seconds: Optional[float] = None,
    fail_on_timeout: bool = False,
    worker_request_timeout: float | None = 60,
    worker_shutdown_timeout: float | None = None,
) -> DataLoader[T]:
    """
    Get a dataloader for the given dataset.

    Args:
        dataset: The dataset to create a loader for.
        epochize: Positive output budget per rank; continue the source on the next pass.
        limit: Positive output budget per rank; reset the source when the pass completes.
        worker_config: Deprecated. Please pass this to the dataset instead.
        cache_pool: If set, the cache pool to use for the dataset.
        file_store_max_open_files: If set, limits the files each file store of the dataset keeps
            open per worker, e.g. the tar files of an auxiliary WebDataset. If None, the stores
            keep their own limit, eight by default.
        watchdog_timeout_seconds: The timeout in seconds. If None, the watchdog is disabled.
        watchdog_initial_timeout_seconds: The initial timeout in seconds. If None, the timeout is the same as watchdog_timeout_seconds.
        fail_on_timeout: If True, stops the whole process upon timeout, after printing a stack trace.
        worker_request_timeout: Seconds to wait for an asynchronous startup or checkpoint request.
            Set to None to wait without a deadline.
        worker_shutdown_timeout: Seconds to allow in-flight work and cleanup during shutdown.
            The built-in async workers use a 15-second grace period by default.

    Returns:
        The instantiated :class:`DataLoader`, yielding batches from the dataset.
    """
    if worker_config is not None:
        if worker_config != dataset.worker_config:
            raise AssertionError(
                "The worker_config passed to get_loader() does not match the one of the dataset. "
                "Also note, it is deprecated to pass one to get_loader() and it will have no effect."
            )
        else:
            warn_deprecated(
                "Passing a worker_config to get_loader() is deprecated and will have no effect."
            )

    if dataset.worker_config.num_workers == 0:
        prefetch_factor = 1
        pin_memory = None
    else:
        pin_memory = "automatic"

    return DataLoader(
        dataset,
        prefetch_factor=prefetch_factor,
        epochize=epochize,
        limit=limit,
        cache_pool=cache_pool,
        file_store_max_open_files=file_store_max_open_files,
        watchdog_timeout_seconds=watchdog_timeout_seconds,
        watchdog_initial_timeout_seconds=watchdog_initial_timeout_seconds,
        fail_on_timeout=fail_on_timeout,
        worker_request_timeout=worker_request_timeout,
        worker_shutdown_timeout=worker_shutdown_timeout,
        pin_memory=pin_memory,
    )
