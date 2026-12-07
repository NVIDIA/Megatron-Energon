# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path as PathlibPath
from pathlib import PurePosixPath
from typing import (
    TYPE_CHECKING,
    BinaryIO,
    Generator,
    Literal,
    Optional,
    TextIO,
    Tuple,
    Union,
    overload,
)

import multistorageclient as msc

from megatron.energon.deprecation import warn_deprecated
from megatron.energon.epathlib.metadata_snapshot import active_capture, active_snapshot
from megatron.energon.epathlib.reader import DEFAULT_READ_WINDOW_SIZE, EPathReader

if TYPE_CHECKING:
    from megatron.energon.epathlib.mapped_array import EPathMappedArray

try:
    from multistorageclient.config import RESERVED_POSIX_PROFILE_NAME

    DEFAULT_PROFILE_NAME = RESERVED_POSIX_PROFILE_NAME
except ImportError:
    DEFAULT_PROFILE_NAME = "default"


class EPath:
    """EPath work much like pathlib.Path but does support local as well as remote file systems.
    To initialize a remote path, prepend the path with "msc://" to use the Multi-Storage Client (MSC).
    For example:

        EPath("msc://profilename/my_datasets/webdataset-000.tar")

    You will need to have your MSC configuration (~/.msc_config.yaml) set up to access the object stores
    or use your rclone configuration. See https://nvidia.github.io/multi-storage-client/config/index.html
    for more information.
    """

    __slots__ = ("internal_path", "profile", "fs")

    # The path without the protocol/profile. Can also be in S3 for example
    internal_path: PurePosixPath
    # The profile used to access the file system
    profile: str
    # The file system
    fs: msc.StorageClient

    def __init__(
        self,
        initial_path: Union[str, "EPath", PathlibPath],
    ) -> None:
        if isinstance(initial_path, EPath):
            self.internal_path = initial_path.internal_path
            self.profile = initial_path.profile
            self.fs = initial_path.fs
        else:
            if isinstance(initial_path, PathlibPath):
                path = str(initial_path.absolute())
                profile = DEFAULT_PROFILE_NAME
            else:
                protocol, profile, path = self._split_protocol(initial_path)
                if protocol is None:
                    # Just a local absolute/relative path
                    assert profile is None
                    profile = DEFAULT_PROFILE_NAME
                    path = str(PathlibPath(path).absolute())
                elif protocol == "file":
                    # A file:// path, e.g. file:///home/user/file.txt (absolute) or file://file.txt (relative)
                    assert profile is not None
                    path = profile + "/" + path
                    profile = DEFAULT_PROFILE_NAME
                    path = str(PathlibPath(path).absolute())
                elif protocol == "rclone":
                    warn_deprecated("rclone:// protocol is deprecated. Use msc:// instead.")
                elif protocol == "dss":
                    # Profile corresponds to the dataset name and version
                    assert profile is not None
                    self._split_dss_name_and_version(profile)
                    assert NVDATASET_CACHE_DIR is not None, (
                        "Environment variable NVDATASET_CACHE_DIR is not set"
                    )
                    self.fs = NVDATASET_CACHE_DIR.fs
                    self.profile = "dss"
                    self.internal_path = self._resolve(f"/{profile}/{path}")
                    return
                else:
                    assert protocol == "msc", f"Unknown protocol: {protocol}"
            if not path.startswith("/"):
                path = "/" + path
            self.internal_path = self._resolve(path)
            assert profile is not None
            self.profile = profile
            # Resolve the client. Only depends on the protocol and the first part of the path
            self.fs, _ = msc.resolve_storage_client(f"msc://{self.profile}")

    def __getstate__(self) -> dict:
        return {
            "internal_path": self.internal_path,
            "profile": self.profile,
            # Do not save the fs when serializing, to avoid leaking credentials
        }

    def __setstate__(self, state: dict) -> None:
        self.internal_path = state["internal_path"]
        self.profile = state["profile"]
        if self.profile == "dss":
            assert NVDATASET_CACHE_DIR is not None, (
                "Environment variable NVDATASET_CACHE_DIR is not set"
            )
            self._split_dss_name_and_version(self.internal_path.parts[1])
            self.fs = NVDATASET_CACHE_DIR.fs
        else:
            self.fs, _ = msc.resolve_storage_client(f"msc://{self.profile}")

    @staticmethod
    def _resolve(path: Union[str, PurePosixPath]) -> PurePosixPath:
        """Resolve a path, removing .. and . components."""
        if isinstance(path, str):
            path = PurePosixPath(path)
        parts = path.parts
        if parts[0] != "/":
            raise ValueError("Only absolute paths are supported")
        if ".." in parts or "." in parts:
            new_parts = []
            for part in parts[1:]:
                if part == "..":
                    if len(new_parts) == 0:
                        raise ValueError(f"Path above root: {path}")
                    new_parts.pop()
                elif part == ".":
                    pass
                else:
                    new_parts.append(part)
            path = PurePosixPath("/", *new_parts)
        return path

    @staticmethod
    def _split_protocol(path: str) -> Tuple[Optional[str], Optional[str], str]:
        regex = re.compile(r"^(?P<protocol>[a-z]+)://(?P<profile>[^/]+?)(?:/(?P<path>.*))?$")
        m = regex.match(path)
        if m is None:
            return None, None, path
        inner_path = m.group("path")
        if not inner_path:
            inner_path = ""
        return m.group("protocol"), m.group("profile"), inner_path

    @staticmethod
    def _split_dss_name_and_version(dataset: str) -> Tuple[str, str]:
        assert "@" in dataset, "DSS paths must include a dataset version separated by '@'"
        dataset_name, dataset_version = dataset.rsplit("@", maxsplit=1)
        assert dataset_name and dataset_version, (
            "DSS paths must include non-empty dataset name and version"
        )
        return dataset_name, dataset_version

    @property
    def _internal_str_path(self) -> str:
        """Return the path as used inside the file system, without the protocol and fs part.
        This is for usage with `self.fs` functions."""
        if self.profile == "dss":
            assert NVDATASET_CACHE_DIR is not None, (
                "Environment variable NVDATASET_CACHE_DIR is not set"
            )
            # The internal path is relative to the NVDATASET_CACHE_DIR (i.e. strip the leading /, then concat with /)
            dss_dataset_name, dss_dataset_version = self._split_dss_name_and_version(
                self.internal_path.parts[1]
            )
            cache_path = PurePosixPath(
                "/",
                dss_dataset_name,
                dss_dataset_version,
                *self.internal_path.parts[2:],
            )
            return NVDATASET_CACHE_DIR._internal_str_path + str(cache_path)
        else:
            return str(self.internal_path)

    @overload
    def open(
        self,
        mode: Literal["r", "w"] = "r",
        block_size: Optional[int] = None,
        prefetch_file: bool | None = None,
    ) -> TextIO: ...

    @overload
    def open(
        self,
        mode: Literal["rb", "wb"],
        block_size: Optional[int] = None,
        prefetch_file: bool | None = None,
    ) -> BinaryIO: ...

    def open(
        self,
        mode: Literal["r", "rb", "w", "wb"] = "r",
        block_size: Optional[int] = None,
        prefetch_file: bool | None = None,
    ) -> Union[TextIO, BinaryIO]:
        """Open an independent file stream."""
        return self.fs.open(self._internal_str_path, mode, prefetch_file=prefetch_file)

    def open_reader(
        self,
        *,
        prefetch_file: bool | None = None,
        read_window_size: int = DEFAULT_READ_WINDOW_SIZE,
        read_window_count: int = 1,
    ) -> EPathReader:
        """Create an owned positional reader for binary reads.

        Eligible local handles open during construction when there is descriptor
        headroom. Otherwise the stream opens on first access or context entry.
        Local files use aligned 128 KiB read windows by default. Set read_window_size
        in bytes to change the size, or pass zero to disable caching. Set
        read_window_count to the number of ranges being read in parallel.
        Close the reader when finished.
        """
        return EPathReader(
            self,
            prefetch_file=prefetch_file,
            read_window_size=read_window_size,
            read_window_count=read_window_count,
        )

    @contextmanager
    def open_metadata(self, *, prefetch_file: bool = False) -> Generator[BinaryIO, None, None]:
        """Open a seekable binary metadata stream, using the active snapshot if available."""
        path = str(self)
        if (snapshot := active_snapshot()) is not None:
            cached = snapshot.open(path)
            if cached is not None:
                with cached:
                    yield cached
                return
        capture = active_capture()
        try:
            stream = self.open("rb", prefetch_file=prefetch_file)
        except FileNotFoundError:
            if capture is not None:
                capture.record_missing(path)
            raise
        with stream as opened:
            yield opened
            if capture is not None:
                capture.record_contents(path, opened)

    def map(
        self,
        *,
        dtype,
        shape: int | tuple[int, ...] | None = None,
        offset: int = 0,
        copy_to_local: bool = False,
        use_mmap: bool = True,
    ) -> "EPathMappedArray":
        from megatron.energon.epathlib.mapped_array import map_epath

        return map_epath(
            self,
            dtype=dtype,
            shape=shape,
            offset=offset,
            copy_to_local=copy_to_local,
            use_mmap=use_mmap,
        )

    def read_text(self) -> str:
        with self.open(prefetch_file=True) as f:
            return f.read()

    def read_bytes(self) -> bytes:
        with self.open("rb", prefetch_file=True) as f:
            return f.read()

    def write_text(self, text: str) -> None:
        with self.open("w") as f:
            f.write(text)

    def write_bytes(self, data: bytes) -> None:
        with self.open("wb") as f:
            f.write(data)

    def copy(self, target: "EPath") -> None:
        """Copy a file to a new path, possibly between different file systems.

        Args:
            target: The path to the local file to download to.
        """

        if self.is_file():
            if self.fs == target.fs:
                self.fs.copy(self._internal_str_path, target._internal_str_path)
            elif target.is_local():
                self.fs.download_file(self._internal_str_path, target._internal_str_path)
            elif self.is_local():
                target.fs.upload_file(target._internal_str_path, self._internal_str_path)
            else:
                with self.open("rb") as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
        else:
            inner_path = EPath(self)
            for fpath in self.fs.list(self._internal_str_path):
                inner_path.internal_path = PurePosixPath("/" + fpath.key)
                inner_path.copy(target / inner_path.relative_to(self))

    @property
    def name(self) -> str:
        return self.internal_path.name

    @property
    def parent(self) -> "EPath":
        new_path = EPath(self)
        new_path.internal_path = self.internal_path.parent
        return new_path

    @property
    def url(self) -> str:
        if self.profile == DEFAULT_PROFILE_NAME:
            return self._internal_str_path
        int_path_str = str(self.internal_path)
        if self.profile == "dss":
            if int_path_str.startswith("/"):
                int_path_str = int_path_str[1:]
            return f"dss://{int_path_str}"
        return f"msc://{self.profile}{int_path_str}"

    def is_local(self) -> bool:
        # It will return a posix path if the fs is local, otherwise None
        return self.fs.get_posix_path(self._internal_str_path) is not None

    def local_path(self) -> PathlibPath:
        # This resolves the path if it exists, probably ok.
        posix_path = self.fs.get_posix_path(self._internal_str_path)
        if posix_path is None:
            raise ValueError(f"Path {self} is not local")
        return PathlibPath(posix_path)

    def is_dir(self) -> bool:
        try:
            return self.fs.info(self._internal_str_path).type == "directory"
        except FileNotFoundError:
            return False

    def is_file(self) -> bool:
        if (snapshot := active_snapshot()) is not None and str(self) in snapshot.file_checks:
            return snapshot.file_checks[str(self)]
        result = self.fs.is_file(self._internal_str_path)
        if (capture := active_capture()) is not None:
            capture.snapshot.file_checks[str(self)] = result
        return result

    def mkdir(self, exist_ok: bool = True, parents: bool = False):
        pass

    def walk(self) -> Generator["EPath", None, None]:
        """Returns all files within this path (no folders)."""
        # Prefix to be removed from found paths to remap to relative paths
        root_prefix = self._internal_str_path.lstrip("/")

        if self.is_local():
            # Optimize for local file system.
            # DSS would fetch all file attributes as well.
            local_path = self.local_path()
            for path, _, files in os.walk(local_path, followlinks=True):
                rel_path = PathlibPath(path).relative_to(local_path)
                base_path = self / str(rel_path)
                for file in files:
                    yield base_path / file
            return

        for obj in self.fs.list_recursive(self._internal_str_path):
            rel = obj.key
            if root_prefix:
                if rel.startswith(root_prefix + "/"):
                    rel = rel[len(root_prefix) + 1 :]
                elif rel.startswith("/" + root_prefix + "/"):
                    rel = rel[len(root_prefix) + 2 :]
                elif rel == root_prefix or rel == "/" + root_prefix:
                    rel = "."

            path = EPath(self)
            path.internal_path = self._resolve(self.internal_path / PurePosixPath(rel))
            yield path

    def glob(self, pattern: str) -> Generator["EPath", None, None]:
        """Returns all files matching the pattern within this path (no folders)."""
        search_path_pattern = (self / pattern)._internal_str_path
        # MSC glob matches keys like ``bucket/key``; a leading ``/`` breaks wcmatch (pattern
        # ``/b/**`` never matches ``b/parts/x``). Returned keys may repeat the bucket prefix; strip
        # it before joining with ``internal_path`` so we do not get ``/b/b/parts/...``.
        search_path_pattern = search_path_pattern.lstrip("/")

        # Prefix to be removed from found paths to remap to relative paths
        root_prefix = self._internal_str_path.lstrip("/")

        for path in self.fs.glob(search_path_pattern):
            assert isinstance(path, str)

            rel = path
            if root_prefix:
                if rel.startswith(root_prefix + "/"):
                    rel = rel[len(root_prefix) + 1 :]
                elif rel.startswith("/" + root_prefix + "/"):
                    rel = rel[len(root_prefix) + 2 :]
                elif rel == root_prefix or rel == "/" + root_prefix:
                    rel = "."

            new_path = EPath(self)
            new_path.internal_path = self._resolve(self.internal_path / PurePosixPath(rel))

            yield new_path

    def size(self) -> int:
        if (snapshot := active_snapshot()) is not None and str(self) in snapshot.sizes:
            return snapshot.sizes[str(self)]
        result = self.fs.info(self._internal_str_path).content_length
        if (capture := active_capture()) is not None:
            capture.snapshot.sizes[str(self)] = result
        return result

    def with_suffix(self, suffix: str, replace: bool = True) -> "EPath":
        """Create a new path with the given suffix.

        Args:
            suffix: The suffix to add to the path.
            replace: If True, replace the last existing suffix (default).
                Otherwise, append the suffix after the existing suffixes.
        """
        new_path = EPath(self)
        if replace:
            new_path.internal_path = self.internal_path.with_suffix(suffix)
        else:
            new_path.internal_path = self.internal_path.with_name(self.internal_path.name + suffix)
        return new_path

    def move(self, target: "EPath") -> None:
        self.copy(target)
        self.unlink()

    def unlink(self) -> None:
        return self.fs.delete(self._internal_str_path)

    def relative_to(self, other: "EPath") -> str:
        assert self.profile == other.profile, "Can only use relative_to within same profile"

        return str(self.internal_path.relative_to(other.internal_path))

    def stat(self) -> msc.types.ObjectMetadata:
        return self.fs.info(self._internal_str_path)

    @property
    def display_name(self) -> str:
        if self.profile == "dss":
            # Use the ds name for DSS paths
            # E.g. from /charts@v0/something return parts[1] i.e. "charts@v0"
            return self.internal_path.parts[1]
        # Use the name for other paths
        return self.name

    def __truediv__(self, other: Union[str, "EPath"]) -> "EPath":
        if isinstance(other, EPath):
            # Always absolute
            return other
        if other.startswith("/") or "://" in other:
            return EPath(other)

        new_path = EPath(self)
        new_path.internal_path = self._resolve(self.internal_path / other)
        return new_path

    def __lt__(self, other: "EPath") -> bool:
        assert self.profile == other.profile, "Cannot compare paths from different profiles"

        return self.internal_path < other.internal_path

    def __str__(self) -> str:
        return self.url

    def __repr__(self) -> str:
        return f"EPath({str(self)!r})"

    def __hash__(self) -> int:
        return hash((self.internal_path, self.profile))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, EPath)
            and self.internal_path == other.internal_path
            and self.profile == other.profile
        )


if "NVDATASET_CACHE_DIR" in os.environ:
    NVDATASET_CACHE_DIR = EPath(os.environ["NVDATASET_CACHE_DIR"])
else:
    NVDATASET_CACHE_DIR = None
