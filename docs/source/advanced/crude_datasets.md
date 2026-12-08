<!--- Copyright (c) 2025, NVIDIA CORPORATION.
SPDX-License-Identifier: BSD-3-Clause -->


(crude-data)=
# Crude Datasets and Auxiliary Data

As explained in [](sample-loading), the user has several options to choose how energon converts the raw (crude) data inside the tar files into Python sample objects (instances of a `Sample` dataclass) during loading.

When using crude datasets, this conversion happens through so-called "cookers", i.e. user-defined functions defined in the task encoder, as explained below.
In this case, the dataset on disk will specify neither the resulting sample type nor a sample loader for conversion, hence we call it "crude".
All of the conversion will happen in the user's code base.

## Setting Up a Crude Dataset with Cookers
Let's try it. 
When you run `energon prepare` to prepare your dataset, you can pick "Crude sample" as the sample type.
If you already have an existing energon-compliant data set, you can modify it as follows (or create a copy of your `dataset.yaml` specifically for this use case and keep the original).

Original `dataset.yaml`:
```yaml
sample_type:
  __module__: megatron.energon
  __class__: OCRSample
sample_loader: sample_loader.py:sample_loader
part_filter: sample_loader.py:part_filter
```

New `dataset.yaml` (or `crude.yaml` of you like):
```yaml
__module__: megatron.energon
__class__: CrudeWebdataset
tags:
  example_crude_selector: foobar
```

As shown above, [tags](sect-tags) can be assigned directly in the dataset yaml, however we recommend
to define them in the [Recipe](../basic/recipe) instead.
Tags can be used to differentiate the data origin when you mix different crude datasets or crude with non-crude data using a [Recipe](../basic/recipe).
You can then use the tags to determine how each sample shall be processed, as explained below.

Let's see how we set up our [Task Encoder](../basic/task_encoder) to cook the crude samples and turn them into real samples like {py:class}`TextSample <megatron.energon.TextSample>`.

A crude sample is essentially a dictionary ({py:class}`CrudeSample <megatron.energon.CrudeSample>` inherits from `dict`) and the loader will look for a {py:class}`Cooker <megatron.energon.Cooker>` that can handle and convert your crude samples.
You can provide cookers as follows:

```python
from megatron.energon import Cooker, basic_sample_keys

# ...

# We recommend to place your cooker functions in a separate file (esp. if they are larger)
def cook_text(sample: dict) -> TextSample:
    return TextSample(
        **basic_sample_keys(sample),
        text=f">{sample['txt'].decode()}<",
    )


class MyTaskEncoder(DefaultTaskEncoder[TextSample, TextSample, TextRawBatch, TextBatch]):
    cookers = [
        Cooker(cook_text, has_tags={"example_crude_selector": "foobar"}),
        Cooker(...)  # other cookers for other crude data if needed
    ]

    # ...
```

In the example above, the cooker acts on all crude samples that have a tag `example_crude_selector` set to `foobar`.
If you leave out the `has_tags` argument, the cooker will apply to any sample.

The cooker will convert the dictionary to a {py:class}`TextSample <megatron.energon.TextSample>` by decoding the raw bytes and decorating the text with some nice angle brackets.
Probably you noticed the {py:meth}`basic_sample_keys <megatron.energon.task_encoder.cooking.basic_sample_keys>` helper that we inserted.
All it does, is to forward the key, restore key and tags from the dict to the real sample. You will always need to forward these, or your dataset will not be restorable.

In a real use-case you will want to do a lot more here and we recommend keeping the cook methods in separate files and importing them where you define your TaskEncoder.

### Using Media Metadata in Monolithic Datasets
If you prepared your dataset with media metadata, you can access it in the cooker using the {py:meth}`get_media_metadata <megatron.energon.FileStore.get_media_metadata>` method of the {py:class}`FileStore <megatron.energon.FileStore>`. This will be faster than decoding the media files to infer the media metadata like video duration or image size.
Here we are looking at the use case for primary datasets, but for [auxiliary datasets](aux-data), this is even more beneficial.

#### Metadata from the Primary Dataset

```python
from megatron.energon import FileStore

# ...

@stateless
@cooker(need_primary=True)
def cook_media_metadata(sample: dict, primary: FileStore) -> TextSample:
    """This cooker loads the media metadata for the current sample
    and returns a text sample with the metadata description."""

    # The `.` prefix is used to access the media metadata of the primary dataset,
    # referring to a part of the current sample.
    primary_media_metadata = primary.get_media_metadata(".wav")

    return TextSample(
        **basic_sample_keys(sample),
        text=f"This audio has duration {primary_media_metadata.audio_duration} seconds",
    )
```


(aux-data)=
## Auxiliary Data for Polylithic Datasets

Using a crude dataset allows you to benefit from two other features of energon:

* Auxiliary Data
* Cache Pools

Both of which are often used in combination. A typical use case is online packing.

An **auxiliary data source** is an additional data source that supports random access and can be used to load data on-demand using its filename.
It is typically used with polylithic datasets where you have one primary dataset that contains only the text-based sample data
and one or more additional auxiliary data sources that contain the (larger) media data such as images or videos.

An auxiliary data source can be either

* Another energon-prepared WebDataset
* A folder on the local or a remote file system

You can specify it in your [recipe](../basic/recipe) yaml as follows (look at the `aux:` section)
```yaml
__module__: megatron.energon
__class__: Recipe
splits:
  train:
    path: ./my_primary_ds
    aux:
      foo_bar_source: ./aux_ds123
      fs_source: filesystem://./images
      fs_source_abs: filesystem:///absolute/path/to/images
      byte_range_source: byterange+msc://coolstore/mainbucket/path/blobs
      remote_source: msc://coolstore/mainbucket/path/ds
      remote_fs_source: filesystem+msc://coolstore/mainbucket/path/images
    tags:
      crude_type: my_dual_aux_example
```

The format is like
```yaml
aux:
    NAME: PATH_OR_URL
    NAME: PATH_OR_URL
    ...
```

You can specify multiple aux sources each of which can be one of

* Relative or absolute path to a local prepared energon dataset
* Relative or absolute path to a local folder (use the prefix `filesystem://`)
* Relative or absolute path to local files that should be read by byte range (use the prefix `byterange://`)
* Path to a remote prepared energon dataset (use prefix `msc://`)
* Path to a remote folder (use prefix `filesystem+msc://`)
* Path to remote files that should be read by byte range (use prefix `byterange+msc://`)

A prepared energon dataset used as an aux source keeps up to eight recently used tar files open in
each worker. If your cooker looks up files from many tar files of one source, raise that limit with
the mapping form of the entry:

```yaml
aux:
  media:
    path: ./media_ds
    max_open_files: 64
```

Each worker can then keep up to `max_open_files` tar files of that source open, so make sure the open
file limit of your training processes (`ulimit -n`) leaves room for them.

In your code, the cooker will automatically receive a {py:class}`FileStore <megatron.energon.FileStore>` reference to the data source as a keyword argument:

```python
from megatron.energon import FileStore

# ...

def cook_text(sample: dict, foo_bar_source: FileStore) -> TextSample:
    additional_text = foo_bar_source.get(sample['add_txt_fname'])
    return TextSample(
        **basic_sample_keys(sample),
        text=f"{sample['txt'].decode()} + {additional_text.decode()}",
    )

# ...
```

You can use multiple sources. You'll have to specify a cooker argument for each source that was defined in the recipe.

For easier debugging, you should always keep track of all the sources you used. The `get` method takes care of this if you pass it the sample like this:

```python
additional_text = foo_bar_source.get(sample['add_txt_fname'], sample)
```

This will update the sample-internal `__sources__` list with the aux dataset you used.

For byte-range auxiliary data, use a key of the form `path/to/file#bytes=offset:size`.
The path is resolved below the `byterange://` root from the recipe.

```python
def cook_text(sample: dict, byte_range_source: FileStore) -> TextSample:
    image_bytes = byte_range_source.get(
        f"{sample['blob_path']}#bytes={sample['byte_offset']}:{sample['byte_size']}",
        sample,
    )
    ...
```

(custom-aux-protocols)=

### Registering Custom Auxiliary Protocols

Applications can add an auxiliary URI scheme with
{py:func}`register_aux_filestore_protocol
<megatron.energon.register_aux_filestore_protocol>`. The registered factory
receives the URI path and returns an
{py:class}`AuxFileStoreReference
<megatron.energon.AuxFileStoreReference>`. That reference resolves paths
relative to the Recipe, constructs the {py:class}`FileStore
<megatron.energon.FileStore>`, and exposes the path used by recipe traversal.

For example, suppose each auxiliary dataset is a ZIP container whose member
names are stored in the primary samples. The following `FileStore` reads a
member's bytes directly from the container and records the archive and member
as provenance:

```python
from dataclasses import dataclass
from zipfile import ZipFile

from megatron.energon import (
    AuxFileStoreReference,
    FileStore,
    SourceInfo,
    register_aux_filestore_protocol,
)
from megatron.energon.epathlib import EPath


class ZipFileStore(FileStore[bytes]):
    def __init__(self, archive_path: EPath):
        self.archive_path = archive_path

    def __getitem__(self, key: str) -> tuple[bytes, SourceInfo]:
        # Opening per lookup keeps ownership simple and guarantees cleanup.
        # A production implementation may cache a worker-local ZipFile handle.
        with self.archive_path.open("rb") as archive_file:
            with ZipFile(archive_file) as archive:
                data = archive.read(key)

        return data, SourceInfo(
            dataset_path=self.archive_path,
            index=key,
            shard_name=str(self.archive_path),
            file_names=(key,),
        )

    def get_path(self) -> str:
        return str(self.archive_path)


@dataclass
class ZipReference(AuxFileStoreReference):
    archive_path: str | EPath

    def _resolve_path(self, recipe_path: EPath | None) -> EPath:
        assert recipe_path is not None
        if not isinstance(self.archive_path, EPath):
            self.archive_path = recipe_path.parent / self.archive_path
        return self.archive_path

    def get_file_store(self) -> FileStore:
        assert isinstance(self.archive_path, EPath), "Missing post_initialize call"
        return ZipFileStore(self.archive_path)

    def get_traversed_path(self) -> EPath:
        assert isinstance(self.archive_path, EPath), "Missing post_initialize call"
        return self.archive_path


register_aux_filestore_protocol(
    "zip",
    lambda path: ZipReference(archive_path=path),
)
```

After importing the registration module, a recipe can point at the container:

```yaml
aux:
  media_source: zip://./media.zip
```

The primary sample stores a ZIP member name such as `images/000123.jpg`. The
cooker retrieves the member contents directly:

```python
def cook_text(sample: dict, media_source: FileStore) -> TextSample:
    image_bytes = media_source.get(sample["image_member"], sample)
    return TextSample(
        **basic_sample_keys(sample),
        text=describe_image(image_bytes),
    )
```

Passing `sample` to `get` appends the `SourceInfo` returned by `ZipFileStore`,
so errors and downstream diagnostics retain the exact archive member used.

The example opens the archive for every lookup to make resource ownership
unambiguous. For higher throughput, keep one archive handle per worker and
close it at worker teardown, or stage the archive to worker-local storage.
`ZipFile` requires seekable input; a remote EPath backend must provide seeking,
otherwise the custom store must create a local copy or implement a
range-readable container.

A registered protocol can be composed with an EPath storage backend. For
example, `zip+msc://profile/bucket/media.zip` passes the resolved MSC EPath to
the `zip` factory. This is valid only when the store handles the backend's
access requirements described above.

Protocol names are case-insensitive and must be registered without `+`, `:`, or
`/`. Register the protocol before loading or traversing the Recipe in every
process that uses it; a `name+backend://` reference with an unregistered `name`
raises an error. Re-registering an existing name raises an error unless
`override=True`; use overrides deliberately because they change the meaning of
existing recipes.

If you want, you can even use your primary dataset as an auxiliary dataset and look up files by name, yes! If you want to do that, you specify it in the cooker decorator and add an arg:

```python
from megatron.energon import cooker, FileStore

# ...

@cooker(need_primary=True)
def cook_text(sample: dict, primary: FileStore, foo_bar_source: FileStore) -> TextSample:
    # ...
```

You can then retrieve files by their names from the primary dataset.


### Using Media Metadata in Polylithic Datasets
If you prepared your auxiliary dataset with media metadata, you can access it in the cooker using the {py:meth}`get_media_metadata <megatron.energon.FileStore.get_media_metadata>` method of the {py:class}`FileStore <megatron.energon.FileStore>`.
This is much faster than reading the media files themselves to infer the media metadata like video duration or image size.
Especially, if you are working with Lazy objects, you can defer loading the media files entirely until you actually need them.
For example in {py:meth}`postencode_sample(self, sample: T_sample) -> T_encoded_sample <megatron.energon.TaskEncoder.postencode_sample>`, when using packing.

```python
from megatron.energon import FileStore

# ...

def cook_media_metadata(sample: dict, foo_bar_source: FileStore) -> TextSample:
    # Use the image filename from the primary sample to get the media metadata from the auxiliary dataset
    media_metadata = foo_bar_source.get_media_metadata(sample['image'])

    return TextSample(
        **basic_sample_keys(sample),
        text=f"This image has size {media_metadata.width}x{media_metadata.height} and format {media_metadata.format}",
    )

```

The path of the media file within the auxiliary dataset, is what needs to be passed to the `get_media_metadata` method, for example `0001.jpg` or `images/0001.jpg` if within a subfoler inside the WebDataset or filesystem dataset.

The return value will be either {py:class}`AVMetadata <megatron.energon.media.AVMetadata>` or {py:class}`ImageMetadata <megatron.energon.media.ImageMetadata>`.
Click on them to see the fields and their types.


(cache-pools)=
## Cache Pools

Cache pools allow the user to defer the data transfer if the content will be needed at some point in the future but not immediately.
This is only needed if the media data is rather large and does not reside on a local disk, but rather on a network file system (e.g. lustre) or a remote file system (e.g. object storage).

Cache pools are especially beneficial if you are using buffers in your pipeline, like a shuffle buffer or a packing buffer. For example, when using [online packing](../advanced/packing), we may need to keep a buffer of several thousand samples to optimize for the best packing,
but we cannot keep several thousand images in memory, also we don't need the actual image content to optimize the packing.
Hence we will use auxiliary datasets as explained above.

However, at the time of filling the buffer, **we already know** that we **will need the image content in the future**, so cache pools can be used to **prefetch it in the background**.

Initially we want to load some information about the sample and its image but not the actual image pixels.
Later, when the packing is computed, we need to retrieve the pixel values.

In practice, this means the cooker will use a cache pool to queue the data retrieval from an auxiliary data source and obtain a lazy object (a handle to this future data). In a later stage (like {py:meth}`pack_selected_samples <megatron.energon.TaskEncoder.pack_selected_samples>`), the lazy object can be used to retrieve the content.
Ideally, in the mean-time, the cache pool has already downloaded the data to a local SSD.

### Using a Cache Pool

When calling {py:func}`get_savable_loader <megatron.energon.get_savable_loader>`,
we pass a cache pool as an additional argument:

```python
from megatron.energon import FileStoreCachePool

# ...

loader = get_savable_loader(
    my_ds,
    ...,
    cache_pool=FileStoreCachePool(
        parent_cache_dir="/local_scratch/cache",
        num_workers=1,
    ),
)
```

Then we tell the cooker decorator that we need access to the cache pool and use it to get a lazy object:

```python
from megatron.energon import cooker, FileStore, CachePool
from megatron.energon.av import AVDecoder

# ...

@edataclass
class TextVideoSample(Sample):
    text: str
    video: Lazy[AVDecoder]


@edataclass
class PackedTextVideoSample(Sample):
    text: str
    video: torch.Tensor


@cooker(need_cache=True)
def cook_video(sample: dict, video_source: FileStore, cache: CachePool) -> TextVideoSample:
    # Previous non-cached version:
    # video = video_source.get(sample['video_path'])

    # Cached version:
    video = cache.get_lazy(foo_bar_source, sample['video_path'])

    return TextVideoSample(
        **basic_sample_keys(sample),
        text=sample['txt'].decode(),
        video=video,  # Pass the lazy object on
    )
```

Later down the data processing pipeline, we can retrieve the data, for example here:

```python
@stateless
def pack_selected_samples(self, samples: List[TextVideoSample]) -> PackedTextVideoSample:
    # Get the real object now:
    video_data: AVDecoder = samples[0].video.get(samples[0])
    
    return TextVideoSample.derive_from(
        samples[0],
        text=samples[0].txt,
        video=video_data.get_video_clips([(0, 1), (19, 20)])[0],
    )
```

There is a second option, e.g. if you want to combine a monolithic dataset with packing and caching: Use `cache.to_cache()` to move already loaded data to the cache:

```python
@cooker(need_cache=True)
def cook_video_monolithic(sample: dict, cache: CachePool) -> TextVideoSample:
    # Previous non-cached version:
    # video: AVDecoder = sample['mp4']

    # Move the video to the cache, retrieve it later when it is needed again.
    video: Lazy[AVDecoder] = cache.to_cache(
        sample['mp4'],
        sample['__key__'] + ".mp4",  # Just a name for debugging
    )

    return TextVideoSample(
        **basic_sample_keys(sample),
        text=sample['txt'].decode(),
        video=video,  # Pass the lazy object on
    )
```
