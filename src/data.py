"""Data loading, dynamic Kaggle path rewriting, and high-throughput tf.data pipelines.

Reproduces the exact preprocessing pipeline of Alsaleh & Perkgoz (2023):
- Grayscale decoding (channels=1)
- Resizing to case target dimensions ([img_size, img_size])
- Min-max normalization (/ 255.0) to [0, 1]
- One-hot encoding for 8 age-group classes
- Mini-batch size 50 with tf.data.AUTOTUNE prefetching

To avoid severe small-file FUSE I/O bottlenecks on Kaggle's network-mounted
``/kaggle/input`` filesystem (234,400+ individual JPEGs across 100 epochs),
``load_datasets(..., use_cache=True)`` performs a one-time high-concurrency
(96-thread, sorted-order) decode+resize pass into compact fixed-length binary
shards under ``/tmp/age_cnn_cache/{case}`` (writing each training sample into
its original uniformly shuffled CSV slot via ``np.memmap``) and serves every
epoch via pure C++ ``tf.data.FixedLengthRecordDataset`` with
``AutoShardPolicy.DATA`` for multi-GPU ``MirroredStrategy`` and zero pixel
precision loss.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    CASE_CONFIGS,
    CHANNELS,
    NUM_CLASSES,
    SEED,
    resolve_kaggle_paths,
)

_COLAB_AUG_PREFIX = "/content/combined_augmented_dataset/"
_COLAB_COMB_PREFIX = "/content/combined_dataset/"

_CACHE_FORMAT_VERSION = "v2"
_DEFAULT_CACHE_DIR = "/tmp/age_cnn_cache"
_DEFAULT_IO_WORKERS = 96
_DEFAULT_TRAIN_SHARDS = 16
_CACHE_CHUNK_SIZE = 2048
_PREFETCH_CHUNKS = 2
_SHUFFLE_BUFFER_SIZE = 20_000
_READER_BUFFER_BYTES = 8 * 1024 * 1024

_DECODER_CACHE: Dict[Tuple[int, bool], Callable[[tf.Tensor], tf.Tensor]] = {}


def rewrite_image_paths(
    df: pd.DataFrame,
    combined_dir: str,
    augmented_dir: str,
    default_dataset: Optional[str] = None,
) -> pd.DataFrame:
    """Dynamically rewrite Colab image paths in the authors' CSVs to resolved directories.

    Args:
        df: DataFrame with a ``filename`` column.
        combined_dir: Resolved directory containing ``combined_dataset`` images.
        augmented_dir: Resolved directory containing ``combined_augmented_dataset`` images.
        default_dataset: Optional fallback target (``"augmented"`` or ``"combined"``)
            if a row does not start with the standard ``/content/...`` prefix.

    Returns:
        Copy of ``df`` with updated ``filename`` paths.
    """
    out_df = df.copy()
    aug_prefix = augmented_dir.rstrip("/\\") + os.sep
    comb_prefix = combined_dir.rstrip("/\\") + os.sep

    filenames = out_df["filename"].astype(str)
    rewritten = filenames.str.replace(_COLAB_AUG_PREFIX, aug_prefix, regex=False)
    rewritten = rewritten.str.replace(_COLAB_COMB_PREFIX, comb_prefix, regex=False)

    # Fallback if a CSV contains relative filenames or another root prefix
    if default_dataset in ("augmented", "combined"):
        fallback_prefix = aug_prefix if default_dataset == "augmented" else comb_prefix
        needs_fallback = ~(
            rewritten.str.startswith(aug_prefix) | rewritten.str.startswith(comb_prefix)
        )
        if needs_fallback.any():
            rewritten = rewritten.where(
                ~needs_fallback,
                fallback_prefix + rewritten.map(os.path.basename),
            )

    out_df["filename"] = rewritten
    return out_df


def verify_files_exist(
    df: pd.DataFrame,
    split_name: str,
    sample_size: int = 5,
) -> None:
    """Verify that the first ``sample_size`` rewritten image files exist on disk."""
    sample_paths = df["filename"].head(sample_size).tolist()
    if not sample_paths:
        raise ValueError(f"Split '{split_name}' DataFrame is empty.")

    missing = [path for path in sample_paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            f"Sanity check failed for '{split_name}' split: {len(missing)}/{len(sample_paths)} "
            f"checked image files do not exist. Example missing path: {missing[0]}"
        )


def load_split_dataframes(
    paths: Dict[str, str],
    verify_disk: bool = True,
    sample_size: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read train_augmented, valid, and test CSV splits and rewrite image paths."""
    train_df = pd.read_csv(paths["train_csv"])
    valid_df = pd.read_csv(paths["valid_csv"])
    test_df = pd.read_csv(paths["test_csv"])

    train_df = rewrite_image_paths(
        train_df,
        combined_dir=paths["combined_dir"],
        augmented_dir=paths["augmented_dir"],
        default_dataset="augmented",
    )
    valid_df = rewrite_image_paths(
        valid_df,
        combined_dir=paths["combined_dir"],
        augmented_dir=paths["augmented_dir"],
        default_dataset="combined",
    )
    test_df = rewrite_image_paths(
        test_df,
        combined_dir=paths["combined_dir"],
        augmented_dir=paths["augmented_dir"],
        default_dataset="combined",
    )

    if verify_disk:
        verify_files_exist(train_df, "train_augmented", sample_size=sample_size)
        verify_files_exist(valid_df, "valid", sample_size=sample_size)
        verify_files_exist(test_df, "test", sample_size=sample_size)

    return train_df, valid_df, test_df


def _read_raw_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def _get_chunk_decoder(img_size: int, use_uint8: bool) -> Callable[[tf.Tensor], tf.Tensor]:
    """Return a cached @tf.function decoder matching the exact paper preprocessing."""
    key = (img_size, use_uint8)
    cached_fn = _DECODER_CACHE.get(key)
    if cached_fn is not None:
        return cached_fn

    if use_uint8:
        @tf.function(
            input_signature=[tf.TensorSpec(shape=[None], dtype=tf.string)]
        )
        def _decode_chunk_u8(raw_jpegs: tf.Tensor) -> tf.Tensor:
            def _one(raw_bytes: tf.Tensor) -> tf.Tensor:
                img = tf.io.decode_jpeg(raw_bytes, channels=CHANNELS)
                resized = tf.image.resize(img, [img_size, img_size])
                return tf.cast(tf.round(resized), tf.uint8)

            return tf.map_fn(
                _one, raw_jpegs, fn_output_signature=tf.uint8, parallel_iterations=32
            )

        _DECODER_CACHE[key] = _decode_chunk_u8
        return _decode_chunk_u8

    @tf.function(
        input_signature=[tf.TensorSpec(shape=[None], dtype=tf.string)]
    )
    def _decode_chunk_u16(raw_jpegs: tf.Tensor) -> tf.Tensor:
        def _one(raw_bytes: tf.Tensor) -> tf.Tensor:
            img = tf.io.decode_jpeg(raw_bytes, channels=CHANNELS)
            resized = tf.image.resize(img, [img_size, img_size])
            # Bilinear downsampling of 200x200 uint8 -> 100/50/25 produces exact
            # multiples of 0.25, so round(resized * 4.0) is bit-exact in uint16.
            return tf.cast(tf.round(resized * 4.0), tf.uint16)

        return tf.map_fn(
            _one, raw_jpegs, fn_output_signature=tf.uint16, parallel_iterations=32
        )

    _DECODER_CACHE[key] = _decode_chunk_u16
    return _decode_chunk_u16


def _compute_split_fingerprint(
    case: str,
    split_name: str,
    img_size: int,
    storage_dtype: str,
    num_shards: int,
    filenames: Sequence[str],
    labels: Sequence[int],
) -> str:
    n = len(filenames)
    mid = n // 2
    payload = "|".join(
        [
            _CACHE_FORMAT_VERSION,
            case,
            split_name,
            str(img_size),
            storage_dtype,
            str(num_shards),
            str(n),
            str(filenames[0]) if n else "",
            str(filenames[mid]) if n else "",
            str(filenames[-1]) if n else "",
            str(int(labels[0])) if n else "",
            str(int(labels[mid])) if n else "",
            str(int(labels[-1])) if n else "",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_valid_cache_meta(
    meta_path: Path,
    expected_fingerprint: str,
) -> Optional[Dict[str, object]]:
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if meta.get("fingerprint") != expected_fingerprint:
        return None

    shard_paths = meta.get("shard_paths", [])
    shard_counts = meta.get("shard_counts", [])
    record_bytes = int(meta.get("record_bytes", 0))
    total_samples = int(meta.get("total_samples", 0))

    if (
        not shard_paths
        or len(shard_paths) != len(shard_counts)
        or sum(shard_counts) != total_samples
        or record_bytes <= 0
    ):
        return None

    for shard_path, count in zip(shard_paths, shard_counts):
        if not os.path.isfile(shard_path):
            return None
        if os.path.getsize(shard_path) != int(count) * record_bytes:
            return None

    return meta


def _build_split_cache(
    case: str,
    split_name: str,
    filenames: Sequence[str],
    labels: Sequence[int],
    img_size: int,
    cache_dir: str = _DEFAULT_CACHE_DIR,
    preserve_order: bool = False,
    num_shards: int = _DEFAULT_TRAIN_SHARDS,
    io_workers: int = _DEFAULT_IO_WORKERS,
    chunk_size: int = _CACHE_CHUNK_SIZE,
) -> Dict[str, object]:
    """Decode and resize a dataset split once into compact fixed-length binary shards in /tmp."""
    n_samples = len(filenames)
    if n_samples == 0:
        raise ValueError(f"Cannot build cache for empty split '{split_name}'.")

    use_uint8 = img_size == 200
    np_dtype = np.uint8 if use_uint8 else np.uint16
    storage_dtype = "uint8" if use_uint8 else "uint16"
    elem_bytes = 1 if use_uint8 else 2
    record_elems = 1 + img_size * img_size
    record_bytes = record_elems * elem_bytes

    actual_shards = 1 if preserve_order else max(1, min(num_shards, n_samples))

    split_dir = Path(cache_dir) / case
    split_dir.mkdir(parents=True, exist_ok=True)
    meta_path = split_dir / f"{split_name}.meta.json"

    fingerprint = _compute_split_fingerprint(
        case=case,
        split_name=split_name,
        img_size=img_size,
        storage_dtype=storage_dtype,
        num_shards=actual_shards,
        filenames=filenames,
        labels=labels,
    )

    existing_meta = _load_valid_cache_meta(meta_path, fingerprint)
    if existing_meta is not None:
        total_mb = (n_samples * record_bytes) / (1024 ** 2)
        print(
            f"[Cache] Reusing {split_name} cache ({n_samples:,} imgs, "
            f"{total_mb:.1f} MB in {split_dir})",
            flush=True,
        )
        return existing_meta

    # Invalidate stale manifest before writing new shard files
    if meta_path.exists():
        meta_path.unlink()

    filenames_arr = np.asarray(filenames, dtype=object)
    labels_arr = np.asarray(labels, dtype=np_dtype)

    # Sort file paths lexicographically so remote FUSE reads happen in directory order
    sorted_order = np.argsort(filenames_arr, kind="mergesort")
    decode_chunk_fn = _get_chunk_decoder(img_size=img_size, use_uint8=use_uint8)

    chunk_ranges = [
        (start, min(start + chunk_size, n_samples))
        for start in range(0, n_samples, chunk_size)
    ]

    if preserve_order:
        expected_shard_counts = [n_samples]
        shard_paths = [str(split_dir / f"{split_name}.bin")]
    else:
        expected_shard_counts = [
            (n_samples - s_idx + actual_shards - 1) // actual_shards
            for s_idx in range(actual_shards)
        ]
        shard_paths = [
            str(split_dir / f"{split_name}_shard_{idx:02d}.bin")
            for idx in range(actual_shards)
        ]

    print(
        f"[Cache] Building {split_name} cache for {case} ({img_size}x{img_size}x{CHANNELS}, "
        f"{storage_dtype}, {actual_shards} shard(s), {io_workers} I/O threads)...",
        flush=True,
    )

    t0 = time.time()
    processed = 0
    next_log_at = 25_000 if n_samples >= 25_000 else n_samples + 1
    shard_counts = [0] * actual_shards

    # Pre-allocate memmap files for both single- and multi-shard splits so remote FUSE
    # reads happen in sorted filename order while every record lands in its original
    # uniformly shuffled CSV slot (shard = orig_idx % actual_shards, slot = orig_idx // actual_shards).
    shard_mmaps = [
        np.memmap(
            path,
            dtype=np_dtype,
            mode="w+",
            shape=(cnt, record_elems),
        )
        for path, cnt in zip(shard_paths, expected_shard_counts)
    ]

    try:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            def _submit_chunk(start: int, end: int):
                orig_idx = sorted_order[start:end]
                paths_chunk = filenames_arr[orig_idx].tolist()
                futures = [pool.submit(_read_raw_bytes, p) for p in paths_chunk]
                return orig_idx, futures

            pending = deque()
            next_submit_idx = 0
            while next_submit_idx < len(chunk_ranges) and len(pending) < _PREFETCH_CHUNKS:
                pending.append(_submit_chunk(*chunk_ranges[next_submit_idx]))
                next_submit_idx += 1

            while pending:
                orig_idx, futures = pending.popleft()
                if next_submit_idx < len(chunk_ranges):
                    pending.append(_submit_chunk(*chunk_ranges[next_submit_idx]))
                    next_submit_idx += 1

                raw_blobs = [fut.result() for fut in futures]
                decoded_pixels = decode_chunk_fn(tf.constant(raw_blobs, dtype=tf.string)).numpy()
                chunk_len = len(orig_idx)
                chunk_labels = labels_arr[orig_idx]
                flat_pixels = decoded_pixels.reshape(chunk_len, img_size * img_size)

                if actual_shards == 1:
                    shard_mmaps[0][orig_idx, 0] = chunk_labels
                    shard_mmaps[0][orig_idx, 1:] = flat_pixels
                    shard_counts[0] += chunk_len
                else:
                    shard_ids = orig_idx % actual_shards
                    shard_slots = orig_idx // actual_shards
                    for s_idx in range(actual_shards):
                        mask = shard_ids == s_idx
                        count = int(np.count_nonzero(mask))
                        if count:
                            slots = shard_slots[mask]
                            shard_mmaps[s_idx][slots, 0] = chunk_labels[mask]
                            shard_mmaps[s_idx][slots, 1:] = flat_pixels[mask]
                            shard_counts[s_idx] += count

                processed += chunk_len
                if processed >= next_log_at and processed < n_samples:
                    elapsed = max(time.time() - t0, 1e-6)
                    print(
                        f"[Cache] {split_name}: {processed:>7,}/{n_samples:,} "
                        f"({100.0 * processed / n_samples:5.1f}%) | "
                        f"elapsed={elapsed:.1f}s | {processed / elapsed:,.0f} imgs/s",
                        flush=True,
                    )
                    next_log_at += 25_000

        for s_idx in range(len(shard_mmaps)):
            shard_mmaps[s_idx].flush()
    finally:
        while shard_mmaps:
            del shard_mmaps[-1]

    if shard_counts != expected_shard_counts:
        raise IOError(
            f"Cache shard count mismatch for '{split_name}': "
            f"wrote {shard_counts}, expected {expected_shard_counts}."
        )

    # Sanity-check written shard sizes before publishing the completion manifest
    for shard_path, count in zip(shard_paths, shard_counts):
        actual_bytes = os.path.getsize(shard_path)
        expected_bytes = count * record_bytes
        if actual_bytes != expected_bytes:
            raise IOError(
                f"Cache shard size mismatch for {shard_path}: "
                f"got {actual_bytes} bytes, expected {expected_bytes} bytes."
            )

    elapsed = max(time.time() - t0, 1e-6)
    total_mb = (n_samples * record_bytes) / (1024 ** 2)
    print(
        f"[Cache] Finished {split_name}: {n_samples:,} imgs in {elapsed:.1f}s "
        f"({n_samples / elapsed:,.0f} imgs/s, {total_mb:.1f} MB in {split_dir})",
        flush=True,
    )

    meta: Dict[str, object] = {
        "fingerprint": fingerprint,
        "case": case,
        "split_name": split_name,
        "img_size": img_size,
        "storage_dtype": storage_dtype,
        "record_bytes": record_bytes,
        "total_samples": n_samples,
        "shard_paths": shard_paths,
        "shard_counts": shard_counts,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _with_distribute_options(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Attach AutoShardPolicy.DATA so MirroredStrategy splits batches cleanly across GPUs."""
    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = (
        tf.data.experimental.AutoShardPolicy.DATA
    )
    return dataset.with_options(options)


def _build_cached_tf_dataset(
    cache_meta: Dict[str, object],
    batch_size: int = BATCH_SIZE,
    num_classes: int = NUM_CLASSES,
    shuffle: bool = False,
    seed: int = SEED,
) -> tf.data.Dataset:
    """Construct a pure-C++ FixedLengthRecordDataset pipeline over cached binary shards."""
    img_size = int(cache_meta["img_size"])
    storage_dtype = str(cache_meta["storage_dtype"])
    record_bytes = int(cache_meta["record_bytes"])
    total_samples = int(cache_meta["total_samples"])
    shard_paths = [str(p) for p in cache_meta["shard_paths"]]  # type: ignore[union-attr]

    if shuffle and len(shard_paths) > 1:
        shard_ds = tf.data.Dataset.from_tensor_slices(shard_paths).shuffle(
            buffer_size=len(shard_paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )
        dataset = shard_ds.interleave(
            lambda path: tf.data.FixedLengthRecordDataset(
                path,
                record_bytes=record_bytes,
                buffer_size=_READER_BUFFER_BYTES,
            ),
            cycle_length=len(shard_paths),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=False,
        )
    else:
        dataset = tf.data.FixedLengthRecordDataset(
            shard_paths,
            record_bytes=record_bytes,
            buffer_size=_READER_BUFFER_BYTES,
        )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(total_samples, _SHUFFLE_BUFFER_SIZE),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.batch(batch_size)

    if storage_dtype == "uint8":
        def _decode_batch(raw_records: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
            u8 = tf.io.decode_raw(raw_records, tf.uint8)
            labels = tf.one_hot(tf.cast(u8[:, 0], tf.int32), depth=num_classes)
            images = tf.cast(u8[:, 1:], tf.float32) / 255.0
            images = tf.reshape(images, [-1, img_size, img_size, CHANNELS])
            images.set_shape([None, img_size, img_size, CHANNELS])
            labels.set_shape([None, num_classes])
            return images, labels
    else:
        def _decode_batch(raw_records: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
            u16 = tf.io.decode_raw(raw_records, tf.uint16)
            labels = tf.one_hot(tf.cast(u16[:, 0], tf.int32), depth=num_classes)
            # Multiplying uint16 by 0.25 (exact 2^-2) restores bit-exact float32 resize values
            images = (tf.cast(u16[:, 1:], tf.float32) * 0.25) / 255.0
            images = tf.reshape(images, [-1, img_size, img_size, CHANNELS])
            images.set_shape([None, img_size, img_size, CHANNELS])
            labels.set_shape([None, num_classes])
            return images, labels

    dataset = dataset.map(_decode_batch, num_parallel_calls=tf.data.AUTOTUNE)
    num_batches = math.ceil(total_samples / batch_size)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(num_batches))
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return _with_distribute_options(dataset)


def build_tf_dataset(
    filenames: Sequence[str],
    labels: Sequence[int],
    img_size: int,
    batch_size: int = BATCH_SIZE,
    num_classes: int = NUM_CLASSES,
    shuffle: bool = False,
    seed: int = SEED,
) -> tf.data.Dataset:
    """Create an uncached on-the-fly tf.data.Dataset pipeline matching the paper.

    Separates high-concurrency file reads (``num_parallel_calls=32``) from CPU
    JPEG decoding/resizing (``tf.data.AUTOTUNE``) and attaches known cardinality.
    """
    n_samples = len(filenames)
    filenames_tensor = tf.constant(list(filenames), dtype=tf.string)
    labels_tensor = tf.constant(list(labels), dtype=tf.int32)

    dataset = tf.data.Dataset.from_tensor_slices((filenames_tensor, labels_tensor))

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=n_samples,
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _read_file(filename: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        return tf.io.read_file(filename), label

    def _decode_and_resize(
        image_string: tf.Tensor, label: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        image_decoded = tf.io.decode_jpeg(image_string, channels=CHANNELS)
        image_resized = tf.image.resize(image_decoded, [img_size, img_size])
        image_normalized = tf.cast(image_resized, tf.float32) / 255.0
        image_normalized.set_shape([img_size, img_size, CHANNELS])

        one_hot_label = tf.one_hot(label, depth=num_classes)
        return image_normalized, one_hot_label

    dataset = dataset.map(_read_file, num_parallel_calls=32)
    dataset = dataset.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.apply(
        tf.data.experimental.assert_cardinality(math.ceil(n_samples / batch_size))
    )
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return _with_distribute_options(dataset)


def load_datasets(
    case: str = "Case-II",
    paths: Optional[Dict[str, str]] = None,
    base_input_dir: str = "/kaggle/input",
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    verify_disk: bool = True,
    use_cache: bool = True,
    cache_dir: str = _DEFAULT_CACHE_DIR,
    io_workers: int = _DEFAULT_IO_WORKERS,
    split_dfs: Optional[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, np.ndarray]:
    """Load CSV splits, verify image files, and construct train/val/test tf.data pipelines.

    Args:
        case: One of ``"Case-I"``, ``"Case-II"``, ``"Case-III"``, ``"Case-IV"``.
        paths: Optional pre-resolved dictionary from ``resolve_kaggle_paths()``.
        base_input_dir: Root directory passed to ``resolve_kaggle_paths()`` when
            ``paths`` and ``split_dfs`` are None.
        batch_size: Mini-batch size (default: 50, per paper).
        seed: Random seed for shuffling the training dataset (default: 42).
        verify_disk: Whether to verify sample image files exist on disk.
        use_cache: If ``True`` (default), build/reuse a one-time high-concurrency
            local binary shard cache in ``cache_dir`` (``/tmp/age_cnn_cache``) to
            eliminate remote FUSE I/O bottlenecks across 100 epochs on Kaggle.
        cache_dir: Local ephemeral directory for cached shards (default: ``"/tmp/age_cnn_cache"``).
        io_workers: Thread pool size for one-time cache reads (default: 96).
        split_dfs: Optional pre-loaded ``(train_df, valid_df, test_df)`` tuple from
            ``load_split_dataframes()`` to avoid parsing the CSV files twice.

    Returns:
        ``(train_ds, val_ds, test_ds, test_labels)`` where ``test_labels`` is a
        1D NumPy integer array aligned with ``test_ds``.
    """
    if case not in CASE_CONFIGS:
        raise ValueError(f"Unknown case '{case}'. Expected one of {list(CASE_CONFIGS.keys())}.")

    img_size = int(CASE_CONFIGS[case]["img_size"])

    if split_dfs is not None:
        train_df, valid_df, test_df = split_dfs
    else:
        resolved_paths = paths if paths is not None else resolve_kaggle_paths(base_input_dir)
        train_df, valid_df, test_df = load_split_dataframes(
            resolved_paths, verify_disk=verify_disk
        )

    print(
        f"[Data] Loaded splits for {case} ({img_size}x{img_size}x{CHANNELS}): "
        f"train={len(train_df):,}, valid={len(valid_df):,}, test={len(test_df):,} "
        f"| cache={'ON (' + cache_dir + ')' if use_cache else 'OFF'}",
        flush=True,
    )

    if use_cache:
        train_meta = _build_split_cache(
            case=case,
            split_name="train_augmented",
            filenames=train_df["filename"].tolist(),
            labels=train_df["target"].tolist(),
            img_size=img_size,
            cache_dir=cache_dir,
            preserve_order=False,
            num_shards=_DEFAULT_TRAIN_SHARDS,
            io_workers=io_workers,
        )
        valid_meta = _build_split_cache(
            case=case,
            split_name="valid",
            filenames=valid_df["filename"].tolist(),
            labels=valid_df["target"].tolist(),
            img_size=img_size,
            cache_dir=cache_dir,
            preserve_order=True,
            num_shards=1,
            io_workers=io_workers,
        )
        test_meta = _build_split_cache(
            case=case,
            split_name="test",
            filenames=test_df["filename"].tolist(),
            labels=test_df["target"].tolist(),
            img_size=img_size,
            cache_dir=cache_dir,
            preserve_order=True,
            num_shards=1,
            io_workers=io_workers,
        )

        train_ds = _build_cached_tf_dataset(
            train_meta,
            batch_size=batch_size,
            num_classes=NUM_CLASSES,
            shuffle=True,
            seed=seed,
        )
        val_ds = _build_cached_tf_dataset(
            valid_meta,
            batch_size=batch_size,
            num_classes=NUM_CLASSES,
            shuffle=False,
        )
        test_ds = _build_cached_tf_dataset(
            test_meta,
            batch_size=batch_size,
            num_classes=NUM_CLASSES,
            shuffle=False,
        )
    else:
        train_ds = build_tf_dataset(
            filenames=train_df["filename"].tolist(),
            labels=train_df["target"].tolist(),
            img_size=img_size,
            batch_size=batch_size,
            num_classes=NUM_CLASSES,
            shuffle=True,
            seed=seed,
        )
        val_ds = build_tf_dataset(
            filenames=valid_df["filename"].tolist(),
            labels=valid_df["target"].tolist(),
            img_size=img_size,
            batch_size=batch_size,
            num_classes=NUM_CLASSES,
            shuffle=False,
        )
        test_ds = build_tf_dataset(
            filenames=test_df["filename"].tolist(),
            labels=test_df["target"].tolist(),
            img_size=img_size,
            batch_size=batch_size,
            num_classes=NUM_CLASSES,
            shuffle=False,
        )

    test_labels = test_df["target"].to_numpy(dtype=np.int32)
    return train_ds, val_ds, test_ds, test_labels
