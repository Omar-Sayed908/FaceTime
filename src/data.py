"""Data loading, dynamic Kaggle path rewriting, and tf.data.Dataset pipelines.

Reproduces the preprocessing pipeline of Alsaleh & Perkgoz (2023):
- Grayscale decoding (channels=1)
- Resizing to case target dimensions ([img_size, img_size])
- Min-max normalization (/ 255.0) to [0, 1]
- One-hot encoding for 8 age-group classes
- Mini-batch size 50 with tf.data.AUTOTUNE prefetching
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Tuple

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


def build_tf_dataset(
    filenames: Sequence[str],
    labels: Sequence[int],
    img_size: int,
    batch_size: int = BATCH_SIZE,
    num_classes: int = NUM_CLASSES,
    shuffle: bool = False,
    seed: int = SEED,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset pipeline matching the paper's preprocessing.

    Shuffling (when enabled for training) is applied to lightweight ``(filename, label)``
    slices *before* image decoding so the entire dataset is uniformly shuffled with
    negligible memory overhead.
    """
    filenames_tensor = tf.constant(list(filenames), dtype=tf.string)
    labels_tensor = tf.constant(list(labels), dtype=tf.int32)

    dataset = tf.data.Dataset.from_tensor_slices((filenames_tensor, labels_tensor))

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(filenames),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _parse_image(filename: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        image_string = tf.io.read_file(filename)
        image_decoded = tf.io.decode_jpeg(image_string, channels=CHANNELS)
        image_resized = tf.image.resize(image_decoded, [img_size, img_size])
        image_normalized = tf.cast(image_resized, tf.float32) / 255.0
        image_normalized.set_shape([img_size, img_size, CHANNELS])

        one_hot_label = tf.one_hot(label, depth=num_classes)
        return image_normalized, one_hot_label

    dataset = dataset.map(_parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def load_datasets(
    case: str = "Case-II",
    paths: Optional[Dict[str, str]] = None,
    base_input_dir: str = "/kaggle/input",
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    verify_disk: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, np.ndarray]:
    """Load CSV splits, verify image files, and construct train/val/test tf.data pipelines.

    Args:
        case: One of ``"Case-I"``, ``"Case-II"``, ``"Case-III"``, ``"Case-IV"``.
        paths: Optional pre-resolved dictionary from ``resolve_kaggle_paths()``.
        base_input_dir: Root directory passed to ``resolve_kaggle_paths()`` when
            ``paths`` is None.
        batch_size: Mini-batch size (default: 50, per paper).
        seed: Random seed for shuffling the training dataset (default: 42).
        verify_disk: Whether to verify sample image files exist on disk.

    Returns:
        ``(train_ds, val_ds, test_ds, test_labels)`` where ``test_labels`` is a
        1D NumPy integer array aligned with ``test_ds``.
    """
    if case not in CASE_CONFIGS:
        raise ValueError(f"Unknown case '{case}'. Expected one of {list(CASE_CONFIGS.keys())}.")

    img_size = int(CASE_CONFIGS[case]["img_size"])
    resolved_paths = paths if paths is not None else resolve_kaggle_paths(base_input_dir)

    train_df, valid_df, test_df = load_split_dataframes(
        resolved_paths, verify_disk=verify_disk
    )

    print(
        f"[Data] Loaded splits for {case} ({img_size}x{img_size}x{CHANNELS}): "
        f"train={len(train_df):,}, valid={len(valid_df):,}, test={len(test_df):,}"
    )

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
