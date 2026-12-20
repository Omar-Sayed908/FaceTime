"""Configuration, hyperparameters, paper benchmarks, and Kaggle path resolver.

Implements constants and utilities for:
"A space and time efficient convolutional neural network for age group estimation
from facial images" (Alsaleh & Perkgoz, 2023, PeerJ Computer Science).
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# Default training hyperparameters from Alsaleh & Perkgoz (2023)
EPOCHS: int = 100
BATCH_SIZE: int = 50
LEARNING_RATE: float = 0.001
SEED: int = 42
NUM_CLASSES: int = 8
CHANNELS: int = 1

# Eight age-group target classes (Table 1 of the paper)
CLASS_NAMES: List[str] = [
    "0-2",
    "3-7",
    "8-14",
    "15-20",
    "21-27",
    "28-45",
    "46-65",
    "66+",
]

# Official CSV split filenames provided by the authors
CSV_FILENAMES: Dict[str, str] = {
    "train_csv": "filenames_age_target_train_augmented.csv",
    "valid_csv": "filenames_age_target_valid.csv",
    "test_csv": "filenames_age_target_test.csv",
}

# Sentinel image filenames used to disambiguate dataset folders when slugs vary on Kaggle
_AUGMENTED_SENTINEL = "43_77_rot_pos40.jpg"
_COMBINED_SENTINEL = "26_2270.jpg"

# Architecture & expected parameter counts verified directly from authors' .h5 models
CASE_CONFIGS: Dict[str, Dict[str, object]] = {
    "Case-I": {
        "img_size": 200,
        "input_shape": (200, 200, CHANNELS),
        "include_block3": True,
        "include_pool4": True,
        "expected_layers": 23,
        "expected_total_params": 618_940,
        "expected_trainable_params": 617_234,
        "expected_non_trainable_params": 1_706,
        "paper_accuracy": 86.58,
    },
    "Case-II": {
        "img_size": 100,
        "input_shape": (100, 100, CHANNELS),
        "include_block3": True,
        "include_pool4": True,
        "expected_layers": 23,
        "expected_total_params": 617_488,
        "expected_trainable_params": 616_508,
        "expected_non_trainable_params": 980,
        "paper_accuracy": 87.82,
    },
    "Case-III": {
        "img_size": 50,
        "input_shape": (50, 50, CHANNELS),
        "include_block3": True,
        "include_pool4": False,
        "expected_layers": 22,
        "expected_total_params": 616_760,
        "expected_trainable_params": 616_144,
        "expected_non_trainable_params": 616,
        "paper_accuracy": 86.38,
    },
    "Case-IV": {
        "img_size": 25,
        "input_shape": (25, 25, CHANNELS),
        "include_block3": False,
        "include_pool4": False,
        "expected_layers": 17,
        "expected_total_params": 247_464,
        "expected_trainable_params": 247_048,
        "expected_non_trainable_params": 416,
        "paper_accuracy": 81.73,
    },
}

# Paper benchmark metrics from Table 5 (training time) and Table 6 (test metrics, %)
PAPER_BENCHMARKS: Dict[str, Dict[str, float]] = {
    "Case-I": {
        "accuracy": 86.58,
        "precision": 86.61,
        "recall": 86.58,
        "f1_score": 86.58,  # Note: NewCNN.ipynb & page 13 text report 86.55%
        "avg_epoch_time_s": 1000.0,
        "total_train_time_s": 100000.0,
    },
    "Case-II": {
        "accuracy": 87.82,
        "precision": 88.04,
        "recall": 87.82,
        "f1_score": 87.84,
        "avg_epoch_time_s": 310.0,
        "total_train_time_s": 31000.0,
    },
    "Case-III": {
        "accuracy": 86.38,
        "precision": 86.70,
        "recall": 86.39,
        "f1_score": 86.41,
        "avg_epoch_time_s": 204.0,
        "total_train_time_s": 20400.0,
    },
    "Case-IV": {
        "accuracy": 81.73,
        "precision": 82.05,
        "recall": 81.73,
        "f1_score": 81.66,
        "avg_epoch_time_s": 186.0,
        "total_train_time_s": 18600.0,
    },
}

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _inspect_directory_fast(
    directory: str,
    max_entries_before_leaf_stop: int = 40,
    image_leaf_threshold: int = 5,
) -> tuple[bool, List[str]]:
    """Inspect a directory without iterating over hundreds of thousands of image files.

    Returns:
        (has_images, subdirectories)
    """
    has_images = False
    image_count = 0
    subdirs: List[str] = []

    try:
        with os.scandir(directory) as entries:
            for idx, entry in enumerate(entries):
                try:
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append(entry.path)
                    elif entry.name.lower().endswith(_IMAGE_EXTENSIONS):
                        has_images = True
                        image_count += 1
                        if image_count >= image_leaf_threshold and not subdirs:
                            # Flat image directory (e.g., 33k-234k JPEGs); stop scanning early.
                            break
                except OSError:
                    continue
                if idx >= max_entries_before_leaf_stop and image_count >= image_leaf_threshold:
                    break
    except OSError:
        return False, []

    return has_images, subdirs


def _score_image_dir(path_str: str, target: str) -> int:
    """Rank candidate image directories for 'augmented' vs 'combined'."""
    norm = path_str.lower().replace("-", "_")
    base = os.path.basename(norm)
    score = 0

    if target == "augmented":
        if os.path.isfile(os.path.join(path_str, _AUGMENTED_SENTINEL)):
            score += 100
        if base == "combined_augmented_dataset":
            score += 50
        elif "combined_augmented_dataset" in norm:
            score += 35
        elif "augment" in norm:
            score += 20
        else:
            score -= 50
    else:
        if os.path.isfile(os.path.join(path_str, _COMBINED_SENTINEL)) and not os.path.isfile(
            os.path.join(path_str, _AUGMENTED_SENTINEL)
        ):
            score += 100
        if "augment" in norm:
            score -= 100
        if base == "combined_dataset":
            score += 50
        elif "combined_dataset" in norm:
            score += 35
        elif "combined" in norm:
            score += 15
        else:
            score -= 50

    return score


def resolve_kaggle_paths(
    base_input_dir: str = "/kaggle/input",
    extra_search_dirs: Optional[Iterable[str]] = None,
    max_depth: int = 5,
) -> Dict[str, str]:
    """Automatically locate dataset image directories and CSV split files on Kaggle.

    Handles Kaggle's nested unzip layout (e.g.
    ``/kaggle/input/combined-augmented-dataset/combined_augmented_dataset/`` or
    ``/kaggle/input/combined_dataset/combined_dataset/``) without iterating over
    all 234,400+ image files.

    Args:
        base_input_dir: Primary root directory to search (default: ``"/kaggle/input"``).
        extra_search_dirs: Optional additional directories to search for CSV splits
            or image folders (e.g., cloned repo paths).
        max_depth: Maximum folder depth to descend below each search root.

    Returns:
        Dictionary containing resolved paths for:
        ``augmented_dir``, ``combined_dir``, ``train_csv``, ``valid_csv``, ``test_csv``.

    Raises:
        FileNotFoundError: If any required directory or CSV file cannot be located.
    """
    project_root = Path(__file__).resolve().parent.parent
    search_roots: List[str] = [base_input_dir]

    if extra_search_dirs:
        search_roots.extend(str(p) for p in extra_search_dirs)

    # Helpful fallback roots for CSVs if hosted inside the cloned repository or working dir
    fallback_csv_roots = [
        str(project_root / "data"),
        str(project_root / "AE"),
        "/kaggle/working",
    ]
    for root in fallback_csv_roots:
        if root not in search_roots and os.path.isdir(root):
            search_roots.append(root)

    found_csvs: Dict[str, str] = {}
    image_dirs: List[str] = []
    visited = set()

    for root in search_roots:
        if not os.path.isdir(root):
            continue
        queue: deque[tuple[str, int]] = deque([(os.path.abspath(root), 0)])

        while queue:
            current_dir, depth = queue.popleft()
            if current_dir in visited:
                continue
            visited.add(current_dir)

            # O(1) lookup for each required CSV split in the current directory
            for key, csv_name in CSV_FILENAMES.items():
                if key not in found_csvs:
                    candidate = os.path.join(current_dir, csv_name)
                    if os.path.isfile(candidate):
                        found_csvs[key] = candidate

            has_images, subdirs = _inspect_directory_fast(current_dir)
            if has_images:
                image_dirs.append(current_dir)

            if depth < max_depth:
                for sub in subdirs:
                    # Skip hidden directories (e.g., .git)
                    if not os.path.basename(sub).startswith("."):
                        queue.append((sub, depth + 1))

    augmented_dir: Optional[str] = None
    combined_dir: Optional[str] = None

    if image_dirs:
        aug_ranked = sorted(
            image_dirs, key=lambda d: _score_image_dir(d, "augmented"), reverse=True
        )
        if _score_image_dir(aug_ranked[0], "augmented") > 0:
            augmented_dir = aug_ranked[0]

        comb_ranked = sorted(
            image_dirs, key=lambda d: _score_image_dir(d, "combined"), reverse=True
        )
        if _score_image_dir(comb_ranked[0], "combined") > 0:
            combined_dir = comb_ranked[0]

    resolved: Dict[str, Optional[str]] = {
        "augmented_dir": augmented_dir,
        "combined_dir": combined_dir,
        "train_csv": found_csvs.get("train_csv"),
        "valid_csv": found_csvs.get("valid_csv"),
        "test_csv": found_csvs.get("test_csv"),
    }

    missing = [key for key, value in resolved.items() if value is None]
    if missing:
        raise FileNotFoundError(
            f"Could not resolve required Kaggle paths: {missing}. "
            f"Searched roots: {search_roots}. "
            f"Partially resolved: {resolved}"
        )

    return {k: str(v) for k, v in resolved.items()}
