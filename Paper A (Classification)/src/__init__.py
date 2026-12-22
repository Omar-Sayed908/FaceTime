"""Modular implementation of Alsaleh & Perkgoz (2023) Age Group Estimation CNN."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "BATCH_SIZE": "src.config",
    "CASE_CONFIGS": "src.config",
    "CHANNELS": "src.config",
    "CLASS_NAMES": "src.config",
    "CSV_FILENAMES": "src.config",
    "EPOCHS": "src.config",
    "LEARNING_RATE": "src.config",
    "NUM_CLASSES": "src.config",
    "PAPER_BENCHMARKS": "src.config",
    "SEED": "src.config",
    "resolve_kaggle_paths": "src.config",
    "rewrite_image_paths": "src.data",
    "verify_files_exist": "src.data",
    "load_split_dataframes": "src.data",
    "build_tf_dataset": "src.data",
    "load_datasets": "src.data",
    "build_model": "src.model",
    "count_model_params": "src.model",
    "verify_all_cases": "src.model",
    "configure_accelerator": "src.train",
    "get_checkpoint_path": "src.train",
    "plot_training_history": "src.train",
    "train_model": "src.train",
    "evaluate_model": "src.evaluate",
    "plot_confusion_matrix": "src.evaluate",
    "print_paper_comparison_table": "src.evaluate",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    module = import_module(module_name)
    return getattr(module, name)
