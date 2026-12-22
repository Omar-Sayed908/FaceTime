"""Exact CNN architecture builder for Alsaleh & Perkgoz (2023) Cases I–IV.

Verified directly against Table 4 of the paper and the authors' official
pretrained .h5 models in AE/Case-*/IO/:
- GlorotUniform kernel initialization & Zeros bias initialization
- 3x3 Conv2D layers with padding='same' and ReLU activation
- BatchNormalization(axis=1, momentum=0.99, epsilon=0.001) on every BN layer
- MaxPooling2D(pool_size=(2, 2)) after conv blocks
- Case-III (50x50): removes ONLY MaxPooling2D_4 (22 layers, 616,760 params)
- Case-IV (25x25): removes entire 128-filter Block 3 (Conv2D_3, BN_3, Conv2D_32,
  BN_32, MaxPooling2D_3) AND MaxPooling2D_4 (17 layers, 247,464 params)
- GlobalMaxPooling2D -> Dense(128, relu) -> BatchNormalization(axis=1) -> Dense(8, softmax)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, initializers, layers

from src.config import CASE_CONFIGS, NUM_CLASSES


def _glorot(seed: Optional[int] = None) -> initializers.GlorotUniform:
    return initializers.GlorotUniform(seed=seed)


def build_model(
    case: str = "Case-II",
    num_classes: int = NUM_CLASSES,
    seed: Optional[int] = None,
) -> Model:
    """Build the exact CNN architecture from Alsaleh & Perkgoz (2023) for the given case.

    Args:
        case: One of ``"Case-I"`` (200x200), ``"Case-II"`` (100x100),
            ``"Case-III"`` (50x50), or ``"Case-IV"`` (25x25).
        num_classes: Number of output age-group classes (default: 8).
        seed: Optional seed passed to ``GlorotUniform`` initializers.

    Returns:
        Uncompiled ``tf.keras.Model`` with exact architecture and parameter counts.
    """
    if case not in CASE_CONFIGS:
        raise ValueError(
            f"Invalid case '{case}'. Must be one of {list(CASE_CONFIGS.keys())}."
        )

    cfg = CASE_CONFIGS[case]
    input_shape = tuple(cfg["input_shape"])  # type: ignore[arg-type]
    include_block3 = bool(cfg["include_block3"])
    include_pool4 = bool(cfg["include_pool4"])

    inputs = layers.Input(shape=input_shape, name="input_1")

    # Block 1: 32 filters x 2 + MaxPooling2D
    x = layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        kernel_initializer=_glorot(seed),
        bias_initializer="zeros",
        name="Conv2D_1",
    )(inputs)
    x = layers.BatchNormalization(
        axis=1, momentum=0.99, epsilon=0.001, name="BatchNormalization_1"
    )(x)
    x = layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        kernel_initializer=_glorot(seed),
        bias_initializer="zeros",
        name="Conv2D_11",
    )(x)
    x = layers.BatchNormalization(
        axis=1, momentum=0.99, epsilon=0.001, name="BatchNormalization_11"
    )(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding="valid", name="MaxPooling2D_1")(x)

    # Block 2: 64 filters x 2 + MaxPooling2D
    x = layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        kernel_initializer=_glorot(seed),
        bias_initializer="zeros",
        name="Conv2D_2",
    )(x)
    x = layers.BatchNormalization(
        axis=1, momentum=0.99, epsilon=0.001, name="BatchNormalization_2"
    )(x)
    x = layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        kernel_initializer=_glorot(seed),
        bias_initializer="zeros",
        name="Conv2D_22",
    )(x)
    x = layers.BatchNormalization(
        axis=1, momentum=0.99, epsilon=0.001, name="BatchNormalization_22"
    )(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding="valid", name="MaxPooling2D_2")(x)

    # Block 3: 128 filters x 2 + MaxPooling2D (present in Case-I, Case-II, Case-III; omitted in Case-IV)
    if include_block3:
        x = layers.Conv2D(
            filters=128,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="same",
            activation="relu",
            kernel_initializer=_glorot(seed),
            bias_initializer="zeros",
            name="Conv2D_3",
        )(x)
        x = layers.BatchNormalization(
            axis=1, momentum=0.99, epsilon=0.001, name="BatchNormalization_3"
        )(x)
        x = layers.Conv2D(
            filters=128,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="same",
            activation="relu",
            kernel_initializer=_glorot(seed),
            bias_initializer="zeros",
            name="Conv2D_32",
        )(x)
        x = layers.BatchNormalization(
            axis=1, momentum=0.99, epsilon=0.001, name="BatchNormalization_32"
        )(x)
        x = layers.MaxPooling2D(
            pool_size=(2, 2), strides=(2, 2), padding="valid", name="MaxPooling2D_3"
        )(x)

    # Block 4: 256 filters (+ MaxPooling2D_4 only in Case-I and Case-II)
    x = layers.Conv2D(
        filters=256,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        kernel_initializer=_glorot(seed),
        bias_initializer="zeros",
        name="Conv2D_4",
    )(x)
    x = layers.BatchNormalization(
        axis=1, momentum=0.99, epsilon=0.001, name="BatchNormalization_4"
    )(x)
    if include_pool4:
        x = layers.MaxPooling2D(
            pool_size=(2, 2), strides=(2, 2), padding="valid", name="MaxPooling2D_4"
        )(x)

    # Global Max Pooling & Classification Head
    x = layers.GlobalMaxPooling2D(name="global_max_pooling2d")(x)
    x = layers.Dense(
        units=128,
        activation="relu",
        kernel_initializer=_glorot(seed),
        bias_initializer="zeros",
        name="dense",
    )(x)
    x = layers.BatchNormalization(
        axis=1, momentum=0.99, epsilon=0.001, name="batch_normalization"
    )(x)
    outputs = layers.Dense(
        units=num_classes,
        activation="softmax",
        kernel_initializer=_glorot(seed),
        bias_initializer="zeros",
        dtype="float32",
        name="dense_1",
    )(x)

    return Model(inputs=inputs, outputs=outputs, name="Age_model")


def count_model_params(model: Model) -> Dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts (Keras 2 & 3 safe)."""
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))
    total = int(model.count_params())
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": non_trainable,
    }


def _inspect_h5_reference(h5_path: Path) -> Dict[str, object]:
    """Read layer names, BN axes, and parameter counts directly from a reference .h5 file."""
    import h5py

    with h5py.File(h5_path, "r") as handle:
        raw_cfg = handle.attrs["model_config"]
        if isinstance(raw_cfg, bytes):
            raw_cfg = raw_cfg.decode("utf-8")
        model_cfg = json.loads(raw_cfg)
        h5_layers = model_cfg["config"]["layers"]

        total = 0
        trainable = 0
        non_trainable = 0

        def _visit(name: str, obj: object) -> None:
            nonlocal total, trainable, non_trainable
            if isinstance(obj, h5py.Dataset):
                n_params = int(np.prod(obj.shape))
                total += n_params
                if "moving_mean" in name or "moving_variance" in name:
                    non_trainable += n_params
                else:
                    trainable += n_params

        handle["model_weights"].visititems(_visit)

    return {
        "layer_names": [layer["config"]["name"] for layer in h5_layers],
        "layer_classes": [layer["class_name"] for layer in h5_layers],
        "bn_axes": [
            layer["config"]["axis"]
            for layer in h5_layers
            if layer["class_name"] == "BatchNormalization"
        ],
        "total": total,
        "trainable": trainable,
        "non_trainable": non_trainable,
    }


def verify_all_cases(ae_repo_dir: Optional[str] = None) -> None:
    """Build all 4 cases and verify exact parameter & layer alignment with the authors' .h5 models."""
    repo_root = Path(__file__).resolve().parent.parent
    if ae_repo_dir is not None:
        ae_root = Path(ae_repo_dir)
    elif (repo_root / "AE").is_dir():
        ae_root = repo_root / "AE"
    else:
        ae_root = repo_root.parent / "AE"

    h5_candidates = {
        "Case-I": ae_root / "Case-I" / "IO" / "final_cnn_model_afterTraining_acc_0.878.h5",
        "Case-II": ae_root / "Case-II" / "IO" / "final_cnn_model_afterTraining_acc_0.892.h5",
        "Case-III": ae_root / "Case-III" / "IO" / "final_cnn_model_afterTraining_acc_0.892.h5",
        "Case-IV": ae_root / "Case-IV" / "IO" / "final_cnn_model_afterTraining_acc_0.82.h5",
    }

    header = (
        f"{'Case':<10} | {'Input Shape':<13} | {'Layers':>6} | "
        f"{'Total Params':>12} | {'Trainable':>10} | {'Non-Train':>9} | {'Status'}"
    )
    print(header)
    print("-" * len(header))

    for case, cfg in CASE_CONFIGS.items():
        model = build_model(case=case)
        counts = count_model_params(model)
        n_layers = len(model.layers)

        assert n_layers == cfg["expected_layers"], (
            f"{case} layer count mismatch: got {n_layers}, expected {cfg['expected_layers']}"
        )
        assert counts["total"] == cfg["expected_total_params"], (
            f"{case} total params mismatch: got {counts['total']}, "
            f"expected {cfg['expected_total_params']}"
        )
        assert counts["trainable"] == cfg["expected_trainable_params"], (
            f"{case} trainable params mismatch: got {counts['trainable']}, "
            f"expected {cfg['expected_trainable_params']}"
        )
        assert counts["non_trainable"] == cfg["expected_non_trainable_params"], (
            f"{case} non-trainable params mismatch: got {counts['non_trainable']}, "
            f"expected {cfg['expected_non_trainable_params']}"
        )

        status = "MATCH (config)"
        h5_path = h5_candidates[case]
        if h5_path.is_file():
            ref = _inspect_h5_reference(h5_path)
            built_names = [layer.name for layer in model.layers]
            built_classes = [layer.__class__.__name__ for layer in model.layers]
            assert built_names == ref["layer_names"], (
                f"{case} layer names differ from {h5_path.name}: {built_names} vs {ref['layer_names']}"
            )
            assert built_classes == ref["layer_classes"], (
                f"{case} layer classes differ from {h5_path.name}: {built_classes} vs {ref['layer_classes']}"
            )
            assert counts["total"] == ref["total"]
            assert counts["trainable"] == ref["trainable"]
            assert counts["non_trainable"] == ref["non_trainable"]
            status = f"EXACT MATCH ({h5_path.name})"

        print(
            f"{case:<10} | {str(cfg['input_shape']):<13} | {n_layers:>6} | "
            f"{counts['total']:>12,} | {counts['trainable']:>10,} | "
            f"{counts['non_trainable']:>9,} | {status}"
        )

    print("\nAll 4 cases verified successfully!")


if __name__ == "__main__":
    verify_all_cases()
