"""Test-set evaluation, confusion matrices, and paper benchmark comparison."""

from __future__ import annotations

import itertools
import json
import os
from typing import Any, Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import CLASS_NAMES, PAPER_BENCHMARKS


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: Sequence[str] = CLASS_NAMES,
    normalize: bool = False,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    cmap: Any = plt.cm.Blues,
    show: bool = True,
) -> plt.Figure:
    """Plot and optionally save a raw or row-normalized confusion matrix.

    Matches the formatting style of the authors' ``NewCNN.ipynb`` (``.3f`` for
    normalized values, integer counts for raw matrix, ``Blues`` colormap).
    """
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_display = np.divide(
            cm.astype("float64"),
            row_sums,
            out=np.zeros_like(cm, dtype="float64"),
            where=row_sums != 0,
        )
        default_title = "Normalized Confusion Matrix"
        fmt = ".3f"
    else:
        cm_display = cm
        default_title = "Confusion Matrix (Raw Counts)"
        fmt = "d"

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_display, interpolation="nearest", cmap=cmap)
    ax.set_title(title or default_title, fontsize=15, pad=12)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=11)

    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes, fontsize=11)

    thresh = cm_display.max() / 2.0 if cm_display.size else 0.0
    for i, j in itertools.product(range(cm_display.shape[0]), range(cm_display.shape[1])):
        ax.text(
            j,
            i,
            format(cm_display[i, j], fmt),
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=11,
            color="white" if cm_display[i, j] > thresh else "black",
        )

    ax.set_ylabel("True labels", fontsize=13)
    ax.set_xlabel("Predicted labels", fontsize=13)
    fig.tight_layout()

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Eval] Saved confusion matrix to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def print_paper_comparison_table(
    case: str,
    metrics_dict: Dict[str, float],
) -> pd.DataFrame:
    """Print and return a comparison table between our test metrics and Paper Table 6."""
    paper = PAPER_BENCHMARKS.get(case)
    if paper is None:
        raise ValueError(f"No paper benchmarks defined for case '{case}'.")

    rows = [
        ("Test Accuracy (%)", metrics_dict["test_accuracy"] * 100.0, paper["accuracy"]),
        ("Weighted Precision (%)", metrics_dict["weighted_precision"] * 100.0, paper["precision"]),
        ("Weighted Recall (%)", metrics_dict["weighted_recall"] * 100.0, paper["recall"]),
        ("Weighted F1-Score (%)", metrics_dict["weighted_f1"] * 100.0, paper["f1_score"]),
    ]

    records = []
    for metric_name, ours_val, paper_val in rows:
        delta = ours_val - paper_val
        records.append(
            {
                "Metric": metric_name,
                "Ours": round(ours_val, 2),
                "Paper (Table 6)": round(paper_val, 2),
                "Delta (Ours - Paper)": f"{delta:+.2f}",
            }
        )

    comp_df = pd.DataFrame(records)

    print("\n" + "=" * 72)
    print(f"Comparison vs. Alsaleh & Perkgoz (2023) Table 6 — {case}")
    print("=" * 72)
    print(comp_df.to_string(index=False))
    print("-" * 72)
    print(
        f"Macro Avg (Ours) -> Precision: {metrics_dict['macro_precision'] * 100:.2f}% | "
        f"Recall: {metrics_dict['macro_recall'] * 100:.2f}% | "
        f"F1-Score: {metrics_dict['macro_f1'] * 100:.2f}%"
    )
    print("=" * 72 + "\n")

    return comp_df


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    test_labels: Sequence[int] | np.ndarray,
    case: str = "Case-II",
    output_dir: str = "/kaggle/working",
    show_plots: bool = True,
) -> Dict[str, Any]:
    """Evaluate a trained model on the test set and generate reports & confusion matrices.

    Args:
        model: Trained Keras model.
        test_ds: Unshuffled test ``tf.data.Dataset`` yielding ``(images, one_hot_labels)``.
        test_labels: Ground-truth integer labels (or one-hot labels) matching ``test_ds`` order.
        case: Case identifier (``"Case-I"`` .. ``"Case-IV"``).
        output_dir: Directory where confusion matrices and JSON summary are saved.
        show_plots: Whether to display figures via ``plt.show()``.

    Returns:
        Dictionary containing scalar test metrics, classification report text,
        raw/normalized confusion matrices, comparison DataFrame, and saved artifact paths.
    """
    os.makedirs(output_dir, exist_ok=True)

    y_true = np.asarray(test_labels)
    if y_true.ndim > 1:
        y_true = np.argmax(y_true, axis=-1)
    y_true = y_true.astype(np.int32)

    eval_results = model.evaluate(test_ds, verbose=1)
    test_loss = float(eval_results[0])
    test_acc_keras = float(eval_results[1])

    y_prob = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_prob, axis=-1).astype(np.int32)

    if len(y_pred) != len(y_true):
        raise ValueError(
            f"Prediction count ({len(y_pred)}) does not match test_labels count ({len(y_true)})."
        )

    test_acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print(f"\n[Eval] {case} Test Loss     = {test_loss:.4f}")
    print(f"[Eval] {case} Test Accuracy = {test_acc:.4f} ({test_acc * 100:.2f}%)")
    if abs(test_acc - test_acc_keras) > 1e-4:
        print(f"[Eval] Keras evaluate() Accuracy = {test_acc_keras:.4f}")

    report_str = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    print("\nClassification Report:")
    print(report_str)

    cm_raw = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype("float64"),
        row_sums,
        out=np.zeros_like(cm_raw, dtype="float64"),
        where=row_sums != 0,
    )

    raw_cm_path = os.path.join(output_dir, f"confusion_matrix_{case}_raw.png")
    norm_cm_path = os.path.join(output_dir, f"confusion_matrix_{case}_normalized.png")

    plot_confusion_matrix(
        cm_raw,
        classes=CLASS_NAMES,
        normalize=False,
        title=f"Confusion Matrix (Raw) — {case}",
        save_path=raw_cm_path,
        show=show_plots,
    )
    plot_confusion_matrix(
        cm_raw,
        classes=CLASS_NAMES,
        normalize=True,
        title=f"Confusion Matrix (Normalized) — {case}",
        save_path=norm_cm_path,
        show=show_plots,
    )

    metrics_summary = {
        "case": case,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
    }

    comparison_df = print_paper_comparison_table(case, metrics_summary)

    summary_json_path = os.path.join(output_dir, f"evaluation_summary_{case}.json")
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                **metrics_summary,
                "paper_benchmark": PAPER_BENCHMARKS.get(case, {}),
                "confusion_matrix_raw": cm_raw.tolist(),
                "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
            },
            handle,
            indent=2,
        )
    print(f"[Eval] Saved evaluation summary to: {summary_json_path}")

    return {
        **metrics_summary,
        "classification_report": report_str,
        "confusion_matrix_raw": cm_raw,
        "confusion_matrix_norm": cm_norm,
        "comparison_table": comparison_df,
        "raw_cm_path": raw_cm_path,
        "norm_cm_path": norm_cm_path,
        "summary_json_path": summary_json_path,
    }
