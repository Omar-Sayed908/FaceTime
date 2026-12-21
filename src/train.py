"""Training pipeline, callbacks, and history visualization for Age Group CNN."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from src.config import EPOCHS, LEARNING_RATE, PAPER_BENCHMARKS

# Exact power-of-2 static loss scaling (2^9) for mixed_float16: prevents FP16
# gradient underflow without overflowing 65,504 or triggering Keras 3's
# LossScaleOptimizer multi-replica finiteness bug under MirroredStrategy.
MIXED_PRECISION_LOSS_SCALE: float = 512.0


def configure_accelerator(
    mixed_precision: Union[bool, str, None] = "auto",
) -> tf.distribute.Strategy:
    """Configure GPU memory growth, Tensor Core mixed precision, and distribution strategy.

    Args:
        mixed_precision: Precision mode:
            - ``"auto"`` (default): enables ``"mixed_float16"`` when all physical GPUs
              support Tensor Cores (compute capability >= 7.0, e.g., Tesla T4 sm_75),
              and stays ``"float32"`` on older GPUs (e.g., Pascal P100 sm_60) or CPU.
            - ``True`` or ``"mixed_float16"``: force ``"mixed_float16"``.
            - ``False``, ``None``, or ``"float32"``: force ``"float32"``.

    Returns:
        ``tf.distribute.MirroredStrategy()`` when multiple GPUs are available,
        otherwise ``tf.distribute.get_strategy()`` (clean 1-GPU / CPU fallback).
    """
    gpus = tf.config.list_physical_devices("GPU")
    gpu_summaries: List[str] = []
    compute_capabilities: List[Optional[tuple]] = []

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

        dev_name = gpu.name
        cc: Optional[tuple] = None
        try:
            details = tf.config.experimental.get_device_details(gpu) or {}
            dev_name = str(details.get("device_name", gpu.name))
            raw_cc = details.get("compute_capability")
            if raw_cc is not None:
                cc = tuple(int(v) for v in raw_cc)
        except Exception:
            pass

        compute_capabilities.append(cc)
        cc_str = f"sm_{cc[0]}{cc[1]}" if cc and len(cc) >= 2 else "unknown CC"
        gpu_summaries.append(f"{dev_name} ({cc_str})")

    if isinstance(mixed_precision, bool):
        policy_name = "mixed_float16" if mixed_precision else "float32"
    elif mixed_precision is None:
        policy_name = "float32"
    elif isinstance(mixed_precision, str):
        mp_norm = mixed_precision.strip().lower()
        if mp_norm == "mixed_float16":
            policy_name = "mixed_float16"
        elif mp_norm == "float32":
            policy_name = "float32"
        elif mp_norm == "auto":
            has_tensor_cores = bool(gpus) and all(
                cc is not None and cc >= (7, 0) for cc in compute_capabilities
            )
            policy_name = "mixed_float16" if has_tensor_cores else "float32"
        else:
            raise ValueError(
                f"Unsupported mixed_precision='{mixed_precision}'. "
                "Expected 'auto', 'mixed_float16', 'float32', True, or False."
            )
    else:
        raise ValueError(
            f"Unsupported mixed_precision type: {type(mixed_precision).__name__}."
        )

    tf.keras.mixed_precision.set_global_policy(policy_name)
    active_policy = tf.keras.mixed_precision.global_policy()

    if len(gpus) > 1:
        strategy: tf.distribute.Strategy = tf.distribute.MirroredStrategy()
    else:
        strategy = tf.distribute.get_strategy()

    gpu_info = ", ".join(gpu_summaries) if gpu_summaries else "None (CPU fallback)"
    print(
        f"[Runtime] GPUs ({len(gpus)}): {gpu_info}",
        flush=True,
    )
    print(
        f"[Runtime] Strategy: {strategy.__class__.__name__} "
        f"(replicas={strategy.num_replicas_in_sync}) | "
        f"Dtype policy: {active_policy.name} "
        f"(compute={active_policy.compute_dtype}, variable={active_policy.variable_dtype})",
        flush=True,
    )
    return strategy


class LiveLogCallback(tf.keras.callbacks.Callback):
    """Print one flushed summary line per epoch for live Kaggle background logs."""

    def __init__(self, total_epochs: int) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self._start_time = 0.0
        self._first_batch_logged = False

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        self._start_time = time.time()

    def on_train_batch_end(self, batch: int, logs: Optional[Dict[str, float]] = None) -> None:
        if not self._first_batch_logged:
            self._first_batch_logged = True
            elapsed = time.time() - self._start_time
            print(
                f"[Train] First training step batch completed in {elapsed:.1f}s — "
                f"GPU execution active",
                flush=True,
            )

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        logs = logs or {}
        elapsed = time.time() - self._start_time
        print(
            f"[Epoch {epoch + 1:03d}/{self.total_epochs:03d}] "
            f"time={elapsed:.1f}s | "
            f"loss={logs.get('loss', 0.0):.4f} | acc={logs.get('accuracy', 0.0):.4f} | "
            f"val_loss={logs.get('val_loss', 0.0):.4f} | val_acc={logs.get('val_accuracy', 0.0):.4f}",
            flush=True,
        )


def get_checkpoint_path(
    case: str,
    output_dir: str = "/kaggle/working",
    ext: str = ".keras",
) -> str:
    """Return the standardized checkpoint filepath for a given experiment case."""
    ext_clean = ext if ext.startswith(".") else f".{ext}"
    return os.path.join(output_dir, f"best_model_{case}{ext_clean}")


def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    case: str = "Case-II",
    output_dir: str = "/kaggle/working",
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    use_early_stopping: bool = False,
    early_stopping_patience: int = 20,
    checkpoint_ext: str = ".keras",
    jit_compile: Union[bool, str] = False,
    steps_per_execution: Optional[int] = None,
    strategy: Optional[tf.distribute.Strategy] = None,
) -> tf.keras.callbacks.History:
    """Compile and train the Age Group CNN matching Alsaleh & Perkgoz (2023).

    Args:
        model: Keras model returned by ``build_model(case)``.
        train_ds: Training ``tf.data.Dataset`` (shuffled & batched).
        val_ds: Validation ``tf.data.Dataset`` (batched, unshuffled).
        case: Case identifier (``"Case-I"`` .. ``"Case-IV"``).
        output_dir: Directory for checkpoints and CSV logs (default: ``"/kaggle/working"``).
        epochs: Number of epochs (default: 100, matching Table 5 of the paper).
        lr: Adam learning rate (default: 0.001, matching paper & .h5 training config).
        use_early_stopping: Whether to enable ``EarlyStopping`` on ``val_accuracy``
            (default: ``False`` to run the full 100 epochs as in the paper).
        early_stopping_patience: Patience epochs if ``use_early_stopping=True``.
        checkpoint_ext: Checkpoint format extension (``".keras"`` or ``".h5"``).
        jit_compile: Passed to ``model.compile()`` on single-device runs. Always
            forced to ``False`` when ``num_replicas_in_sync > 1`` (required by
            ``MirroredStrategy``).
        steps_per_execution: Number of batches executed per C++ graph call. Defaults
            to ``1`` when ``num_replicas_in_sync > 1`` (required to avoid Keras 3's
            ``multi_step_on_iterator`` placeholder error under ``MirroredStrategy``),
            and ``32`` on single-device runs.
        strategy: Optional ``tf.distribute.Strategy`` from ``configure_accelerator()``.

    Returns:
        Keras ``History`` object (with ``checkpoint_path``, ``log_path``, and
        ``elapsed_seconds`` attributes attached for convenience).
    """
    os.makedirs(output_dir, exist_ok=True)

    checkpoint_path = get_checkpoint_path(case=case, output_dir=output_dir, ext=checkpoint_ext)
    log_path = os.path.join(output_dir, f"training_log_{case}.csv")

    active_strategy = (
        strategy
        or getattr(model, "_distribute_strategy", None)
        or tf.distribute.get_strategy()
    )
    num_replicas = int(getattr(active_strategy, "num_replicas_in_sync", 1))

    if (
        num_replicas > 1
        and getattr(model, "_distribute_strategy", None) is not active_strategy
    ):
        print(
            f"[Train] Re-instantiating model inside {active_strategy.__class__.__name__} "
            f"scope ({num_replicas} replicas)...",
            flush=True,
        )
        weights = model.get_weights()
        with active_strategy.scope():
            scoped_model = tf.keras.models.clone_model(model)
            scoped_model.set_weights(weights)
        model = scoped_model

    if num_replicas > 1:
        if steps_per_execution is not None and int(steps_per_execution) > 1:
            print(
                f"[Train] Clamping steps_per_execution={steps_per_execution} -> 1 "
                "for MirroredStrategy compatibility in Keras 3.",
                flush=True,
            )
        effective_steps_per_exec = 1
        effective_jit: Union[bool, str] = False
    else:
        effective_steps_per_exec = (
            32 if steps_per_execution is None else int(steps_per_execution)
        )
        effective_jit = jit_compile

    policy_name = model.dtype_policy.name
    with active_strategy.scope():
        if policy_name == "mixed_float16":
            optimizer = tf.keras.optimizers.Adam(
                learning_rate=lr,
                loss_scale_factor=MIXED_PRECISION_LOSS_SCALE,
            )
            auto_scale_loss = False
        else:
            optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
            auto_scale_loss = True

        model.compile(
            optimizer=optimizer,
            loss="categorical_crossentropy",
            metrics=["accuracy"],
            jit_compile=effective_jit,
            steps_per_execution=effective_steps_per_exec,
            auto_scale_loss=auto_scale_loss,
        )

    callbacks: List[tf.keras.callbacks.Callback] = [
        LiveLogCallback(total_epochs=epochs),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=log_path,
            append=False,
        ),
    ]

    if use_early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            )
        )

    print(
        f"[Train] Starting {case} | epochs={epochs}, lr={lr}, "
        f"replicas={num_replicas}, dtype_policy={policy_name}, "
        f"jit_compile={effective_jit}, steps_per_execution={effective_steps_per_exec}, "
        f"early_stopping={use_early_stopping} | checkpoint={checkpoint_path}",
        flush=True,
    )

    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed_seconds = time.time() - start_time
    epochs_ran = max(1, len(history.history.get("loss", [])))
    avg_epoch_seconds = elapsed_seconds / epochs_ran

    paper_ref = PAPER_BENCHMARKS.get(case, {})
    paper_total = paper_ref.get("total_train_time_s")
    ref_note = (
        f" | Paper Table 5 total: {paper_total:,.0f}s"
        if paper_total is not None
        else ""
    )
    print(
        f"[Train] Completed {epochs_ran} epochs in {elapsed_seconds:,.1f}s "
        f"(avg {avg_epoch_seconds:,.1f}s/epoch){ref_note}",
        flush=True,
    )

    history.checkpoint_path = checkpoint_path
    history.log_path = log_path
    history.elapsed_seconds = elapsed_seconds
    return history


def _extract_history_dict(
    history: Union[tf.keras.callbacks.History, Dict[str, List[float]], str, os.PathLike]
) -> Dict[str, List[float]]:
    if hasattr(history, "history") and isinstance(history.history, dict):
        return history.history
    if isinstance(history, dict):
        return history
    if isinstance(history, (str, os.PathLike)):
        df = pd.read_csv(history)
        return {col: df[col].tolist() for col in df.columns}
    raise TypeError(
        "history must be a Keras History object, a dictionary, or a path to a CSVLogger file."
    )


def plot_training_history(
    history: Union[tf.keras.callbacks.History, Dict[str, List[float]], str, os.PathLike],
    save_path: Optional[str] = None,
    title_prefix: str = "",
    show: bool = True,
) -> plt.Figure:
    """Plot Training/Validation Accuracy and Loss curves side by side.

    Args:
        history: Keras ``History`` object, dict of metric lists, or path to CSV log.
        save_path: Optional file path to save the figure as PNG.
        title_prefix: Optional title prefix (e.g., ``"Case-II — "``).
        show: Whether to call ``plt.show()``.

    Returns:
        Matplotlib ``Figure`` object.
    """
    hist = _extract_history_dict(history)
    acc = hist.get("accuracy") or hist.get("acc") or []
    val_acc = hist.get("val_accuracy") or hist.get("val_acc") or []
    loss = hist.get("loss") or []
    val_loss = hist.get("val_loss") or []

    epochs_range = range(1, max(len(acc), len(loss)) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy subplot
    if acc:
        axes[0].plot(epochs_range, acc, label="Training Accuracy", linewidth=2)
    if val_acc:
        axes[0].plot(epochs_range, val_acc, label="Validation Accuracy", linewidth=2)
        best_idx = int(max(range(len(val_acc)), key=lambda i: val_acc[i]))
        axes[0].scatter(
            [best_idx + 1],
            [val_acc[best_idx]],
            color="red",
            zorder=5,
            label=f"Best Val Acc: {val_acc[best_idx]:.4f} (ep {best_idx + 1})",
        )
    axes[0].set_title(f"{title_prefix}Accuracy vs. Epochs", fontsize=13)
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Accuracy", fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right")

    # Loss subplot
    if loss:
        axes[1].plot(epochs_range, loss, label="Training Loss", linewidth=2)
    if val_loss:
        axes[1].plot(epochs_range, val_loss, label="Validation Loss", linewidth=2)
    axes[1].set_title(f"{title_prefix}Loss vs. Epochs", fontsize=13)
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Categorical Cross-Entropy Loss", fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right")

    fig.tight_layout()

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Train] Saved training history plot to: {save_path}", flush=True)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
