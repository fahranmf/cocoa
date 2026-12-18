"""Report plots generated from run artifacts (Agg backend, headless-safe)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _prepare_output(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save(fig: plt.Figure, output_path: str | Path) -> Path:
    path = _prepare_output(output_path)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_training_curves(history_csv: str | Path, output_path: str | Path) -> Path:
    """Plot train/val loss and validation F1 curves from ``history.csv``."""
    frame = pd.read_csv(history_csv)
    if frame.empty:
        raise ValueError(f"History CSV is empty: {history_csv}")
    epochs = frame["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, frame["train_loss"], marker="o", markersize=3, label="train loss")
    axes[0].plot(epochs, frame["val_loss"], marker="o", markersize=3, label="val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, frame["val_macro_f1"], marker="o", markersize=3, label="val macro F1")
    if "val_f1_monilia" in frame.columns:
        axes[1].plot(
            epochs, frame["val_f1_monilia"], marker="o", markersize=3, label="val Monilia F1"
        )
    if "val_accuracy" in frame.columns:
        axes[1].plot(
            epochs, frame["val_accuracy"], marker="o", markersize=3, linestyle="--", label="val accuracy"
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation scores")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    return _save(fig, output_path)


def plot_confusion_matrix(
    cm: str | Path | Sequence[Sequence[float]] | np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    title: str | None = None,
    normalize: bool = False,
) -> Path:
    """Plot an annotated confusion matrix (counts or row-normalized)."""
    if isinstance(cm, (str, Path)):
        matrix = np.asarray(json.loads(Path(cm).read_text(encoding="utf-8")), dtype=np.float64)
    else:
        matrix = np.asarray(cm, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Confusion matrix must be square, got shape {matrix.shape}")
    if matrix.shape[0] != len(class_names):
        raise ValueError("Confusion matrix size must match class_names")
    display = matrix.copy()
    if normalize:
        row_sums = display.sum(axis=1, keepdims=True)
        display = np.divide(display, row_sums, out=np.zeros_like(display), where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(1.2 * len(class_names) + 3.2, 1.0 * len(class_names) + 2.8))
    image = ax.imshow(display, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title or ("Normalized confusion matrix" if normalize else "Confusion matrix"))
    threshold = display.max() / 2.0 if display.size else 0.0
    for row in range(display.shape[0]):
        for col in range(display.shape[1]):
            value = display[row, col]
            text = f"{value:.2f}" if normalize else f"{int(round(value))}"
            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=10,
            )
    return _save(fig, output_path)


def plot_per_class_f1(
    metrics: Mapping[str, Any] | str | Path,
    output_path: str | Path,
    title: str = "Per-class F1",
) -> Path:
    """Bar chart of per-class F1 from a metrics dict or metrics JSON path."""
    if isinstance(metrics, (str, Path)):
        payload = json.loads(Path(metrics).read_text(encoding="utf-8"))
        metrics = payload.get("metrics", payload)
    per_class = metrics["per_class"]
    names = list(per_class.keys())
    values = [float(per_class[name]["f1"]) for name in names]
    fig, ax = plt.subplots(figsize=(max(5.5, 1.6 * len(names) + 2.0), 4.0))
    bars = ax.bar(names, values, color=["#4C78A8", "#F58518", "#54A24B", "#E45756"][: len(names)])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1-score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    return _save(fig, output_path)


def plot_disagreement_histogram(
    disagreement: Mapping[str, Any] | str | Path,
    output_path: str | Path,
    title: str = "Validation attention disagreement (D)",
    bins: int = 30,
) -> Path:
    """Histogram of per-sample D values with configured bounds marked."""
    if isinstance(disagreement, (str, Path)):
        disagreement = json.loads(Path(disagreement).read_text(encoding="utf-8"))
    values = np.asarray(disagreement.get("values", []), dtype=np.float64)
    if values.size == 0:
        raise ValueError("Disagreement payload has no per-sample 'values'")
    summary = disagreement.get("summary", disagreement)
    delta_min = float(summary.get("delta_min", 0.0))
    delta_max = float(summary.get("delta_max", 1.0))
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.hist(values, bins=int(bins), color="#4C78A8", edgecolor="white", alpha=0.9)
    ax.axvline(delta_min, color="#E45756", linestyle="--", linewidth=1.5, label=f"delta_min={delta_min:.3f}")
    ax.axvline(delta_max, color="#E45756", linestyle="--", linewidth=1.5, label=f"delta_max={delta_max:.3f}")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("D = JSD(P_c, P_s) / ln 2")
    ax.set_ylabel("Number of samples")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, output_path)


def plot_experiment_comparison(
    summary: pd.DataFrame,
    output_path: str | Path,
    metric: str = "macro_f1",
    title: str = "Validation macro F1 by experiment",
    split: str | None = None,
) -> Path:
    """Bar chart with error bars from an aggregate ``summary`` DataFrame."""
    frame = summary[summary["metric"] == metric].copy()
    if split is not None:
        frame = frame[frame["split"] == split]
    if frame.empty:
        raise ValueError(f"No summary rows for metric '{metric}'")
    frame = frame.sort_values(["split", "experiment"])
    labels = [f"{row.experiment}\n({row.split})" for row in frame.itertuples()]
    means = frame["mean"].astype(float).to_numpy()
    stds = frame["std"].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(max(6.0, 0.9 * len(labels) + 2.5), 4.2))
    positions = np.arange(len(labels))
    ax.bar(positions, means, yerr=stds, capsize=4, color="#4C78A8", alpha=0.9)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for position, mean, std in zip(positions, means, stds):
        ax.text(position, min(1.03, mean + std + 0.02), f"{mean:.3f}", ha="center", fontsize=8)
    return _save(fig, output_path)
