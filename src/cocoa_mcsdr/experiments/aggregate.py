"""Aggregate run metrics into per-run, summary, per-class, and ablation tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from cocoa_mcsdr.evaluation.evaluator import load_run_metrics
from cocoa_mcsdr.utils.io import read_json, write_csv_atomic, write_json_atomic
from cocoa_mcsdr.utils.workspace import resolve_workspace

SUMMARY_METRICS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "monilia_precision",
    "monilia_recall",
    "monilia_f1",
    "monilia_predicted",
)

ABLATION_CODES = (
    ("A1", "CBAM + CE", "E2"),
    ("A2", "CBAM + weighted CE", "A2"),
    ("A3", "CBAM + disagreement (uniform weights)", "A3"),
    ("A4", "CBAM + MCSDR (minority weights)", "E3"),
)


def aggregate_runs(
    run_ids: Sequence[str],
    workspace: str | Path | None = None,
    splits: Sequence[str] = ("val", "test"),
) -> dict[str, pd.DataFrame]:
    """Aggregate cached metrics for runs into per-run, summary, and per-class tables.

    Std is the population standard deviation across runs (ddof=0), so a single
    run reports std=0 instead of NaN.
    """
    if not run_ids:
        raise ValueError("run_ids must not be empty")
    workspace_path = resolve_workspace(workspace)
    per_run_rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        run_dir = workspace_path / "runs" / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run '{run_id}' not found in {workspace_path / 'runs'}")
        status_path = run_dir / "status.json"
        config_path = run_dir / "config.json"
        if not status_path.exists() or not config_path.exists():
            raise FileNotFoundError(
                f"Run '{run_id}' is missing status.json or config.json in {run_dir}"
            )
        status = read_json(status_path)
        config = read_json(config_path)
        expected_files: list[str] = []
        found_any = False
        for split in splits:
            metrics_path = run_dir / f"metrics_{split}.json"
            expected_files.append(str(metrics_path))
            if not metrics_path.exists():
                continue
            payload = read_json(metrics_path)
            found_any = True
            metrics = payload.get("metrics", payload)
            per_class = metrics["per_class"]
            mcsdr_cfg = config["loss"]["mcsdr"]
            row: dict[str, Any] = {
                "run_id": run_id,
                "experiment": str(config["experiment"]["id"]),
                "name": str(config["experiment"]["name"]),
                "seed": int(status.get("seed", 0)),
                "split": split,
                "variant": str(config["model"]["variant"]),
                "ce_weighting": str(config["loss"]["ce_weighting"]),
                "mcsdr_enabled": bool(mcsdr_cfg["enabled"]),
                "mcsdr_weighting": str(mcsdr_cfg["weighting"]),
                "alpha": float(mcsdr_cfg["alpha"]),
                "lambda": float(mcsdr_cfg["lambda"]),
                "delta_min": float(mcsdr_cfg["delta_min"]),
                "delta_max": float(mcsdr_cfg["delta_max"]),
                "accuracy": float(metrics["accuracy"]),
                "macro_precision": float(metrics["macro_precision"]),
                "macro_recall": float(metrics["macro_recall"]),
                "macro_f1": float(metrics["macro_f1"]),
                "loss": (float(payload["loss"]) if payload.get("loss") is not None else np.nan),
            }
            for class_name, values in per_class.items():
                for metric_name in ("precision", "recall", "f1", "support", "predicted"):
                    row[f"{class_name}_{metric_name}"] = float(values[metric_name])
            monilia = per_class.get("monilia", {})
            row["monilia_precision"] = float(monilia.get("precision", 0.0))
            row["monilia_recall"] = float(monilia.get("recall", 0.0))
            row["monilia_f1"] = float(monilia.get("f1", 0.0))
            row["monilia_predicted"] = float(monilia.get("predicted", 0.0))
            per_run_rows.append(row)
        if not found_any:
            raise FileNotFoundError(
                f"No metrics found for run '{run_id}' in splits {list(splits)}. "
                f"Expected one of: {', '.join(expected_files)}"
            )

    per_run = pd.DataFrame(per_run_rows)

    summary_rows: list[dict[str, Any]] = []
    for (split, experiment), group in per_run.groupby(["split", "experiment"], sort=True):
        for metric in SUMMARY_METRICS:
            values = group[metric].astype(float).to_numpy()
            summary_rows.append(
                {
                    "split": split,
                    "experiment": experiment,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=0)),
                    "n": int(len(values)),
                }
            )
    summary = pd.DataFrame(
        summary_rows, columns=["split", "experiment", "metric", "mean", "std", "n"]
    )

    class_names = sorted(
        {
            key[: -len("_precision")]
            for key in per_run.columns
            if key.endswith("_precision") and not key.startswith("macro_")
        }
        | {"healthy", "black_pod_rot", "monilia"}
    )
    per_class_rows: list[dict[str, Any]] = []
    for (split, experiment), group in per_run.groupby(["split", "experiment"], sort=True):
        for class_name in class_names:
            for metric in ("precision", "recall", "f1", "predicted"):
                column = f"{class_name}_{metric}"
                if column not in group.columns:
                    continue
                values = group[column].astype(float).to_numpy()
                per_class_rows.append(
                    {
                        "split": split,
                        "experiment": experiment,
                        "class_name": class_name,
                        "metric": metric,
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=0)),
                        "n": int(len(values)),
                    }
                )
    per_class = pd.DataFrame(
        per_class_rows,
        columns=["split", "experiment", "class_name", "metric", "mean", "std", "n"],
    )
    return {"per_run": per_run, "summary": summary, "per_class": per_class}


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def write_aggregate_reports(
    result: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
) -> dict[str, str]:
    """Write per_run.csv, summary.csv, per_class.csv, and aggregate.json."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "per_run": output_path / "per_run.csv",
        "summary": output_path / "summary.csv",
        "per_class": output_path / "per_class.csv",
        "json": output_path / "aggregate.json",
    }
    write_csv_atomic(paths["per_run"], result["per_run"])
    write_csv_atomic(paths["summary"], result["summary"])
    write_csv_atomic(paths["per_class"], result["per_class"])
    write_json_atomic(
        paths["json"],
        {
            "per_run": _json_records(result["per_run"]),
            "summary": _json_records(result["summary"]),
            "per_class": _json_records(result["per_class"]),
        },
    )
    return {key: str(value) for key, value in paths.items()}


def paired_deltas(
    per_run: pd.DataFrame,
    pairs: Sequence[tuple[str, str]] = (("E3", "E2"), ("E3", "E1")),
    split: str = "test",
    metrics: Sequence[str] = ("accuracy", "macro_f1", "monilia_precision", "monilia_recall", "monilia_f1"),
) -> pd.DataFrame:
    """Per-seed paired deltas (left - right) between experiments for one split."""
    frame = per_run[per_run["split"] == split]
    rows: list[dict[str, Any]] = []
    for left, right in pairs:
        left_frame = frame[frame["experiment"] == left].set_index("seed")
        right_frame = frame[frame["experiment"] == right].set_index("seed")
        common_seeds = sorted(set(left_frame.index) & set(right_frame.index))
        for seed in common_seeds:
            row: dict[str, Any] = {"comparison": f"{left}-{right}", "seed": int(seed)}
            for metric in metrics:
                row[f"delta_{metric}"] = float(left_frame.loc[seed, metric]) - float(
                    right_frame.loc[seed, metric]
                )
            rows.append(row)
    columns = ["comparison", "seed"] + [f"delta_{metric}" for metric in metrics]
    return pd.DataFrame(rows, columns=columns)


def ablation_summary(per_run: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """A1-A4 comparison table reusing E2/E3 runs for A1/A4."""
    frame = per_run[per_run["split"] == split]
    rows: list[dict[str, Any]] = []
    for code, configuration, source_experiment in ABLATION_CODES:
        group = frame[frame["experiment"] == source_experiment]
        if group.empty:
            rows.append(
                {
                    "code": code,
                    "configuration": configuration,
                    "source_experiment": source_experiment,
                    "n_seeds": 0,
                    "accuracy_mean": np.nan,
                    "macro_f1_mean": np.nan,
                    "macro_f1_std": np.nan,
                    "monilia_f1_mean": np.nan,
                    "monilia_f1_std": np.nan,
                    "monilia_precision_mean": np.nan,
                    "monilia_recall_mean": np.nan,
                }
            )
            continue
        rows.append(
            {
                "code": code,
                "configuration": configuration,
                "source_experiment": source_experiment,
                "n_seeds": int(group["seed"].nunique()),
                "accuracy_mean": float(group["accuracy"].mean()),
                "macro_f1_mean": float(group["macro_f1"].mean()),
                "macro_f1_std": float(group["macro_f1"].std(ddof=0)),
                "monilia_f1_mean": float(group["monilia_f1"].mean()),
                "monilia_f1_std": float(group["monilia_f1"].std(ddof=0)),
                "monilia_precision_mean": float(group["monilia_precision"].mean()),
                "monilia_recall_mean": float(group["monilia_recall"].mean()),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "aggregate_runs",
    "write_aggregate_reports",
    "load_run_metrics",
    "paired_deltas",
    "ablation_summary",
]
