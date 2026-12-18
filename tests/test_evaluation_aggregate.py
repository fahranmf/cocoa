from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from helpers import CLASS_NAMES, make_config, make_raw_manifests

from cocoa_mcsdr import cli
from cocoa_mcsdr.evaluation import efficiency, visualization
from cocoa_mcsdr.evaluation.evaluator import (
    evaluate_loader,
    final_evaluate,
    load_run_metrics,
    predictions_frame,
)
from cocoa_mcsdr.experiments import runner
from cocoa_mcsdr.experiments.aggregate import (
    SUMMARY_METRICS,
    ablation_summary,
    aggregate_runs,
    paired_deltas,
    write_aggregate_reports,
)
from cocoa_mcsdr.experiments.registry import RunRegistry
from cocoa_mcsdr.models.mobilenetv2 import ModelOutput, build_model_from_config
from cocoa_mcsdr.training.checkpoint import load_training_checkpoint, save_training_checkpoint
from cocoa_mcsdr.training.engine import build_criterion
from cocoa_mcsdr.utils.io import read_json, write_csv_atomic, write_json_atomic


# ---------------------------------------------------------------------------
# Small models and data for evaluator tests
# ---------------------------------------------------------------------------


class _TinyLogitModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(3 * 8 * 8, 3)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        return self.linear(x.flatten(1))


class _TinyAttentionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(3 * 8 * 8, 3)
        self.spatial = nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        logits = self.linear(x.flatten(1))
        pooled = torch.stack([x.mean(dim=1), x.amax(dim=1)], dim=1)
        spatial_attention = torch.sigmoid(self.spatial(pooled))
        channel_refined = x
        if return_attention:
            return ModelOutput(
                logits=logits,
                channel_refined=channel_refined,
                spatial_attention=spatial_attention,
            )
        return logits


def _loader(seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(6, 3, 8, 8, generator=generator)
    labels = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.int64)
    sample_ids = torch.arange(6, dtype=torch.int64)
    return DataLoader(TensorDataset(images, labels, sample_ids), batch_size=2, shuffle=False)


def test_evaluate_loader_baseline_with_criterion_and_predictions_frame(repo_root: Path) -> None:
    torch.manual_seed(0)
    model = _TinyLogitModel()
    config = make_config("e1_mobilenetv2", image_size=8, batch_size=2, epochs=1, pretrained=False, repo_root=repo_root)
    criterion = build_criterion(config, [2, 2, 2])
    result = evaluate_loader(model, _loader(1), device="cpu", class_names=CLASS_NAMES, criterion=criterion)

    assert result["sample_ids"] == ["0", "1", "2", "3", "4", "5"]
    assert result["y_true"].tolist() == [0, 0, 1, 1, 2, 2]
    assert result["y_pred"].shape == (6,)
    assert result["probabilities"].shape == (6, 3)
    assert np.allclose(result["probabilities"].sum(axis=1), 1.0, atol=1e-6)
    assert result["metrics"]["num_samples"] == 6
    assert list(result["metrics"]["per_class"]) == CLASS_NAMES
    assert result["loss"] is not None and np.isfinite(result["loss"])
    assert result["disagreements"] is None
    assert result["disagreement_summary"] is None

    manifest = pd.DataFrame(
        {
            "sample_id": ["0", "1", "2", "unknown"],
            "rel_path": ["healthy/a.png", "healthy/b.png", "monilia/c.png", "monilia/d.png"],
        }
    )
    frame = predictions_frame(result, manifest, CLASS_NAMES)
    assert list(frame.columns) == [
        "sample_id",
        "rel_path",
        "y_true",
        "y_pred",
        "true_class",
        "pred_class",
        "prob_healthy",
        "prob_black_pod_rot",
        "prob_monilia",
    ]
    assert frame["rel_path"].tolist()[:3] == ["healthy/a.png", "healthy/b.png", "monilia/c.png"]
    assert frame.loc[3, "rel_path"] == ""  # ids absent from manifest fall back to empty string
    assert frame["true_class"].tolist()[:2] == ["healthy", "healthy"]
    assert frame["pred_class"].isin(CLASS_NAMES).all()
    assert np.allclose(frame[["prob_healthy", "prob_black_pod_rot", "prob_monilia"]].sum(axis=1), 1.0)


def test_evaluate_loader_cbam_computes_disagreement_and_requires_model_output(repo_root: Path) -> None:
    torch.manual_seed(0)
    model = _TinyAttentionModel()
    config = make_config(
        "e3_mobilenetv2_cbam_mcsdr",
        image_size=8,
        batch_size=2,
        epochs=1,
        pretrained=False,
        repo_root=repo_root,
        overrides={"loss.mcsdr.delta_min": 0.1, "loss.mcsdr.delta_max": 0.4},
    )
    criterion = build_criterion(config, [2, 2, 2])
    result = evaluate_loader(
        model,
        _loader(2),
        device="cpu",
        class_names=CLASS_NAMES,
        criterion=criterion,
        compute_disagreement=True,
        delta_min=0.1,
        delta_max=0.4,
    )
    assert result["disagreements"] is not None and result["disagreements"].shape == (6,)
    assert np.all((result["disagreements"] >= 0.0) & (result["disagreements"] <= 1.0))
    assert result["loss"] is not None and np.isfinite(result["loss"])
    summary = result["disagreement_summary"]
    assert summary is not None and summary["count"] == 6
    frame = predictions_frame(result, pd.DataFrame({"sample_id": ["0"], "rel_path": ["a.png"]}), CLASS_NAMES)
    assert "disagreement" in frame.columns
    assert np.isfinite(frame["disagreement"]).all()

    # A plain logit model cannot supply attention maps when disagreement is requested.
    with pytest.raises(ValueError, match="compute_disagreement=True requires a CBAM model"):
        evaluate_loader(
            _TinyLogitModel(),
            _loader(2),
            device="cpu",
            class_names=CLASS_NAMES,
            compute_disagreement=True,
        )


# ---------------------------------------------------------------------------
# Final test lock
# ---------------------------------------------------------------------------


def _workspace_layout(tmp_path: Path, repo_root: Path, experiment: str = "e1_mobilenetv2") -> tuple[Path, Path, dict, Any]:
    raw, workspace = make_raw_manifests(
        tmp_path, per_class_train=2, per_class_val=2, per_class_test=2, size=(32, 32)
    )
    config = make_config(
        experiment, image_size=32, batch_size=2, epochs=1, num_workers=0, pretrained=False, repo_root=repo_root
    )
    registry = RunRegistry(workspace, code_root=repo_root)
    checksums = runner.require_manifests(workspace / "manifests")
    context = registry.create_or_load(str(config["experiment"]["id"]), config, 42, checksums, final=False)
    context.mark_running()
    model = build_model_from_config(config, init_seed=42, pretrained=False)
    save_training_checkpoint(
        context.best_checkpoint_path,
        model=model,
        optimizer=None,
        scheduler=None,
        epoch=1,
        best_metric=0.5,
        history=[{"epoch": 1, "val_macro_f1": 0.5}],
        config=config,
        best_selection=[0.5, 0.4, -0.7],
        best_epoch=1,
    )
    context.mark_completed()
    return raw, workspace, config, context


def test_final_evaluate_is_locked_to_final_runs_and_runs_once(repo_root: Path, tmp_path: Path) -> None:
    raw, workspace, config, context = _workspace_layout(tmp_path, repo_root, "e1_mobilenetv2")
    assert context.read_status()["final"] is False

    # Non-final (tuning) run: test evaluation is refused before touching anything.
    with pytest.raises(PermissionError, match="not marked final"):
        final_evaluate(context, workspace=workspace, raw_root=raw, device="cpu")
    assert not context.metrics_test_path.exists()
    assert not context.predictions_test_path.exists()
    assert context.read_status()["test_evaluated"] is False
    with pytest.raises(FileNotFoundError, match="Run has not produced this artifact yet"):
        load_run_metrics(context.run_id, workspace=workspace, split="test")

    # Promote the completed run to final; its ID and fingerprint are unchanged.
    run_id_before = context.run_id
    context.mark_final()
    payload = final_evaluate(context, workspace=workspace, raw_root=raw, device="cpu")
    assert context.run_id == run_id_before

    assert context.metrics_test_path.exists()
    assert context.predictions_test_path.exists()
    assert payload["run_id"] == context.run_id
    assert payload["experiment"] == "E1"
    assert payload["seed"] == 42
    assert payload["split"] == "test"
    assert payload["checkpoint"] == "best.pt"
    assert payload["best_epoch"] == 1
    assert payload["class_names"] == CLASS_NAMES
    assert payload["disagreement"] is None
    assert payload["test_manifest_checksum"] == runner.require_manifests(workspace / "manifests")["test.csv"]
    metrics = payload["metrics"]
    assert metrics["num_samples"] == 6
    assert list(metrics["per_class"]) == CLASS_NAMES

    frame = pd.read_csv(context.predictions_test_path)
    assert len(frame) == 6
    for column in (
        "sample_id",
        "rel_path",
        "y_true",
        "y_pred",
        "true_class",
        "pred_class",
        "prob_healthy",
        "prob_black_pod_rot",
        "prob_monilia",
    ):
        assert column in frame.columns
    assert "disagreement" not in frame.columns
    assert np.allclose(frame[["prob_healthy", "prob_black_pod_rot", "prob_monilia"]].sum(axis=1), 1.0)
    manifest = pd.read_csv(workspace / "manifests" / "test.csv")
    assert frame["sample_id"].tolist() == manifest["sample_id"].astype(str).tolist()
    assert frame["rel_path"].tolist() == manifest["rel_path"].astype(str).tolist()
    assert frame["y_true"].tolist() == manifest["class_idx"].astype(int).tolist()

    status = context.read_status()
    assert status["final"] is True
    assert status["test_evaluated"] is True
    assert status["test_evaluated_at"] is not None
    stored = read_json(context.metrics_test_path)
    assert stored["metrics"]["macro_f1"] == pytest.approx(metrics["macro_f1"])
    assert load_run_metrics(context.run_id, workspace=workspace, split="test") == metrics

    # Second evaluation is refused and artifacts stay intact.
    predictions_before = context.predictions_test_path.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="already evaluated on test"):
        final_evaluate(context, workspace=workspace, raw_root=raw, device="cpu")
    assert context.predictions_test_path.read_text(encoding="utf-8") == predictions_before


def test_final_evaluate_cbam_run_stores_disagreement(repo_root: Path, tmp_path: Path) -> None:
    raw, workspace, config, context = _workspace_layout(tmp_path, repo_root, "e2_mobilenetv2_cbam")
    # Pending run created with final=True keeps final across running/completed transitions.
    registry = RunRegistry(workspace, code_root=repo_root)
    checksums = runner.require_manifests(workspace / "manifests")
    final_context = registry.create_or_load("E2", config, 7, checksums, final=True)
    assert final_context.is_final is True
    final_context.mark_running()
    final_context.mark_completed()
    assert final_context.read_status()["final"] is True
    model = build_model_from_config(config, init_seed=7, pretrained=False)
    save_training_checkpoint(
        final_context.best_checkpoint_path,
        model=model,
        optimizer=None,
        scheduler=None,
        epoch=1,
        best_metric=0.5,
        history=[],
        config=config,
        best_epoch=1,
    )
    payload = final_evaluate(final_context, workspace=workspace, raw_root=raw, device="cpu")
    assert payload["disagreement"] is not None
    summary = payload["disagreement"]
    assert summary["count"] == 6
    for key in ("mean", "median", "q10", "q25", "q75", "q90", "outside_bounds_frac"):
        assert np.isfinite(summary[key])
    frame = pd.read_csv(final_context.predictions_test_path)
    assert "disagreement" in frame.columns
    assert np.isfinite(frame["disagreement"]).all()
    assert frame["disagreement"].between(0.0, 1.0).all()
    with pytest.raises(RuntimeError, match="already evaluated"):
        final_evaluate(final_context, workspace=workspace, raw_root=raw, device="cpu")


# ---------------------------------------------------------------------------
# Efficiency benchmark
# ---------------------------------------------------------------------------


def test_benchmark_model_cpu_output_keys_and_validation(tmp_path: Path) -> None:
    model = _TinyLogitModel()
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(b"x" * 2048)
    result = efficiency.benchmark_model(
        model,
        device="cpu",
        batch_sizes=(1, 32),
        warmup=0,
        iters=1,
        input_size=8,
        checkpoint_path=checkpoint,
    )
    for key in (
        "device",
        "gpu_name",
        "peak_memory_mb",
        "params",
        "checkpoint_size_bytes",
        "checkpoint_size_mb",
        "input_size",
        "input_channels",
        "warmup",
        "iters",
        "batch_results",
        "environment",
        "throughput_batch32_images_per_sec",
    ):
        assert key in result, key
    assert result["device"] == "cpu"
    assert result["gpu_name"] is None and result["peak_memory_mb"] is None
    assert result["params"] == sum(p.numel() for p in model.parameters())
    assert result["checkpoint_size_bytes"] == 2048
    assert result["checkpoint_size_mb"] == pytest.approx(2048 / (1024 * 1024))
    assert result["input_size"] == 8 and result["input_channels"] == 3
    assert set(result["batch_results"]) == {"1", "32"}
    for key in ("1", "32"):
        entry = result["batch_results"][key]
        assert entry["batch_size"] == int(key)
        assert entry["latency_ms_per_image_mean"] > 0
        assert entry["latency_ms_per_image_std"] >= 0
        assert entry["throughput_images_per_sec"] > 0
        assert entry["iterations"] == 1 and entry["warmup"] == 0
    assert result["throughput_batch32_images_per_sec"] == pytest.approx(
        result["batch_results"]["32"]["throughput_images_per_sec"]
    )
    assert {"torch", "cuda", "cudnn", "torchvision"} <= set(result["environment"])

    # Without batch 32 the summary throughput is None; missing checkpoint size is None.
    other = efficiency.benchmark_model(
        _TinyLogitModel(), device="cpu", batch_sizes=(1, 2), warmup=0, iters=1, input_size=8,
        checkpoint_path=tmp_path / "missing.pt",
    )
    assert set(other["batch_results"]) == {"1", "2"}
    assert other["throughput_batch32_images_per_sec"] is None
    assert other["checkpoint_size_bytes"] is None and other["checkpoint_size_mb"] is None

    with pytest.raises(ValueError):
        efficiency.benchmark_model(_TinyLogitModel(), batch_sizes=(1,), warmup=-1, iters=1, input_size=8)
    with pytest.raises(ValueError):
        efficiency.benchmark_model(_TinyLogitModel(), batch_sizes=(1,), warmup=0, iters=0, input_size=8)
    with pytest.raises(ValueError):
        efficiency.benchmark_model(_TinyLogitModel(), batch_sizes=(0,), warmup=0, iters=1, input_size=8)


def test_benchmark_run_saves_efficiency_json(repo_root: Path, tmp_path: Path) -> None:
    raw, workspace, config, context = _workspace_layout(tmp_path, repo_root, "e2_mobilenetv2_cbam")
    payload = efficiency.benchmark_run(
        context,
        device="cpu",
        input_size=32,
        batch_sizes=(1, 2),
        warmup=0,
        iters=1,
    )
    assert context.efficiency_path.exists()
    stored = read_json(context.efficiency_path)
    assert stored["run_id"] == context.run_id
    assert stored["experiment"] == "E2"
    assert stored["seed"] == 42
    assert stored["variant"] == "cbam"
    assert stored["best_epoch"] == 1
    assert stored["params"] == payload["params"]
    assert stored["params"] > 2_000_000
    assert stored["checkpoint_size_bytes"] > 0
    assert set(stored["batch_results"]) == {"1", "2"}
    assert stored["throughput_batch32_images_per_sec"] is None


# ---------------------------------------------------------------------------
# Aggregate, paired deltas, ablation
# ---------------------------------------------------------------------------


def _metrics_payload(
    macro_f1: float,
    monilia_f1: float,
    *,
    accuracy: float | None = None,
    healthy_f1: float | None = None,
    bpr_f1: float | None = None,
    monilia_precision: float | None = None,
    monilia_recall: float | None = None,
) -> dict[str, Any]:
    accuracy = macro_f1 if accuracy is None else accuracy
    healthy_f1 = min(1.0, macro_f1 + 0.05) if healthy_f1 is None else healthy_f1
    bpr_f1 = max(0.0, macro_f1 - 0.05) if bpr_f1 is None else bpr_f1
    monilia_precision = min(1.0, monilia_f1 + 0.02) if monilia_precision is None else monilia_precision
    monilia_recall = min(1.0, monilia_f1 + 0.01) if monilia_recall is None else monilia_recall
    per_class = {
        "healthy": {"precision": 0.9, "recall": 0.8, "f1": healthy_f1, "support": 2, "predicted": 2},
        "black_pod_rot": {"precision": 0.8, "recall": 0.7, "f1": bpr_f1, "support": 2, "predicted": 2},
        "monilia": {
            "precision": monilia_precision,
            "recall": monilia_recall,
            "f1": monilia_f1,
            "support": 2,
            "predicted": 2,
        },
    }
    return {
        "accuracy": accuracy,
        "macro_precision": 0.8,
        "macro_recall": 0.75,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        "confusion_matrix_normalized": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "num_samples": 6,
    }


def _create_completed_run(
    workspace: Path,
    repo_root: Path,
    experiment: str,
    seed: int,
    *,
    val_spec: tuple[float, float, float] | None = None,
    test_spec: tuple[float, float, float] | None = None,
    loss: float = 0.5,
    write_metrics: bool = True,
):
    registry = RunRegistry(workspace, code_root=repo_root)
    config = make_config(
        experiment, image_size=32, batch_size=2, epochs=1, num_workers=0, pretrained=False, repo_root=repo_root
    )
    checksums = runner.require_manifests(workspace / "manifests")
    context = registry.create_or_load(str(config["experiment"]["id"]), config, seed, checksums, final=False)
    context.mark_running()
    context.mark_completed()
    if write_metrics:
        if val_spec is not None:
            macro_f1, monilia_f1, accuracy = val_spec
            write_json_atomic(
                context.metrics_val_path,
                {"metrics": _metrics_payload(macro_f1, monilia_f1, accuracy=accuracy), "loss": loss},
            )
        if test_spec is not None:
            macro_f1, monilia_f1, accuracy = test_spec
            write_json_atomic(
                context.metrics_test_path,
                {"metrics": _metrics_payload(macro_f1, monilia_f1, accuracy=accuracy), "loss": loss},
            )
    return context


def test_aggregate_runs_mean_std_ddof0_reports_and_errors(repo_root: Path, tmp_path: Path) -> None:
    raw, workspace = make_raw_manifests(
        tmp_path, per_class_train=1, per_class_val=1, per_class_test=1, size=(32, 32)
    )
    e1_a = _create_completed_run(workspace, repo_root, "e1_mobilenetv2", 42, val_spec=(0.6, 0.5, 0.65), test_spec=(0.65, 0.52, 0.70), loss=0.4)
    e1_b = _create_completed_run(workspace, repo_root, "e1_mobilenetv2", 123, val_spec=(0.8, 0.7, 0.85), test_spec=(0.75, 0.72, 0.80), loss=0.3)
    e2 = _create_completed_run(workspace, repo_root, "e2_mobilenetv2_cbam", 42, val_spec=(0.55, 0.45, 0.6), test_spec=(0.6, 0.55, 0.65), loss=0.5)
    e3 = _create_completed_run(workspace, repo_root, "e3_mobilenetv2_cbam_mcsdr", 42, val_spec=(0.9, 0.85, 0.92), test_spec=(0.88, 0.86, 0.89), loss=0.35)
    ids = [e1_a.run_id, e1_b.run_id, e2.run_id, e3.run_id]

    result = aggregate_runs(ids, workspace=workspace)
    assert set(result) == {"per_run", "summary", "per_class"}
    per_run = result["per_run"]
    assert len(per_run) == 8  # 4 runs x 2 splits
    assert set(per_run["split"]) == {"val", "test"}
    assert list(per_run["run_id"]).count(e1_a.run_id) == 2

    summary = result["summary"]
    assert list(summary.columns) == ["split", "experiment", "metric", "mean", "std", "n"]
    assert set(summary["metric"]) == set(SUMMARY_METRICS)
    e1_val = summary[(summary["split"] == "val") & (summary["experiment"] == "E1") & (summary["metric"] == "macro_f1")].iloc[0]
    assert e1_val["n"] == 2
    assert e1_val["mean"] == pytest.approx(0.7)
    # Population std (ddof=0): sqrt(((0.6-0.7)^2 + (0.8-0.7)^2)/2) = 0.1
    assert e1_val["std"] == pytest.approx(0.1)
    e1_test = summary[(summary["split"] == "test") & (summary["experiment"] == "E1") & (summary["metric"] == "macro_f1")].iloc[0]
    assert e1_test["mean"] == pytest.approx(0.7)
    assert e1_test["std"] == pytest.approx(0.05)
    e3_val = summary[(summary["split"] == "val") & (summary["experiment"] == "E3") & (summary["metric"] == "macro_f1")].iloc[0]
    assert e3_val["n"] == 1 and e3_val["mean"] == pytest.approx(0.9) and e3_val["std"] == pytest.approx(0.0)
    e1_test_monilia = summary[(summary["split"] == "test") & (summary["experiment"] == "E1") & (summary["metric"] == "monilia_f1")].iloc[0]
    assert e1_test_monilia["mean"] == pytest.approx((0.52 + 0.72) / 2)
    assert e1_test_monilia["std"] == pytest.approx(np.std([0.52, 0.72], ddof=0))
    e3_test_pred = summary[(summary["split"] == "test") & (summary["experiment"] == "E3") & (summary["metric"] == "monilia_predicted")].iloc[0]
    assert e3_test_pred["mean"] == pytest.approx(2.0)

    per_class = result["per_class"]
    assert list(per_class.columns) == ["split", "experiment", "class_name", "metric", "mean", "std", "n"]
    assert set(per_class["class_name"]) == set(CLASS_NAMES)
    assert set(per_class["metric"]) == {"precision", "recall", "f1", "predicted"}
    e1_val_monilia = per_class[
        (per_class["split"] == "val")
        & (per_class["experiment"] == "E1")
        & (per_class["class_name"] == "monilia")
        & (per_class["metric"] == "f1")
    ].iloc[0]
    assert e1_val_monilia["mean"] == pytest.approx((0.5 + 0.7) / 2)
    assert e1_val_monilia["std"] == pytest.approx(np.std([0.5, 0.7], ddof=0))
    assert e1_val_monilia["n"] == 2

    # Writing reports produces CSV + JSON mirrors.
    output_dir = workspace / "reports" / "aggregate"
    paths = write_aggregate_reports(result, output_dir)
    for key in ("per_run", "summary", "per_class", "json"):
        assert Path(paths[key]).exists() and Path(paths[key]).stat().st_size > 0
    assert len(pd.read_csv(output_dir / "per_run.csv")) == len(per_run)
    assert len(pd.read_csv(output_dir / "summary.csv")) == len(summary)
    assert len(pd.read_csv(output_dir / "per_class.csv")) == len(per_class)
    stored = read_json(output_dir / "aggregate.json")
    assert set(stored) == {"per_run", "summary", "per_class"}
    assert len(stored["summary"]) == len(summary)
    assert any(row["experiment"] == "E1" and row["metric"] == "macro_f1" for row in stored["summary"])

    # Missing metrics / unknown run / empty input produce clear errors.
    no_metrics = _create_completed_run(workspace, repo_root, "e1_mobilenetv2", 999, write_metrics=False)
    with pytest.raises(FileNotFoundError, match="No metrics found for run"):
        aggregate_runs([no_metrics.run_id], workspace=workspace)
    with pytest.raises(FileNotFoundError, match="not found"):
        aggregate_runs(["missing-run-id"], workspace=workspace)
    with pytest.raises(ValueError, match="must not be empty"):
        aggregate_runs([], workspace=workspace)
    # Only val split requested works without test artifacts.
    val_only = aggregate_runs([e1_a.run_id, e1_b.run_id], workspace=workspace, splits=("val",))
    assert set(val_only["per_run"]["split"]) == {"val"}
    assert len(val_only["per_run"]) == 2


def test_paired_deltas_and_ablation_summary() -> None:
    rows = [
        {"run_id": "a", "experiment": "E1", "seed": 42, "split": "test", "accuracy": 0.70, "macro_f1": 0.60, "monilia_precision": 0.40, "monilia_recall": 0.50, "monilia_f1": 0.45},
        {"run_id": "b", "experiment": "E1", "seed": 123, "split": "test", "accuracy": 0.75, "macro_f1": 0.65, "monilia_precision": 0.45, "monilia_recall": 0.55, "monilia_f1": 0.50},
        {"run_id": "c", "experiment": "E2", "seed": 42, "split": "test", "accuracy": 0.72, "macro_f1": 0.62, "monilia_precision": 0.42, "monilia_recall": 0.52, "monilia_f1": 0.47},
        {"run_id": "d", "experiment": "E2", "seed": 123, "split": "test", "accuracy": 0.77, "macro_f1": 0.67, "monilia_precision": 0.47, "monilia_recall": 0.57, "monilia_f1": 0.52},
        {"run_id": "e", "experiment": "E3", "seed": 42, "split": "test", "accuracy": 0.82, "macro_f1": 0.74, "monilia_precision": 0.60, "monilia_recall": 0.68, "monilia_f1": 0.64},
        {"run_id": "f", "experiment": "E3", "seed": 123, "split": "test", "accuracy": 0.85, "macro_f1": 0.78, "monilia_precision": 0.64, "monilia_recall": 0.72, "monilia_f1": 0.68},
        {"run_id": "g", "experiment": "E3", "seed": 42, "split": "val", "accuracy": 0.99, "macro_f1": 0.99, "monilia_precision": 0.99, "monilia_recall": 0.99, "monilia_f1": 0.99},
    ]
    per_run = pd.DataFrame(rows)
    deltas = paired_deltas(per_run, split="test")
    assert list(deltas.columns) == [
        "comparison",
        "seed",
        "delta_accuracy",
        "delta_macro_f1",
        "delta_monilia_precision",
        "delta_monilia_recall",
        "delta_monilia_f1",
    ]
    assert len(deltas) == 4  # E3-E2 and E3-E1 for seeds 42 and 123
    e3_e2_42 = deltas[(deltas["comparison"] == "E3-E2") & (deltas["seed"] == 42)].iloc[0]
    assert e3_e2_42["delta_macro_f1"] == pytest.approx(0.74 - 0.62)
    assert e3_e2_42["delta_accuracy"] == pytest.approx(0.82 - 0.72)
    assert e3_e2_42["delta_monilia_f1"] == pytest.approx(0.64 - 0.47)
    e3_e1_123 = deltas[(deltas["comparison"] == "E3-E1") & (deltas["seed"] == 123)].iloc[0]
    assert e3_e1_123["delta_macro_f1"] == pytest.approx(0.78 - 0.65)
    assert e3_e1_123["delta_monilia_recall"] == pytest.approx(0.72 - 0.55)
    # Custom pairs and subset of common seeds (seed 999 missing) are handled.
    subset = paired_deltas(per_run, pairs=(("E1", "E2"),), split="test", metrics=("macro_f1",))
    assert list(subset["seed"]) == [42, 123]
    assert subset["delta_macro_f1"].tolist() == pytest.approx([-0.02, -0.02])
    assert paired_deltas(per_run, pairs=(("E1", "E3"),), split="val").empty is True

    ablation_frame = pd.DataFrame(
        [
            {"experiment": "E2", "seed": 42, "split": "test", "accuracy": 0.70, "macro_f1": 0.60, "monilia_f1": 0.50, "monilia_precision": 0.55, "monilia_recall": 0.45},
            {"experiment": "E2", "seed": 123, "split": "test", "accuracy": 0.80, "macro_f1": 0.70, "monilia_f1": 0.60, "monilia_precision": 0.65, "monilia_recall": 0.55},
            {"experiment": "A2", "seed": 42, "split": "test", "accuracy": 0.73, "macro_f1": 0.64, "monilia_f1": 0.56, "monilia_precision": 0.58, "monilia_recall": 0.54},
            {"experiment": "A3", "seed": 42, "split": "test", "accuracy": 0.76, "macro_f1": 0.67, "monilia_f1": 0.58, "monilia_precision": 0.60, "monilia_recall": 0.56},
            {"experiment": "A3", "seed": 123, "split": "test", "accuracy": 0.78, "macro_f1": 0.69, "monilia_f1": 0.62, "monilia_precision": 0.64, "monilia_recall": 0.60},
            {"experiment": "E3", "seed": 42, "split": "test", "accuracy": 0.82, "macro_f1": 0.74, "monilia_f1": 0.64, "monilia_precision": 0.66, "monilia_recall": 0.62},
            {"experiment": "E3", "seed": 123, "split": "test", "accuracy": 0.86, "macro_f1": 0.78, "monilia_f1": 0.68, "monilia_precision": 0.70, "monilia_recall": 0.66},
            {"experiment": "E3", "seed": 42, "split": "val", "accuracy": 0.99, "macro_f1": 0.99, "monilia_f1": 0.99, "monilia_precision": 0.99, "monilia_recall": 0.99},
        ]
    )
    table = ablation_summary(ablation_frame, split="test")
    assert table["code"].tolist() == ["A1", "A2", "A3", "A4"]
    assert table["source_experiment"].tolist() == ["E2", "A2", "A3", "E3"]
    assert table["n_seeds"].tolist() == [2, 1, 2, 2]
    a1 = table.iloc[0]
    assert a1["macro_f1_mean"] == pytest.approx(0.65)
    assert a1["macro_f1_std"] == pytest.approx(0.05)  # ddof=0
    assert a1["monilia_f1_mean"] == pytest.approx(0.55)
    assert a1["monilia_f1_std"] == pytest.approx(0.05)
    assert table.iloc[1]["macro_f1_std"] == pytest.approx(0.0)
    a4 = table.iloc[3]
    assert a4["macro_f1_mean"] == pytest.approx(0.76)
    assert a4["monilia_f1_mean"] == pytest.approx(0.66)
    assert a4["accuracy_mean"] == pytest.approx(0.84)
    assert a4["monilia_precision_mean"] == pytest.approx(0.68)
    assert a4["monilia_recall_mean"] == pytest.approx(0.64)
    # A1 reuses E2 runs and A4 reuses E3 runs (no separate A1/A4 experiment required).
    missing = ablation_summary(ablation_frame[ablation_frame["experiment"] != "A3"], split="test")
    a3 = missing.iloc[2]
    assert a3["n_seeds"] == 0
    assert pd.isna(a3["macro_f1_mean"]) and pd.isna(a3["monilia_f1_std"])


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _png_ok(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 1000 and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_visualization_functions_write_pngs_and_validate(tmp_path: Path) -> None:
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train_loss": [1.2, 0.9, 0.7],
            "val_loss": [1.1, 0.95, 0.8],
            "val_macro_f1": [0.4, 0.5, 0.6],
            "val_f1_monilia": [0.3, 0.45, 0.55],
            "val_accuracy": [0.5, 0.6, 0.65],
        }
    )
    history_path = tmp_path / "history.csv"
    write_csv_atomic(history_path, history)
    curves = visualization.plot_training_curves(history_path, tmp_path / "plots" / "curves.png")
    assert _png_ok(Path(curves))
    empty_history = tmp_path / "empty.csv"
    write_csv_atomic(empty_history, history.iloc[0:0])
    with pytest.raises(ValueError, match="empty"):
        visualization.plot_training_curves(empty_history, tmp_path / "empty.png")

    cm = [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    cm_path = tmp_path / "cm.json"
    cm_path.write_text(json.dumps(cm), encoding="utf-8")
    counts_png = visualization.plot_confusion_matrix(cm, CLASS_NAMES, tmp_path / "cm_counts.png")
    norm_png = visualization.plot_confusion_matrix(cm_path, CLASS_NAMES, tmp_path / "cm_norm.png", normalize=True)
    assert _png_ok(Path(counts_png)) and _png_ok(Path(norm_png))
    with pytest.raises(ValueError, match="square"):
        visualization.plot_confusion_matrix([[1, 2, 3], [4, 5, 6]], CLASS_NAMES, tmp_path / "bad.png")
    with pytest.raises(ValueError, match="class_names"):
        visualization.plot_confusion_matrix([[1, 0], [0, 1]], CLASS_NAMES, tmp_path / "bad2.png")

    metrics = _metrics_payload(0.7, 0.6)
    metrics["per_class"]["healthy"]["f1"] = 0.75
    metrics["per_class"]["black_pod_rot"]["f1"] = 0.65
    metrics["per_class"]["monilia"]["f1"] = 0.6
    per_class_png = visualization.plot_per_class_f1(metrics, tmp_path / "per_class.png")
    assert _png_ok(Path(per_class_png))
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({"metrics": metrics}), encoding="utf-8")
    per_class_from_file = visualization.plot_per_class_f1(metrics_path, tmp_path / "per_class_file.png")
    assert _png_ok(Path(per_class_from_file))

    disagreement = {
        "values": [0.0, 0.05, 0.1, 0.12, 0.2, 0.25, 0.4, 0.9],
        "summary": {"delta_min": 0.1, "delta_max": 0.4},
    }
    disagreement_path = tmp_path / "disagreement.json"
    disagreement_path.write_text(json.dumps(disagreement), encoding="utf-8")
    hist_png = visualization.plot_disagreement_histogram(
        disagreement_path, tmp_path / "disagreement.png", bins=8
    )
    assert _png_ok(Path(hist_png))
    with pytest.raises(ValueError, match="no per-sample"):
        visualization.plot_disagreement_histogram({"values": []}, tmp_path / "empty_hist.png")

    summary = pd.DataFrame(
        {
            "split": ["val", "val", "test", "test"],
            "experiment": ["E1", "E2", "E1", "E2"],
            "metric": ["macro_f1"] * 4,
            "mean": [0.7, 0.8, 0.72, 0.82],
            "std": [0.02, 0.01, 0.03, 0.02],
            "n": [2, 2, 2, 2],
        }
    )
    comparison_png = visualization.plot_experiment_comparison(
        summary, tmp_path / "comparison.png", metric="macro_f1", split="val"
    )
    assert _png_ok(Path(comparison_png))
    with pytest.raises(ValueError, match="No summary rows"):
        visualization.plot_experiment_comparison(summary, tmp_path / "missing.png", metric="accuracy")


# ---------------------------------------------------------------------------
# CLI smoke for config-check, audit dry-run, aggregate, list-runs
# ---------------------------------------------------------------------------


def test_cli_config_check_audit_dry_run_aggregate_and_list_runs(
    repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    e1_config = repo_root / "configs" / "experiments" / "e1_mobilenetv2.yaml"
    assert cli.main(["config-check", "--config", str(e1_config)]) == 0
    output = capsys.readouterr().out
    assert "OK experiment config: E1" in output

    raw, workspace = make_raw_manifests(
        tmp_path, per_class_train=1, per_class_val=1, per_class_test=1, size=(32, 32)
    )
    run_a = _create_completed_run(workspace, repo_root, "e1_mobilenetv2", 42, val_spec=(0.6, 0.5, 0.62))
    run_b = _create_completed_run(workspace, repo_root, "e1_mobilenetv2", 123, val_spec=(0.8, 0.7, 0.82))

    data_config = repo_root / "configs" / "data.yaml"
    assert (
        cli.main(
            [
                "audit",
                "--config",
                str(data_config),
                "--data-root",
                str(raw),
                "--workspace",
                str(workspace),
                "--dry-run",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "DRY RUN audit (no artifacts written)" in output
    assert "total_files: 9" in output

    assert cli.main(["list-runs", "--workspace", str(workspace)]) == 0
    output = capsys.readouterr().out
    assert run_a.run_id in output and run_b.run_id in output
    assert "E1" in output

    assert (
        cli.main(
            [
                "aggregate",
                "--run-ids",
                run_a.run_id,
                run_b.run_id,
                "--output",
                "reports/agg",
                "--splits",
                "val",
                "--workspace",
                str(workspace),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "Aggregate selesai" in output
    report_dir = workspace / "reports" / "agg"
    assert (report_dir / "summary.csv").exists() and (report_dir / "aggregate.json").exists()

    # --final cannot be combined with smoke-test overrides.
    assert (
        cli.main(
            [
                "train",
                "--config",
                str(e1_config),
                "--final",
                "--max-epochs",
                "1",
                "--workspace",
                str(workspace),
                "--data-root",
                str(raw),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "cannot be combined with --final" in err

    assert cli.main(["list-runs", "--workspace", str(tmp_path / "empty-ws")]) == 0
    assert "No runs found" in capsys.readouterr().out
