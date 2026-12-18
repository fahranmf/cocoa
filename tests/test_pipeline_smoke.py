from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import CLASS_NAMES, make_config, make_raw_manifests

from cocoa_mcsdr.evaluation import efficiency, visualization
from cocoa_mcsdr.evaluation.evaluator import final_evaluate
from cocoa_mcsdr.experiments import runner
from cocoa_mcsdr.experiments.aggregate import aggregate_runs, write_aggregate_reports
from cocoa_mcsdr.utils.io import read_json

SMOKE_EXPERIMENTS = {
    "e1_mobilenetv2": {"id": "E1", "cbam": False, "mcsdr": False, "weighting": "minority"},
    "e2_mobilenetv2_cbam": {"id": "E2", "cbam": True, "mcsdr": False, "weighting": "minority"},
    "e3_mobilenetv2_cbam_mcsdr": {"id": "E3", "cbam": True, "mcsdr": True, "weighting": "minority"},
    "a2_weighted_ce": {"id": "A2", "cbam": True, "mcsdr": False, "weighting": "minority"},
    "a3_uniform_disagreement": {"id": "A3", "cbam": True, "mcsdr": True, "weighting": "uniform"},
}


def _smoke_config(experiment: str, repo_root: Path) -> dict:
    return make_config(
        experiment,
        image_size=32,
        batch_size=3,
        epochs=1,
        num_workers=0,
        pretrained=False,
        repo_root=repo_root,
        overrides={"training.early_stopping.patience": 1},
    )


def test_end_to_end_e1_e2_e3_a2_a3_on_cpu_with_final_test_lock(repo_root: Path, tmp_path: Path) -> None:
    raw, workspace = make_raw_manifests(
        tmp_path, per_class_train=2, per_class_val=2, per_class_test=2, size=(32, 32)
    )
    configs = {name: _smoke_config(name, repo_root) for name in SMOKE_EXPERIMENTS}
    contexts = {}

    for name, expected in SMOKE_EXPERIMENTS.items():
        context = runner.run_single(
            configs[name],
            seed=42,
            final=False,
            workspace=workspace,
            raw_root=raw,
            repo_root=repo_root,
            device="cpu",
            verbose=False,
        )
        contexts[name] = context
        status = context.read_status()
        assert status["status"] == "completed", (name, status)
        assert status["experiment"] == expected["id"]
        assert status["seed"] == 42
        assert status["final"] is False
        assert status["test_evaluated"] is False
        assert status["error"] is None
        assert status["device"] == "cpu"
        assert status["epochs_completed"] == 1
        assert status["environment"]["torch"]

        # Core artifacts for a completed validation run.
        assert context.best_checkpoint_path.exists()
        assert context.last_checkpoint_path.exists()
        history = pd.read_csv(context.history_path)
        assert history["epoch"].tolist() == [1]
        assert set(["train_loss", "val_loss", "val_macro_f1"]).issubset(history.columns)
        assert np.isfinite(history["train_loss"]).all() and np.isfinite(history["val_loss"]).all()

        metrics_payload = read_json(context.metrics_val_path)
        assert metrics_payload["split"] == "val"
        assert metrics_payload["experiment"] == expected["id"]
        assert metrics_payload["mcsdr_enabled"] is expected["mcsdr"]
        assert metrics_payload["epochs_completed"] == 1
        assert metrics_payload["metrics"]["num_samples"] == 6
        assert set(metrics_payload["metrics"]["per_class"]) == set(CLASS_NAMES)
        assert metrics_payload["loss"] is not None and np.isfinite(metrics_payload["loss"])
        assert status["best_val_macro_f1"] == pytest.approx(metrics_payload["metrics"]["macro_f1"])

        predictions = pd.read_csv(context.predictions_val_path)
        assert len(predictions) == 6
        assert predictions["sample_id"].is_unique
        assert set(predictions["true_class"]) == set(CLASS_NAMES)
        prob_columns = [f"prob_{name}" for name in CLASS_NAMES]
        assert np.allclose(predictions[prob_columns].sum(axis=1), 1.0, atol=1e-6)
        # Validation manifest was never used for fitting.
        val_manifest = pd.read_csv(workspace / "manifests" / "val.csv")
        assert predictions["sample_id"].astype(str).tolist() == val_manifest["sample_id"].astype(str).tolist()

        if expected["cbam"]:
            assert metrics_payload["disagreement"] is not None
            disagreement = read_json(context.disagreement_val_path)
            assert disagreement["variant"] == "cbam"
            assert len(disagreement["values"]) == 6
            assert all(0.0 <= value <= 1.0 for value in disagreement["values"])
            assert disagreement["summary"]["count"] == 6
            assert "disagreement" in predictions.columns
            assert predictions["disagreement"].between(0.0, 1.0).all()
        else:
            assert metrics_payload["disagreement"] is None
            assert not context.disagreement_val_path.exists()
            assert "disagreement" not in predictions.columns

        # Non-final runs must never have touched test.
        assert not context.metrics_test_path.exists()
        assert not context.predictions_test_path.exists()
        assert "Run completed" in context.log_path.read_text(encoding="utf-8")

    e3_context = contexts["e3_mobilenetv2_cbam_mcsdr"]
    e3_config = configs["e3_mobilenetv2_cbam_mcsdr"]
    e3_run_id = e3_context.run_id

    # Tuning runs (final=False) are refused by the test evaluator.
    with pytest.raises(PermissionError, match="not marked final"):
        final_evaluate(e3_context, workspace=workspace, raw_root=raw, device="cpu")

    # Re-issuing the completed run with final=True promotes it and evaluates test once.
    log_before = e3_context.log_path.read_text(encoding="utf-8")
    final_context = runner.run_single(
        e3_config,
        seed=42,
        final=True,
        workspace=workspace,
        raw_root=raw,
        repo_root=repo_root,
        device="cpu",
        verbose=False,
    )
    assert final_context.run_id == e3_run_id
    log_after = final_context.log_path.read_text(encoding="utf-8")
    assert len(log_after) > len(log_before)
    assert "running locked test evaluation" in log_after
    assert "Test evaluation complete" in log_after
    assert pd.read_csv(final_context.history_path)["epoch"].tolist() == [1]  # no extra training epochs
    status = final_context.read_status()
    assert status["status"] == "completed"
    assert status["final"] is True
    assert status["test_evaluated"] is True
    evaluated_at = status["test_evaluated_at"]
    assert evaluated_at is not None

    test_payload = read_json(final_context.metrics_test_path)
    assert test_payload["split"] == "test"
    assert test_payload["seed"] == 42
    assert test_payload["experiment"] == "E3"
    assert test_payload["metrics"]["num_samples"] == 6
    assert test_payload["disagreement"] is not None
    assert test_payload["test_manifest_checksum"] == runner.require_manifests(
        workspace / "manifests"
    )["test.csv"]
    test_predictions = pd.read_csv(final_context.predictions_test_path)
    assert len(test_predictions) == 6
    assert set(test_predictions["true_class"]) == set(CLASS_NAMES)
    assert "disagreement" in test_predictions.columns
    assert test_predictions["disagreement"].between(0.0, 1.0).all()
    test_metrics_before = final_context.metrics_test_path.read_text(encoding="utf-8")

    # Calling again skips both training and re-evaluation.
    again = runner.run_single(
        e3_config,
        seed=42,
        final=True,
        workspace=workspace,
        raw_root=raw,
        repo_root=repo_root,
        device="cpu",
        verbose=False,
    )
    assert again.read_status()["test_evaluated_at"] == evaluated_at
    assert "test already evaluated" in again.log_path.read_text(encoding="utf-8")
    assert again.metrics_test_path.read_text(encoding="utf-8") == test_metrics_before
    with pytest.raises(RuntimeError, match="already evaluated on test"):
        final_evaluate(again, workspace=workspace, raw_root=raw, device="cpu")

    # Aggregate validation metrics across E1/E2/E3/A2/A3 and write report files.
    all_run_ids = [context.run_id for context in contexts.values()]
    aggregated = aggregate_runs(all_run_ids, workspace=workspace, splits=("val", "test"))
    per_run = aggregated["per_run"]
    assert set(per_run[per_run["split"] == "val"]["experiment"]) == {"E1", "E2", "E3", "A2", "A3"}
    assert len(per_run[per_run["split"] == "val"]) == 5
    assert set(per_run[per_run["split"] == "test"]["experiment"]) == {"E3"}  # only E3 is final/evaluated
    summary = aggregated["summary"]
    for experiment in ("E1", "E2", "E3", "A2", "A3"):
        row = summary[
            (summary["split"] == "val") & (summary["experiment"] == experiment) & (summary["metric"] == "macro_f1")
        ].iloc[0]
        assert row["n"] == 1
        assert row["std"] == pytest.approx(0.0)
        assert 0.0 <= row["mean"] <= 1.0
    report_dir = workspace / "reports" / "smoke"
    paths = write_aggregate_reports(aggregated, report_dir)
    assert all(Path(path).exists() and Path(path).stat().st_size > 0 for path in paths.values())

    # Visualization helpers work on real smoke artifacts.
    plot_dir = workspace / "reports" / "plots"
    plots = [
        visualization.plot_training_curves(final_context.history_path, plot_dir / "curves.png"),
        visualization.plot_confusion_matrix(
            test_payload["metrics"]["confusion_matrix"], CLASS_NAMES, plot_dir / "cm.png"
        ),
        visualization.plot_per_class_f1(final_context.metrics_test_path, plot_dir / "per_class.png"),
        visualization.plot_disagreement_histogram(final_context.disagreement_val_path, plot_dir / "d_hist.png"),
        visualization.plot_experiment_comparison(summary, plot_dir / "comparison.png", split="val"),
    ]
    for path in plots:
        assert Path(path).exists() and Path(path).stat().st_size > 1000
        assert Path(path).read_bytes()[:4] == b"\x89PNG"

    # Efficiency benchmark works on the completed smoke run and saves JSON.
    efficiency_payload = efficiency.benchmark_run(
        final_context, device="cpu", input_size=32, batch_sizes=(1,), warmup=0, iters=1
    )
    assert final_context.efficiency_path.exists()
    assert efficiency_payload["run_id"] == final_context.run_id
    assert efficiency_payload["params"] > 2_000_000
    assert efficiency_payload["checkpoint_size_bytes"] > 0
    assert efficiency_payload["batch_results"]["1"]["latency_ms_per_image_mean"] > 0
    assert efficiency_payload["throughput_batch32_images_per_sec"] is None

    # Train disagreement report (spec 8.1) is allowed only for train/val.
    from cocoa_mcsdr.evaluation.evaluator import evaluate_disagreement_split

    train_payload = evaluate_disagreement_split(
        final_context, split="train", workspace=workspace, raw_root=raw, device="cpu"
    )
    assert final_context.disagreement_train_path.exists()
    assert train_payload["split"] == "train"
    assert train_payload["variant"] == "cbam"
    assert len(train_payload["values"]) == 6
    assert all(0.0 <= value <= 1.0 for value in train_payload["values"])
    assert train_payload["summary"]["count"] == 6
    assert read_json(final_context.disagreement_train_path)["summary"]["count"] == 6
    with pytest.raises(PermissionError, match="only train/val"):
        evaluate_disagreement_split(final_context, split="test", workspace=workspace, raw_root=raw)
    with pytest.raises(ValueError, match="CBAM"):
        evaluate_disagreement_split(
            contexts["e1_mobilenetv2"], split="train", workspace=workspace, raw_root=raw, device="cpu"
        )


def test_fresh_final_run_trains_and_evaluates_test_once(repo_root: Path, tmp_path: Path) -> None:
    raw, workspace = make_raw_manifests(
        tmp_path, per_class_train=2, per_class_val=2, per_class_test=2, size=(32, 32)
    )
    config = make_config(
        "e1_mobilenetv2",
        image_size=32,
        batch_size=3,
        epochs=1,
        num_workers=0,
        pretrained=False,
        repo_root=repo_root,
        overrides={"training.early_stopping.patience": 1},
    )
    context = runner.run_single(
        config,
        seed=42,
        final=True,
        workspace=workspace,
        raw_root=raw,
        repo_root=repo_root,
        device="cpu",
        verbose=False,
    )
    status = context.read_status()
    assert status["status"] == "completed"
    assert status["final"] is True
    assert status["test_evaluated"] is True
    assert context.metrics_val_path.exists()
    assert context.metrics_test_path.exists()
    assert context.predictions_test_path.exists()
    test_metrics = read_json(context.metrics_test_path)
    assert test_metrics["split"] == "test"
    assert test_metrics["metrics"]["num_samples"] == 6
    assert test_metrics["disagreement"] is None
    test_frame = pd.read_csv(context.predictions_test_path)
    assert len(test_frame) == 6
    assert "disagreement" not in test_frame.columns
    with pytest.raises(RuntimeError, match="already evaluated on test"):
        final_evaluate(context, workspace=workspace, raw_root=raw, device="cpu")
