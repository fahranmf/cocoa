from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cocoa_mcsdr.training.metrics import compute_classification_metrics, metrics_to_dataframe

CLASS_NAMES = ["healthy", "black_pod_rot", "monilia"]


def test_known_confusion_matrix_and_metrics() -> None:
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2]
    metrics = compute_classification_metrics(y_true, y_pred, CLASS_NAMES)

    assert metrics["num_samples"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["confusion_matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert np.allclose(
        metrics["confusion_matrix_normalized"],
        [[2 / 3, 1 / 3, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]],
    )
    per_class = metrics["per_class"]
    assert list(per_class) == CLASS_NAMES
    assert per_class["healthy"] == {
        "precision": pytest.approx(1.0),
        "recall": pytest.approx(2 / 3),
        "f1": pytest.approx(0.8),
        "support": 3,
        "predicted": 2,
    }
    assert per_class["black_pod_rot"] == {
        "precision": pytest.approx(0.5),
        "recall": pytest.approx(0.5),
        "f1": pytest.approx(0.5),
        "support": 2,
        "predicted": 2,
    }
    assert per_class["monilia"] == {
        "precision": pytest.approx(0.5),
        "recall": pytest.approx(1.0),
        "f1": pytest.approx(2 / 3),
        "support": 1,
        "predicted": 2,
    }
    assert metrics["macro_precision"] == pytest.approx((1 + 0.5 + 0.5) / 3)
    assert metrics["macro_recall"] == pytest.approx((2 / 3 + 1 / 2 + 1) / 3)
    assert metrics["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    # Must be JSON-serializable for artifact storage.
    assert json.loads(json.dumps(metrics))["macro_f1"] == pytest.approx(metrics["macro_f1"])


def test_class_without_predictions_returns_zero_not_nan(capsys: pytest.CaptureFixture[str]) -> None:
    metrics = compute_classification_metrics([0, 0, 1, 1], [0, 0, 0, 0], CLASS_NAMES)
    captured = capsys.readouterr()
    assert captured.err == ""
    monilia = metrics["per_class"]["monilia"]
    assert monilia["precision"] == 0.0
    assert monilia["recall"] == 0.0
    assert monilia["f1"] == 0.0
    assert monilia["support"] == 0
    assert monilia["predicted"] == 0
    black_pod = metrics["per_class"]["black_pod_rot"]
    assert black_pod["precision"] == 0.0
    assert black_pod["recall"] == 0.0
    assert black_pod["support"] == 2
    assert black_pod["predicted"] == 0
    for value in metrics.values():
        if isinstance(value, float):
            assert np.isfinite(value)


def test_perfect_predictions() -> None:
    y = [0, 0, 1, 1, 2, 2]
    metrics = compute_classification_metrics(y, y, CLASS_NAMES)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    for name in CLASS_NAMES:
        assert metrics["per_class"][name]["f1"] == 1.0
        assert metrics["per_class"][name]["precision"] == 1.0
        assert metrics["per_class"][name]["recall"] == 1.0


def test_empty_inputs_are_safe() -> None:
    metrics = compute_classification_metrics([], [], CLASS_NAMES)
    assert metrics["num_samples"] == 0
    assert metrics["accuracy"] == 0.0
    assert metrics["macro_f1"] == 0.0
    assert metrics["confusion_matrix"] == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert metrics["per_class"]["monilia"]["support"] == 0


def test_metrics_to_dataframe() -> None:
    metrics = compute_classification_metrics([0, 1, 2], [0, 1, 1], CLASS_NAMES)
    frame = metrics_to_dataframe(metrics)
    assert list(frame.columns) == ["class_name", "precision", "recall", "f1", "support", "predicted"]
    assert frame["class_name"].tolist() == CLASS_NAMES
    row = frame.iloc[1]
    assert row["precision"] == pytest.approx(0.5)
    assert row["recall"] == pytest.approx(1.0)
    assert row["support"] == 1
    assert row["predicted"] == 2
