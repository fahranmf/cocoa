"""Evaluation engine, prediction artifacts, and the final test lock."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from cocoa_mcsdr.config import EXPECTED_CLASS_NAMES
from cocoa_mcsdr.data.dataset import build_eval_loader
from cocoa_mcsdr.losses.mcsdr import compute_attention_disagreement, summarize_disagreement
from cocoa_mcsdr.models.mobilenetv2 import ModelOutput, build_model_from_config, extract_logits
from cocoa_mcsdr.training.checkpoint import load_training_checkpoint
from cocoa_mcsdr.training.metrics import compute_classification_metrics
from cocoa_mcsdr.utils.io import read_json, write_csv_atomic, write_json_atomic
from cocoa_mcsdr.utils.workspace import (
    get_device,
    resolve_manifest_dir,
    resolve_raw_root,
)


def evaluate_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str | torch.device = "cpu",
    class_names: Sequence[str] = EXPECTED_CLASS_NAMES,
    criterion: Any | None = None,
    compute_disagreement: bool = False,
    delta_min: float = 0.05,
    delta_max: float = 0.25,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Run inference over a DataLoader and return predictions + metrics.

    ``criterion`` (optional) is called as ``criterion(output, targets)`` and
    must return an object with a scalar ``total`` attribute; it is used for
    validation loss. ``compute_disagreement`` requires a CBAM model.
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    needs_attention = bool(compute_disagreement) or bool(getattr(criterion, "requires_attention", False))

    sample_ids: list[str] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[list[float]] = []
    disagreements: list[float] = []
    loss_sum = 0.0
    loss_count = 0

    with torch.inference_mode():
        for batch in loader:
            images, targets, ids = batch
            images = images.to(device)
            targets_device = targets.to(device).long()

            if needs_attention:
                output: Any = model(images, return_attention=True)
                logits = extract_logits(output)
                if isinstance(output, ModelOutput):
                    batch_disagreement = compute_attention_disagreement(
                        output.channel_refined,
                        output.spatial_attention,
                        eps=eps,
                    )
                else:
                    batch_disagreement = None
            else:
                output = model(images)
                logits = extract_logits(output)
                batch_disagreement = None

            if criterion is not None:
                breakdown = criterion(output, targets_device)
                total = breakdown.total if hasattr(breakdown, "total") else breakdown
                loss_sum += float(total.detach().float().item()) * int(targets_device.shape[0])
                loss_count += int(targets_device.shape[0])

            probs = torch.softmax(logits.float(), dim=-1)
            preds = probs.argmax(dim=-1)

            sample_ids.extend(
                [
                    str(value.item()) if isinstance(value, torch.Tensor) and value.ndim == 0 else str(value)
                    for value in ids
                ]
            )
            y_true.extend(targets_device.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())
            probabilities.extend(probs.detach().cpu().tolist())
            if compute_disagreement:
                if batch_disagreement is None:
                    raise ValueError(
                        "compute_disagreement=True requires a CBAM model returning ModelOutput"
                    )
                disagreements.extend(batch_disagreement.detach().cpu().tolist())

    y_true_array = np.asarray(y_true, dtype=np.int64)
    y_pred_array = np.asarray(y_pred, dtype=np.int64)
    metrics = compute_classification_metrics(y_true_array, y_pred_array, class_names)
    disagreement_values = np.asarray(disagreements, dtype=np.float64) if compute_disagreement else None
    disagreement_summary = (
        summarize_disagreement(disagreement_values, delta_min=delta_min, delta_max=delta_max)
        if disagreement_values is not None
        else None
    )
    return {
        "sample_ids": sample_ids,
        "y_true": y_true_array,
        "y_pred": y_pred_array,
        "probabilities": np.asarray(probabilities, dtype=np.float64).reshape(len(sample_ids), len(class_names)),
        "metrics": metrics,
        "loss": (loss_sum / loss_count) if loss_count else None,
        "disagreements": disagreement_values,
        "disagreement_summary": disagreement_summary,
    }


def predictions_frame(
    result: Mapping[str, Any],
    manifest: pd.DataFrame,
    class_names: Sequence[str] = EXPECTED_CLASS_NAMES,
) -> pd.DataFrame:
    """Build a prediction table with sample metadata and per-class probabilities."""
    rel_path_map = dict(
        zip(manifest["sample_id"].astype(str), manifest["rel_path"].astype(str))
    )
    ids = list(result["sample_ids"])
    frame = pd.DataFrame(
        {
            "sample_id": ids,
            "rel_path": [rel_path_map.get(sample_id, "") for sample_id in ids],
            "y_true": [int(v) for v in result["y_true"]],
            "y_pred": [int(v) for v in result["y_pred"]],
            "true_class": [class_names[int(v)] for v in result["y_true"]],
            "pred_class": [class_names[int(v)] for v in result["y_pred"]],
        }
    )
    probs = np.asarray(result["probabilities"], dtype=np.float64)
    for index, name in enumerate(class_names):
        frame[f"prob_{name}"] = probs[:, index]
    if result.get("disagreements") is not None:
        frame["disagreement"] = np.asarray(result["disagreements"], dtype=np.float64)
    return frame


def evaluate_disagreement_split(
    run: Any,
    split: str = "train",
    *,
    workspace: str | Path | None = None,
    raw_root: str | Path | None = None,
    device: str | torch.device | None = None,
    repo_root: str | Path | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Report per-sample attention disagreement ``D`` on train/val only.

    Used during bounds tuning to check that the validation quantile bounds are
    not degenerate with respect to the training distribution. ``test`` is
    always refused here; it is only readable through :func:`final_evaluate`.
    """
    from cocoa_mcsdr.experiments.registry import utc_now

    if split not in {"train", "val"}:
        raise PermissionError(
            f"Split '{split}' is not allowed for disagreement diagnostics; only train/val are readable"
        )
    status = run.read_status()
    if status.get("status") != "completed":
        raise RuntimeError(
            f"Run '{run.run_id}' must be completed before computing disagreement diagnostics"
        )
    cfg = dict(run.config)
    if not cfg:
        raise RuntimeError(f"Run '{run.run_id}' has no resolved config")
    variant = str(cfg["model"]["variant"])
    if variant != "cbam":
        raise ValueError("Disagreement diagnostics require a CBAM variant run")
    workspace_path = Path(workspace) if workspace is not None else Path(run.registry.workspace)
    manifest_dir = resolve_manifest_dir(cfg, workspace_path)
    manifest_path = manifest_dir / f"{split}.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{split}.csv not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    raw = Path(raw_root) if raw_root is not None else resolve_raw_root(cfg, repo_root=repo_root)
    class_names = list(cfg["project"]["class_names"])
    device_obj = torch.device(device) if device is not None else get_device()
    if not run.best_checkpoint_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {run.best_checkpoint_path}")

    model = build_model_from_config(cfg, init_seed=int(run.seed), pretrained=False)
    load_training_checkpoint(run.best_checkpoint_path, model=model, device="cpu")
    model.to(device_obj)

    resolved_workers = (
        int(cfg["data"]["num_workers"]) if num_workers is None else int(num_workers)
    )
    resolved_batch = (
        int(cfg["training"]["batch_size"]) if batch_size is None else int(batch_size)
    )
    loader = build_eval_loader(
        manifest_path,
        raw,
        batch_size=resolved_batch,
        num_workers=resolved_workers,
        seed=int(run.seed),
        image_size=int(cfg["data"]["image_size"]),
        class_names=class_names,
    )
    mcsdr_cfg = cfg["loss"]["mcsdr"]
    result = evaluate_loader(
        model,
        loader,
        device_obj,
        class_names=class_names,
        criterion=None,
        compute_disagreement=True,
        delta_min=float(mcsdr_cfg["delta_min"]),
        delta_max=float(mcsdr_cfg["delta_max"]),
    )
    if result["disagreements"] is None:
        raise RuntimeError("Disagreement values were not produced for a CBAM run")
    payload = {
        "run_id": run.run_id,
        "experiment": run.experiment,
        "seed": int(run.seed),
        "split": split,
        "evaluated_at": utc_now(),
        "checkpoint": "best.pt",
        "variant": variant,
        "delta_min": float(mcsdr_cfg["delta_min"]),
        "delta_max": float(mcsdr_cfg["delta_max"]),
        "summary": result["disagreement_summary"],
        "sample_ids": list(result["sample_ids"]),
        "values": [float(value) for value in result["disagreements"]],
        "manifest_checksum": status.get("manifest_checksums", {}).get(f"{split}.csv"),
    }
    target = (
        run.disagreement_train_path if split == "train" else run.disagreement_val_path
    )
    write_json_atomic(target, payload)
    return payload


def load_run_metrics(
    run_id: str,
    workspace: str | Path | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Load cached metrics for one run/split, with a clear error when missing."""
    from cocoa_mcsdr.utils.workspace import resolve_workspace

    workspace_path = resolve_workspace(workspace)
    metrics_path = workspace_path / "runs" / run_id / f"metrics_{split}.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics for run '{run_id}' split '{split}' not found: {metrics_path}. "
            "Run has not produced this artifact yet."
        )
    payload = read_json(metrics_path)
    if isinstance(payload, Mapping) and "metrics" in payload:
        return dict(payload["metrics"])
    if isinstance(payload, Mapping):
        return dict(payload)
    raise RuntimeError(f"Unexpected metrics payload in {metrics_path}")


def final_evaluate(
    run: Any,
    config: Mapping[str, Any] | None = None,
    workspace: str | Path | None = None,
    raw_root: str | Path | None = None,
    device: str | torch.device | None = None,
    repo_root: str | Path | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Evaluate a completed *final* run on the locked test split exactly once.

    Guard sequence:
    1. Refuse runs whose status is not ``final=True`` (tuning runs).
    2. Refuse runs that already have ``test_evaluated=True``.
    3. Only this function constructs and reads the test loader.
    """
    from cocoa_mcsdr.experiments.registry import utc_now

    status = run.read_status()
    if not status.get("final", False):
        raise PermissionError(
            f"Run '{run.run_id}' is not marked final; test evaluation is refused. "
            "Select it via validation first and call mark_final()/run with final=True."
        )
    if status.get("test_evaluated", False):
        raise RuntimeError(
            f"Run '{run.run_id}' was already evaluated on test at "
            f"{status.get('test_evaluated_at')}; re-evaluation is refused."
        )

    cfg = dict(config) if config is not None else dict(run.config)
    if not cfg:
        raise RuntimeError(f"Run '{run.run_id}' has no resolved config")
    workspace_path = Path(workspace) if workspace is not None else Path(run.registry.workspace)
    manifest_dir = resolve_manifest_dir(cfg, workspace_path)
    test_manifest_path = manifest_dir / "test.csv"
    if not test_manifest_path.exists():
        raise FileNotFoundError(
            f"test.csv not found: {test_manifest_path}. Run audit and split first."
        )
    manifest = pd.read_csv(test_manifest_path)
    raw = Path(raw_root) if raw_root is not None else resolve_raw_root(cfg, repo_root=repo_root)
    class_names = list(cfg["project"]["class_names"])
    variant = str(cfg["model"]["variant"])
    device_obj = torch.device(device) if device is not None else get_device()
    mcsdr_cfg = cfg["loss"]["mcsdr"]
    delta_min = float(mcsdr_cfg["delta_min"])
    delta_max = float(mcsdr_cfg["delta_max"])

    model = build_model_from_config(cfg, init_seed=int(run.seed), pretrained=False)
    checkpoint_info = load_training_checkpoint(
        run.best_checkpoint_path,
        model=model,
        device="cpu",
    )
    model.to(device_obj)

    resolved_workers = (
        int(cfg["data"]["num_workers"]) if num_workers is None else int(num_workers)
    )
    resolved_batch = (
        int(cfg["training"]["batch_size"]) if batch_size is None else int(batch_size)
    )
    test_loader = build_eval_loader(
        test_manifest_path,
        raw,
        batch_size=resolved_batch,
        num_workers=resolved_workers,
        seed=int(run.seed),
        image_size=int(cfg["data"]["image_size"]),
        class_names=class_names,
    )
    result = evaluate_loader(
        model,
        test_loader,
        device_obj,
        class_names=class_names,
        criterion=None,
        compute_disagreement=(variant == "cbam"),
        delta_min=delta_min,
        delta_max=delta_max,
    )

    frame = predictions_frame(result, manifest, class_names)
    write_csv_atomic(run.predictions_test_path, frame)

    manifest_checksums = status.get("manifest_checksums", {})
    payload = {
        "run_id": run.run_id,
        "experiment": run.experiment,
        "seed": int(run.seed),
        "split": "test",
        "evaluated_at": utc_now(),
        "checkpoint": "best.pt",
        "best_epoch": checkpoint_info.get("best_epoch"),
        "last_epoch": checkpoint_info.get("epoch"),
        "class_names": class_names,
        "metrics": result["metrics"],
        "disagreement": result["disagreement_summary"],
        "test_manifest_checksum": manifest_checksums.get("test.csv"),
    }
    write_json_atomic(run.metrics_test_path, payload)
    run.mark_test_evaluated()
    return payload
