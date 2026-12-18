"""Training engine: criterion, epoch loop, validation, checkpointing, early stopping."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from cocoa_mcsdr.config import EXPECTED_CLASS_NAMES, canonical_json
from cocoa_mcsdr.evaluation.evaluator import evaluate_loader
from cocoa_mcsdr.losses.mcsdr import (
    LossBreakdown,
    MCSDRLoss,
    MCSDRLossOutput,
    compute_class_weights,
    compute_total_loss,
)
from cocoa_mcsdr.models.mobilenetv2 import ModelOutput, extract_logits
from cocoa_mcsdr.training.checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from cocoa_mcsdr.training.metrics import compute_classification_metrics
from cocoa_mcsdr.utils.io import write_csv_atomic
from cocoa_mcsdr.utils.seed import capture_rng_state, restore_rng_state


class NonFiniteLossError(RuntimeError):
    """Raised when a training/validation loss or gradient is NaN/Inf."""


def device_supports_amp(device: str | torch.device) -> bool:
    return torch.device(device).type == "cuda" and torch.cuda.is_available()


def build_grad_scaler(device: str | torch.device, amp_enabled: bool) -> Any | None:
    """Return a GradScaler on CUDA when AMP is enabled, else ``None``."""
    if not (amp_enabled and device_supports_amp(device)):
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except AttributeError:  # pragma: no cover - older torch fallback
        return torch.cuda.amp.GradScaler()


class Criterion(nn.Module):
    """Combines CE (optionally minority-weighted) with optional MCSDR."""

    def __init__(
        self,
        config: Mapping[str, Any],
        class_counts: Sequence[int],
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        loss_cfg = config["loss"]
        mcsdr_cfg = loss_cfg["mcsdr"]
        self.ce_weighting = str(loss_cfg["ce_weighting"])
        self.alpha = float(mcsdr_cfg["alpha"])
        self.mcsdr_enabled = bool(mcsdr_cfg["enabled"])
        self.weighting = str(mcsdr_cfg["weighting"])
        self.lambda_ = float(mcsdr_cfg["lambda"])
        self.delta_min = float(mcsdr_cfg["delta_min"])
        self.delta_max = float(mcsdr_cfg["delta_max"])
        self.class_counts = [int(count) for count in class_counts]

        if self.ce_weighting == "minority":
            ce_weight = compute_class_weights(
                self.class_counts,
                alpha=self.alpha,
                device=torch.device(device),
                dtype=torch.float32,
            )
            self.register_buffer("ce_weight", ce_weight)
        else:
            self.ce_weight = None

        if self.mcsdr_enabled:
            self.mcsdr_loss_fn: MCSDRLoss | None = MCSDRLoss(
                alpha=self.alpha,
                delta_min=self.delta_min,
                delta_max=self.delta_max,
                weighting=self.weighting,
                class_counts=self.class_counts,
            ).to(device)
        else:
            self.mcsdr_loss_fn = None

    @property
    def requires_attention(self) -> bool:
        return self.mcsdr_enabled

    def forward(
        self,
        output: torch.Tensor | ModelOutput,
        targets: torch.Tensor,
    ) -> LossBreakdown:
        logits = extract_logits(output)
        mcsdr_output: MCSDRLossOutput | None = None
        if self.mcsdr_enabled:
            if self.mcsdr_loss_fn is None or not isinstance(output, ModelOutput):
                raise RuntimeError(
                    "MCSDR is enabled but the model did not return attention maps (ModelOutput)"
                )
            with torch.autocast(device_type=targets.device.type, enabled=False):
                mcsdr_output = self.mcsdr_loss_fn(
                    output.channel_refined,
                    output.spatial_attention,
                    targets,
                )
        ce_weight = self.ce_weight
        if ce_weight is not None and ce_weight.device != targets.device:
            ce_weight = ce_weight.to(targets.device)
        return compute_total_loss(
            logits,
            targets,
            ce_weight=ce_weight,
            mcsdr_loss_fn=self.mcsdr_loss_fn if self.mcsdr_enabled else None,
            mcsdr_output=mcsdr_output,
            lambda_=self.lambda_ if self.mcsdr_enabled else 0.0,
        )


def build_criterion(
    config: Mapping[str, Any],
    class_counts: Sequence[int],
    device: str | torch.device = "cpu",
) -> Criterion:
    return Criterion(config, class_counts, device=device)


def class_counts_from_frame(frame: pd.DataFrame, num_classes: int = 3) -> list[int]:
    counts = frame["class_idx"].astype(int).value_counts().to_dict()
    return [int(counts.get(index, 0)) for index in range(num_classes)]


def build_optimizer(model: nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    training = config["training"]
    if training["optimizer"] != "adam":
        raise ValueError(f"Unsupported optimizer: {training['optimizer']}")
    return torch.optim.Adam(
        model.parameters(),
        lr=float(training["lr"]),
        weight_decay=float(training["weight_decay"]),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    sched_cfg = config["training"]["scheduler"]
    if sched_cfg["name"] != "reduce_lr_on_plateau":
        raise ValueError(f"Unsupported scheduler: {sched_cfg['name']}")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(sched_cfg["factor"]),
        patience=int(sched_cfg["patience"]),
        min_lr=float(sched_cfg["min_lr"]),
    )


def _check_finite_gradients(model: nn.Module, context: str) -> None:
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            raise NonFiniteLossError(f"Non-finite gradient detected at {context} in '{name}'")


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Any | None,
    criterion: Criterion,
    device: str | torch.device,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Train for one epoch and return aggregate training statistics."""
    device = torch.device(device)
    model.train()
    criterion.train()
    use_amp = bool(config["training"]["amp"]) and device.type == "cuda" and scaler is not None

    y_true: list[int] = []
    y_pred: list[int] = []
    loss_sum = 0.0
    ce_sum = 0.0
    mcsdr_sum = 0.0
    disagreement_sum = 0.0
    step = 0
    total = 0

    for step, batch in enumerate(loader, start=1):
        images, targets, _sample_ids = batch
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).long()
        optimizer.zero_grad(set_to_none=True)

        autocast_kwargs: dict[str, Any] = {"device_type": device.type, "enabled": use_amp}
        if use_amp:
            autocast_kwargs["dtype"] = torch.float16
        with torch.autocast(**autocast_kwargs):
            if criterion.requires_attention:
                output: Any = model(images, return_attention=True)
            else:
                output = model(images)
            breakdown = criterion(output, targets)
            loss = breakdown.total

        if not bool(torch.isfinite(loss.detach()).all()):
            raise NonFiniteLossError(
                f"Non-finite training loss ({float(loss.detach().float().item())}) at epoch step {step}"
            )

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            _check_finite_gradients(model, f"epoch step {step}")
            optimizer.step()

        batch_size = int(targets.shape[0])
        total += batch_size
        loss_sum += float(loss.detach().float().item()) * batch_size
        ce_sum += float(breakdown.ce.detach().float().item()) * batch_size
        if breakdown.mcsdr is not None:
            mcsdr_sum += float(breakdown.mcsdr.detach().float().item()) * batch_size
            if breakdown.disagreement is not None:
                disagreement_sum += float(breakdown.disagreement.detach().float().sum().item())

        logits = extract_logits(output).detach().float()
        y_true.extend(targets.detach().cpu().tolist())
        y_pred.extend(logits.argmax(dim=-1).detach().cpu().tolist())

    if total == 0:
        raise RuntimeError("Training loader produced zero samples")
    metrics = compute_classification_metrics(y_true, y_pred, EXPECTED_CLASS_NAMES)
    return {
        "loss": loss_sum / total,
        "ce": ce_sum / total,
        "mcsdr": (mcsdr_sum / total) if criterion.mcsdr_enabled else None,
        "d_mean": (disagreement_sum / total) if criterion.mcsdr_enabled else None,
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "samples": total,
    }


def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: Criterion,
    device: str | torch.device,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate on validation data with the training criterion (no gradients)."""
    evaluation = evaluate_loader(
        model,
        loader,
        device=device,
        class_names=EXPECTED_CLASS_NAMES,
        criterion=criterion,
        compute_disagreement=criterion.requires_attention,
        delta_min=float(config["loss"]["mcsdr"]["delta_min"]),
        delta_max=float(config["loss"]["mcsdr"]["delta_max"]),
    )
    return {
        "loss": float(evaluation["loss"]) if evaluation["loss"] is not None else float("nan"),
        "metrics": evaluation["metrics"],
        "disagreement": evaluation["disagreement_summary"],
        "disagreements": evaluation["disagreements"],
    }


def _history_row(
    epoch: int,
    lr: float,
    train_metrics: Mapping[str, Any],
    val_result: Mapping[str, Any],
    epoch_seconds: float,
) -> dict[str, Any]:
    metrics = val_result["metrics"]
    per_class = metrics["per_class"]
    disagreement = val_result.get("disagreement") or {}
    row: dict[str, Any] = {
        "epoch": int(epoch),
        "lr": float(lr),
        "epoch_seconds": float(epoch_seconds),
        "train_loss": float(train_metrics["loss"]),
        "train_accuracy": float(train_metrics["accuracy"]),
        "train_macro_f1": float(train_metrics["macro_f1"]),
        "train_d_mean": train_metrics.get("d_mean"),
        "val_loss": float(val_result["loss"]),
        "val_accuracy": float(metrics["accuracy"]),
        "val_macro_precision": float(metrics["macro_precision"]),
        "val_macro_recall": float(metrics["macro_recall"]),
        "val_macro_f1": float(metrics["macro_f1"]),
    }
    for class_name in EXPECTED_CLASS_NAMES:
        row[f"val_f1_{class_name}"] = float(per_class[class_name]["f1"])
        row[f"val_precision_{class_name}"] = float(per_class[class_name]["precision"])
        row[f"val_recall_{class_name}"] = float(per_class[class_name]["recall"])
        row[f"val_predicted_{class_name}"] = int(per_class[class_name]["predicted"])
    row["val_d_mean"] = disagreement.get("mean")
    row["val_d_median"] = disagreement.get("median")
    row["val_d_q10"] = disagreement.get("q10")
    row["val_d_q25"] = disagreement.get("q25")
    row["val_d_q75"] = disagreement.get("q75")
    row["val_d_q90"] = disagreement.get("q90")
    row["val_d_outside_frac"] = disagreement.get("outside_bounds_frac")
    return row


def _selection_key(val_metrics: Mapping[str, Any], val_loss: float) -> tuple[float, float, float]:
    return (
        float(val_metrics["macro_f1"]),
        float(val_metrics["per_class"]["monilia"]["f1"]),
        -float(val_loss),
    )


def _is_better_selection(
    candidate: Sequence[float],
    best: Sequence[float] | None,
    eps: float = 1e-12,
) -> bool:
    if best is None:
        return True
    for left, right in zip(candidate, best):
        if left > right + eps:
            return True
        if left < right - eps:
            return False
    return False


@dataclass
class FitResult:
    history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int | None = None
    best_macro_f1: float | None = None
    best_selection: list[float] | None = None
    stopped_early: bool = False
    last_epoch: int = 0
    epochs_this_session: int = 0
    resumed_from_epoch: int = 0


def fit(
    *,
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: Criterion,
    device: str | torch.device,
    config: Mapping[str, Any],
    run_dir: str | Path,
    resume: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> FitResult:
    """Run (or resume) the epoch loop, persisting best.pt/last.pt/history.csv each epoch."""
    device = torch.device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    history_path = run_dir / "history.csv"
    log = log_fn or (lambda message: None)

    training_cfg = config["training"]
    max_epochs = int(training_cfg["epochs"])
    patience = int(training_cfg["early_stopping"]["patience"])
    min_delta = float(training_cfg["early_stopping"]["min_delta"])
    scaler = build_grad_scaler(device, bool(training_cfg["amp"]))

    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_selection: list[float] | None = None
    best_epoch: int | None = None
    best_macro_f1: float | None = None
    es_best = float("-inf")
    es_bad_epochs = 0

    if resume and last_path.exists():
        info = load_training_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device="cpu",
        )
        if info["canonical_config"] != canonical_json(config):
            raise RuntimeError(
                f"Cannot resume {last_path}: checkpoint config does not match current config"
            )
        start_epoch = int(info["epoch"])
        history = list(info["history"])
        best_selection = info["best_selection"]
        best_epoch = info["best_epoch"]
        best_macro_f1 = info["best_metric"] if best_epoch is not None else None
        extra = info.get("extra", {})
        es_best = float(extra.get("es_best", float("-inf")))
        es_bad_epochs = int(extra.get("es_bad", 0))
        restore_rng_state(info.get("rng_state"))
        generator_state = extra.get("loader_generator_state")
        loader_generator = getattr(train_loader, "generator", None)
        if generator_state is not None and loader_generator is not None:
            loader_generator.set_state(generator_state.to(torch.uint8).cpu())
        log(
            f"Resuming from {last_path.name}: completed epochs={start_epoch}, "
            f"best_epoch={best_epoch}, best_macro_f1={best_macro_f1}"
        )

    result = FitResult(
        history=history,
        best_epoch=best_epoch,
        best_macro_f1=best_macro_f1,
        best_selection=list(best_selection) if best_selection is not None else None,
        resumed_from_epoch=start_epoch,
        last_epoch=start_epoch,
    )
    if start_epoch >= max_epochs:
        log(f"Nothing to do: {start_epoch} epochs already completed (max_epochs={max_epochs})")
        return result

    for epoch in range(start_epoch + 1, max_epochs + 1):
        epoch_start = time.perf_counter()
        lr = float(optimizer.param_groups[0]["lr"])
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scaler, criterion, device, config
        )
        val_result = validate(model, val_loader, criterion, device, config)
        val_loss = float(val_result["loss"])
        if not math.isfinite(val_loss):
            raise NonFiniteLossError(f"Non-finite validation loss at epoch {epoch}: {val_loss}")
        scheduler.step(val_loss)

        val_metrics = val_result["metrics"]
        selection = list(_selection_key(val_metrics, val_loss))
        improved_best = _is_better_selection(selection, best_selection)
        if improved_best:
            best_selection = selection
            best_epoch = epoch
            best_macro_f1 = float(val_metrics["macro_f1"])

        if float(val_metrics["macro_f1"]) > es_best + min_delta:
            es_best = float(val_metrics["macro_f1"])
            es_bad_epochs = 0
        else:
            es_bad_epochs += 1

        epoch_seconds = time.perf_counter() - epoch_start
        row = _history_row(epoch, lr, train_metrics, val_result, epoch_seconds)
        history.append(row)
        result.history = history

        rng_state = capture_rng_state()
        loader_generator = getattr(train_loader, "generator", None)
        generator_state = (
            loader_generator.get_state().clone() if loader_generator is not None else None
        )
        extra = {
            "es_best": es_best,
            "es_bad": es_bad_epochs,
            "loader_generator_state": generator_state,
        }

        if improved_best:
            save_training_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_metric=float(best_macro_f1),
                history=list(history),
                config=config,
                rng_state=rng_state,
                best_selection=best_selection,
                best_epoch=best_epoch,
                extra=extra,
            )
        save_training_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_metric=float(best_macro_f1) if best_macro_f1 is not None else 0.0,
            history=list(history),
            config=config,
            rng_state=rng_state,
            best_selection=best_selection,
            best_epoch=best_epoch,
            extra=extra,
        )
        write_csv_atomic(history_path, pd.DataFrame(history))
        result.best_epoch = best_epoch
        result.best_macro_f1 = best_macro_f1
        result.best_selection = list(best_selection) if best_selection is not None else None
        result.last_epoch = epoch
        result.epochs_this_session += 1

        log(
            f"epoch {epoch:03d}/{max_epochs} lr={lr:.2e} "
            f"train_loss={train_metrics['loss']:.4f} train_f1={train_metrics['macro_f1']:.4f} "
            f"val_loss={val_loss:.4f} val_f1={val_metrics['macro_f1']:.4f} "
            f"monilia_f1={val_metrics['per_class']['monilia']['f1']:.4f} "
            f"best_epoch={best_epoch} es_bad={es_bad_epochs}/{patience} "
            f"({epoch_seconds:.1f}s)"
            + (" *best" if improved_best else "")
        )

        if es_bad_epochs >= patience:
            result.stopped_early = True
            log(f"Early stopping at epoch {epoch}: no val_macro_f1 improvement for {patience} epochs")
            break

    return result
