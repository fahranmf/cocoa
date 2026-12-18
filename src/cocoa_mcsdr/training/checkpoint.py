"""Atomic checkpoint IO and training-state helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch

from cocoa_mcsdr.config import canonical_json
from cocoa_mcsdr.utils.seed import capture_rng_state

CHECKPOINT_VERSION = 1


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a checkpoint payload atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint dict from disk with clear errors."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to load checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Checkpoint is not a dictionary: {path}")
    return payload


def save_training_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    epoch: int,
    best_metric: float,
    history: list[dict[str, Any]],
    config: Mapping[str, Any],
    rng_state: dict[str, Any] | None = None,
    best_selection: tuple[float, float, float] | list[float] | None = None,
    best_epoch: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Save full training state for resume and best-checkpoint inference."""
    payload: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "best_metric": float(best_metric),
        "best_selection": [float(v) for v in best_selection] if best_selection is not None else None,
        "best_epoch": int(best_epoch) if best_epoch is not None else None,
        "history": history,
        "rng_state": rng_state if rng_state is not None else capture_rng_state(),
        "extra": dict(extra) if extra is not None else {},
        "config": dict(config),
        "canonical_config": canonical_json(config),
    }
    save_checkpoint(path, payload)


def load_training_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    device: str | torch.device = "cpu",
    strict_model: bool = True,
) -> dict[str, Any]:
    """Load and validate a training checkpoint, optionally restoring states.

    Returns a normalized info dict (without raw tensors) containing epoch,
    config, best tracking fields, history, extra, and rng_state.
    """
    payload = load_checkpoint(path, map_location=device)
    if "checkpoint_version" not in payload or "model_state" not in payload or "epoch" not in payload:
        raise RuntimeError(f"Checkpoint is missing required training fields: {path}")
    if int(payload["checkpoint_version"]) != CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Unsupported checkpoint version {payload['checkpoint_version']} in {path}; "
            f"expected {CHECKPOINT_VERSION}"
        )
    if model is not None:
        try:
            model.load_state_dict(payload["model_state"], strict=strict_model)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Checkpoint model_state does not match model: {path}: {exc}") from exc
    if optimizer is not None and payload.get("optimizer_state") is not None:
        try:
            optimizer.load_state_dict(payload["optimizer_state"])
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to restore optimizer state from {path}: {exc}") from exc
    if scheduler is not None and payload.get("scheduler_state") is not None:
        try:
            scheduler.load_state_dict(payload["scheduler_state"])
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to restore scheduler state from {path}: {exc}") from exc

    return {
        "epoch": int(payload["epoch"]),
        "best_metric": float(payload.get("best_metric", 0.0)),
        "best_selection": list(payload["best_selection"]) if payload.get("best_selection") is not None else None,
        "best_epoch": int(payload["best_epoch"]) if payload.get("best_epoch") is not None else None,
        "history": list(payload.get("history", [])),
        "extra": dict(payload.get("extra", {})),
        "config": dict(payload.get("config", {})),
        "canonical_config": payload.get("canonical_config") or canonical_json(payload.get("config", {})),
        "rng_state": payload.get("rng_state"),
        "path": str(path),
    }
