"""Inference efficiency benchmarking for final runs."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from cocoa_mcsdr.models.mobilenetv2 import build_model_from_config
from cocoa_mcsdr.training.checkpoint import load_training_checkpoint
from cocoa_mcsdr.utils.io import write_json_atomic
from cocoa_mcsdr.utils.workspace import get_device


def _package_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    try:
        import torchvision

        versions["torchvision"] = torchvision.__version__
    except Exception:  # pragma: no cover - optional
        versions["torchvision"] = None
    return versions


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def benchmark_model(
    model: torch.nn.Module,
    device: str | torch.device = "cpu",
    batch_sizes: Sequence[int] = (1, 32),
    warmup: int = 20,
    iters: int = 100,
    input_size: int = 224,
    input_channels: int = 3,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure per-image inference latency and throughput for each batch size.

    Uses ``torch.inference_mode()`` with model.eval(), ``warmup`` unmeasured
    iterations, then ``iters`` measured iterations. CUDA synchronizes before
    and after each timed loop and records peak allocated memory.
    """
    device_obj = torch.device(device)
    model = model.to(device_obj)
    model.eval()
    warmup = int(warmup)
    iters = int(iters)
    if warmup < 0 or iters < 1:
        raise ValueError("warmup must be >= 0 and iters >= 1")

    if device_obj.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device_obj)

    batch_results: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        for batch_size in batch_sizes:
            batch_size = int(batch_size)
            if batch_size < 1:
                raise ValueError("batch sizes must be positive integers")
            dummy = torch.randn(
                batch_size,
                input_channels,
                int(input_size),
                int(input_size),
                device=device_obj,
            )
            for _ in range(warmup):
                _ = model(dummy)
            _sync(device_obj)
            per_iteration_seconds: list[float] = []
            start = time.perf_counter()
            for _ in range(iters):
                _sync(device_obj)
                iteration_start = time.perf_counter()
                _ = model(dummy)
                _sync(device_obj)
                per_iteration_seconds.append(time.perf_counter() - iteration_start)
            total_seconds = time.perf_counter() - start
            latency_ms_per_image = [
                (seconds / batch_size) * 1000.0 for seconds in per_iteration_seconds
            ]
            mean_ms = statistics.fmean(latency_ms_per_image)
            std_ms = statistics.pstdev(latency_ms_per_image) if len(latency_ms_per_image) > 1 else 0.0
            batch_results[str(batch_size)] = {
                "batch_size": batch_size,
                "latency_ms_per_image_mean": float(mean_ms),
                "latency_ms_per_image_std": float(std_ms),
                "throughput_images_per_sec": float(batch_size * iters / total_seconds)
                if total_seconds > 0
                else 0.0,
                "iterations": iters,
                "warmup": warmup,
            }
            del dummy

    params = int(sum(parameter.numel() for parameter in model.parameters()))
    checkpoint_bytes: int | None = None
    checkpoint_mb: float | None = None
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if path.exists():
            checkpoint_bytes = int(path.stat().st_size)
            checkpoint_mb = float(checkpoint_bytes) / (1024.0 * 1024.0)

    gpu_name: str | None = None
    peak_memory_mb: float | None = None
    if device_obj.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device_obj)
        peak_memory_mb = float(torch.cuda.max_memory_allocated(device_obj)) / (1024.0 * 1024.0)

    result: dict[str, Any] = {
        "device": str(device_obj),
        "gpu_name": gpu_name,
        "peak_memory_mb": peak_memory_mb,
        "params": params,
        "checkpoint_size_bytes": checkpoint_bytes,
        "checkpoint_size_mb": checkpoint_mb,
        "input_size": int(input_size),
        "input_channels": int(input_channels),
        "warmup": warmup,
        "iters": iters,
        "batch_results": batch_results,
        "environment": _package_versions(),
    }
    if "32" in batch_results:
        result["throughput_batch32_images_per_sec"] = batch_results["32"]["throughput_images_per_sec"]
    else:
        result["throughput_batch32_images_per_sec"] = None
    return result


def benchmark_run(
    run: Any,
    device: str | torch.device | None = None,
    input_size: int | None = None,
    batch_sizes: Sequence[int] = (1, 32),
    warmup: int = 20,
    iters: int = 100,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Benchmark one run from its best checkpoint and save ``efficiency.json``."""
    config = dict(run.config)
    if not config:
        raise RuntimeError(f"Run '{run.run_id}' has no config")
    device_obj = torch.device(device) if device is not None else get_device()
    model = build_model_from_config(config, init_seed=int(run.seed), pretrained=False)
    checkpoint_info = load_training_checkpoint(run.best_checkpoint_path, model=model, device="cpu")
    resolved_size = int(input_size) if input_size is not None else int(config["data"]["image_size"])
    payload = benchmark_model(
        model,
        device=device_obj,
        batch_sizes=batch_sizes,
        warmup=warmup,
        iters=iters,
        input_size=resolved_size,
        checkpoint_path=run.best_checkpoint_path,
    )
    payload.update(
        {
            "run_id": run.run_id,
            "experiment": run.experiment,
            "seed": int(run.seed),
            "variant": str(config["model"]["variant"]),
            "best_epoch": checkpoint_info.get("best_epoch"),
        }
    )
    write_json_atomic(run.efficiency_path, payload)
    return payload
