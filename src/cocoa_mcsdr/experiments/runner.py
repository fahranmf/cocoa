"""Experiment runners: single runs, sweeps, bounds tuning, and selection helpers."""

from __future__ import annotations

import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from cocoa_mcsdr.config import (
    ConfigError,
    expand_grid,
    load_final_config,
    load_sweep_config,
    set_dotted,
    validate_config,
)
from cocoa_mcsdr.data.dataset import build_dataloaders
from cocoa_mcsdr.evaluation.evaluator import (
    evaluate_loader,
    final_evaluate,
    predictions_frame,
)
from cocoa_mcsdr.experiments.registry import (
    RunContext,
    RunRegistry,
    compute_run_fingerprint,
    make_run_id,
    utc_now,
)
from cocoa_mcsdr.models.mobilenetv2 import build_model_from_config
from cocoa_mcsdr.training.checkpoint import load_training_checkpoint
from cocoa_mcsdr.training.engine import (
    build_criterion,
    build_optimizer,
    build_scheduler,
    class_counts_from_frame,
    fit,
)
from cocoa_mcsdr.utils.io import (
    manifest_checksums,
    read_json,
    write_csv_atomic,
    write_json_atomic,
)
from cocoa_mcsdr.utils.seed import configure_determinism, set_seed
from cocoa_mcsdr.utils.workspace import (
    environment_info,
    get_device,
    resolve_artifact_path,
    resolve_manifest_dir,
    resolve_raw_root,
    resolve_workspace,
)

REQUIRED_MANIFESTS = ("train.csv", "val.csv", "test.csv")


def require_manifests(manifest_dir: str | Path) -> dict[str, str]:
    """Ensure train/val/test manifests exist and return their checksums."""
    manifest_dir = Path(manifest_dir)
    missing = [name for name in REQUIRED_MANIFESTS if not (manifest_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing split manifest(s) {missing} in {manifest_dir}. "
            "Run the audit and split pipeline first: "
            "`python -m cocoa_mcsdr audit --config configs/data.yaml` then "
            "`python -m cocoa_mcsdr split --config configs/data.yaml`."
        )
    return manifest_checksums(manifest_dir)


def _make_run_logger(log_path: Path, echo: bool = True):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        if echo:
            print(f"  {line}")

    return log


def _existing_run_status(
    registry: RunRegistry,
    config: Mapping[str, Any],
    seed: int,
    checksums: Mapping[str, str],
) -> tuple[str, dict[str, Any] | None]:
    fingerprint = compute_run_fingerprint(config, checksums, registry.code_hash, seed)
    run_id = make_run_id(str(config["experiment"]["id"]), seed, fingerprint)
    status_path = registry.runs_dir / run_id / "status.json"
    status = read_json(status_path) if status_path.exists() else None
    return run_id, status


def run_single(
    config: Mapping[str, Any],
    seed: int,
    final: bool = False,
    *,
    workspace: str | Path | None = None,
    repo_root: str | Path | None = None,
    raw_root: str | Path | None = None,
    retry: bool = False,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> RunContext:
    """Train (or resume/skip) one experiment run and persist all artifacts.

    - ``final=False`` never builds or reads the test loader.
    - Completed runs are skipped. Completed final runs without test evaluation
      are evaluated once (test lock).
    - ``failed`` runs are skipped unless ``retry=True``.
    - ``running`` runs resume from ``last.pt``.
    """
    config = dict(config)
    validate_config(config, require_experiment=True)
    if not isinstance(final, bool):
        raise TypeError("final must be a boolean")

    workspace_path = resolve_workspace(workspace)
    code_root = Path(repo_root) if repo_root is not None else None
    registry = RunRegistry(workspace_path, code_root=code_root)
    manifest_dir = resolve_manifest_dir(config, workspace_path)
    checksums = require_manifests(manifest_dir)
    experiment_id = str(config["experiment"]["id"])
    context = registry.create_or_load(
        experiment_id, config, int(seed), checksums, final=final
    )
    context.read_status()
    run_log = _make_run_logger(context.log_path, echo=verbose)

    # --- Skip / evaluation-only paths -------------------------------------
    if context.is_completed:
        if not final:
            run_log(f"Skip completed run {context.run_id}")
            return context
        if context.is_final and context.was_test_evaluated:
            run_log(f"Skip completed final run {context.run_id} (test already evaluated)")
            return context
        if context.is_final and not context.was_test_evaluated:
            run_log(f"Run {context.run_id} is completed and final; running locked test evaluation")
            try:
                final_evaluate(
                    context,
                    config=context.config,
                    workspace=workspace_path,
                    raw_root=raw_root,
                    repo_root=repo_root,
                    device=device,
                )
            except Exception as exc:  # noqa: BLE001
                run_log(f"Final test evaluation failed: {type(exc).__name__}: {exc}")
                raise
            context.read_status()
            run_log(
                f"Test evaluation complete for {context.run_id}: "
                f"test_macro_f1={read_json(context.metrics_test_path)['metrics']['macro_f1']:.4f}"
            )
            return context

    if context.read_status().get("status") == "failed" and not retry:
        run_log(
            f"Skip failed run {context.run_id} (status=failed). "
            "Inspect error, fix the cause, then rerun with retry=True."
        )
        return context

    # --- Training ----------------------------------------------------------
    device_obj = torch.device(device) if device is not None else get_device()
    run_log(
        f"Starting run {context.run_id} | experiment={experiment_id} seed={int(seed)} "
        f"final={final} device={device_obj} retry={retry}"
    )
    set_seed(int(seed))
    configure_determinism()
    context.mark_running()
    context.update_status(
        environment=environment_info(),
        device=str(device_obj),
        resumed=bool(context.last_checkpoint_path.exists()),
    )

    try:
        raw = Path(raw_root) if raw_root is not None else resolve_raw_root(config, repo_root=repo_root)
        class_names = list(config["project"]["class_names"])
        data_cfg = config["data"]
        training_cfg = config["training"]
        train_manifest = manifest_dir / "train.csv"
        val_manifest = manifest_dir / "val.csv"

        train_loader, val_loader = build_dataloaders(
            train_manifest,
            val_manifest,
            raw,
            batch_size=int(training_cfg["batch_size"]),
            num_workers=int(data_cfg["num_workers"]),
            seed=int(seed),
            image_size=int(data_cfg["image_size"]),
            class_names=class_names,
            limit_train=training_cfg.get("limit_train"),
            limit_val=training_cfg.get("limit_val"),
        )

        model = build_model_from_config(config, init_seed=int(seed))
        model.to(device_obj)
        class_counts = class_counts_from_frame(
            train_loader.dataset.frame, num_classes=len(class_names)
        )
        criterion = build_criterion(config, class_counts, device=device_obj)
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)

        fit_result = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device_obj,
            config=config,
            run_dir=context.run_dir,
            resume=True,
            log_fn=run_log,
        )
        if not context.best_checkpoint_path.exists():
            raise RuntimeError(f"best.pt was not produced for run {context.run_id}")
        checkpoint_info = load_training_checkpoint(
            context.best_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device="cpu",
        )
        model.to(device_obj)

        variant = str(config["model"]["variant"])
        mcsdr_cfg = config["loss"]["mcsdr"]
        evaluation = evaluate_loader(
            model,
            val_loader,
            device_obj,
            class_names=class_names,
            criterion=criterion,
            compute_disagreement=(variant == "cbam"),
            delta_min=float(mcsdr_cfg["delta_min"]),
            delta_max=float(mcsdr_cfg["delta_max"]),
        )
        val_manifest_frame = pd.read_csv(val_manifest)
        val_frame = predictions_frame(evaluation, val_manifest_frame, class_names)
        write_csv_atomic(context.predictions_val_path, val_frame)

        val_metrics_payload = {
            "run_id": context.run_id,
            "experiment": experiment_id,
            "seed": int(seed),
            "split": "val",
            "evaluated_at": utc_now(),
            "checkpoint": "best.pt",
            "checkpoint_epoch": checkpoint_info.get("epoch"),
            "best_epoch": checkpoint_info.get("best_epoch"),
            "best_selection": checkpoint_info.get("best_selection"),
            "class_names": class_names,
            "metrics": evaluation["metrics"],
            "loss": evaluation["loss"],
            "disagreement": evaluation["disagreement_summary"],
            "train_class_counts": class_counts,
            "epochs_completed": fit_result.last_epoch,
            "stopped_early": fit_result.stopped_early,
            "mcsdr_enabled": bool(mcsdr_cfg["enabled"]),
        }
        write_json_atomic(context.metrics_val_path, val_metrics_payload)

        if evaluation["disagreements"] is not None:
            disagreement_payload = {
                "run_id": context.run_id,
                "experiment": experiment_id,
                "seed": int(seed),
                "split": "val",
                "variant": variant,
                "delta_min": float(mcsdr_cfg["delta_min"]),
                "delta_max": float(mcsdr_cfg["delta_max"]),
                "summary": evaluation["disagreement_summary"],
                "sample_ids": list(evaluation["sample_ids"]),
                "values": [float(value) for value in evaluation["disagreements"]],
            }
            write_json_atomic(context.disagreement_val_path, disagreement_payload)

        context.update_status(
            epochs_completed=fit_result.last_epoch,
            best_epoch=checkpoint_info.get("best_epoch"),
            best_val_macro_f1=float(evaluation["metrics"]["macro_f1"]),
            history_path=str(context.history_path),
        )
        context.mark_completed()
    except Exception as exc:  # noqa: BLE001
        message = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
            message += (
                " | CUDA OOM: reduce training.batch_size (or image_size) in the config; "
                "batch size is never changed automatically."
            )
        context.mark_failed(message)
        run_log(f"Run failed: {message}")
        with context.log_path.open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc() + "\n")
        raise

    validation = read_json(context.metrics_val_path)
    run_log(
        f"Run completed: {context.run_id} | epochs={fit_result.last_epoch} "
        f"(this session={fit_result.epochs_this_session}, stopped_early={fit_result.stopped_early}) "
        f"| best_epoch={checkpoint_info.get('best_epoch')} "
        f"| val_macro_f1={validation['metrics']['macro_f1']:.4f} "
        f"| val_monilia_f1={validation['metrics']['per_class']['monilia']['f1']:.4f} "
        f"| val_loss={validation['loss']:.4f}"
    )

    if final:
        try:
            payload = final_evaluate(
                context,
                config=context.config,
                workspace=workspace_path,
                raw_root=raw_root,
                repo_root=repo_root,
                device=device_obj,
            )
        except Exception as exc:  # noqa: BLE001
            run_log(f"Final test evaluation failed: {type(exc).__name__}: {exc}")
            raise
        context.read_status()
        run_log(
            f"Final test evaluation complete: test_macro_f1="
            f"{payload['metrics']['macro_f1']:.4f} "
            f"test_monilia_f1={payload['metrics']['per_class']['monilia']['f1']:.4f}"
        )
    return context


def _run_record_base(
    config: Mapping[str, Any],
    run_id: str,
    seed: int,
    status: dict[str, Any] | None,
    note: str = "",
    error: str | None = None,
) -> dict[str, Any]:
    mcsdr = config["loss"]["mcsdr"]
    return {
        "run_id": run_id,
        "experiment": str(config["experiment"]["id"]),
        "name": str(config["experiment"]["name"]),
        "seed": int(seed),
        "variant": str(config["model"]["variant"]),
        "ce_weighting": str(config["loss"]["ce_weighting"]),
        "mcsdr_enabled": bool(mcsdr["enabled"]),
        "mcsdr_weighting": str(mcsdr["weighting"]),
        "alpha": float(mcsdr["alpha"]),
        "lambda": float(mcsdr["lambda"]),
        "delta_min": float(mcsdr["delta_min"]),
        "delta_max": float(mcsdr["delta_max"]),
        "status": status.get("status") if status else "pending",
        "error": error if error is not None else (status.get("error") if status else None),
        "note": note,
    }


def run_sweep(
    sweep: str | Path | Mapping[str, Any],
    max_runs: int | None = None,
    *,
    workspace: str | Path | None = None,
    repo_root: str | Path | None = None,
    raw_root: str | Path | None = None,
    retry: bool = False,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Expand and run a grid sweep (tuning only; never final, never touches test)."""
    if max_runs is not None and int(max_runs) < 0:
        raise ValueError("max_runs must be non-negative or None")
    sweep_cfg = (
        load_sweep_config(sweep, repo_root=repo_root)
        if isinstance(sweep, (str, Path))
        else dict(sweep)
    )
    if sweep_cfg.get("mode") != "grid":
        raise ConfigError(
            "run_sweep expects a grid sweep; use run_bounds_sweep for "
            "mode='bounds_from_validation_distribution'"
        )
    if sweep_cfg.get("final"):
        raise ConfigError("Sweep runs are tuning runs and must not be final (test lock)")
    base = sweep_cfg["base_config"]
    grid = sweep_cfg["grid"]
    seeds = [int(seed) for seed in sweep_cfg["seeds"]]
    combos = expand_grid(base, grid)

    workspace_path = resolve_workspace(workspace)
    registry = RunRegistry(workspace_path, code_root=repo_root)
    manifest_dir = resolve_manifest_dir(base, workspace_path)
    checksums = require_manifests(manifest_dir)

    records: list[dict[str, Any]] = []
    attempted = 0
    limit = None if max_runs is None else int(max_runs)

    for config, _overrides in combos:
        for seed in seeds:
            if limit is not None and attempted >= limit:
                return pd.DataFrame(records)
            run_id, existing = _existing_run_status(registry, config, seed, checksums)
            if existing is not None and existing.get("status") == "completed":
                records.append(
                    _run_record_base(config, run_id, seed, existing, note="skipped_completed")
                )
                continue
            if existing is not None and existing.get("status") == "failed" and not retry:
                records.append(
                    _run_record_base(config, run_id, seed, existing, note="skipped_failed")
                )
                continue
            attempted += 1
            try:
                context = run_single(
                    config,
                    seed,
                    final=False,
                    workspace=workspace_path,
                    repo_root=repo_root,
                    raw_root=raw_root,
                    retry=retry,
                    device=device,
                    verbose=verbose,
                )
                status = context.read_status()
                records.append(_run_record_base(config, run_id, seed, status, note="executed"))
            except Exception as exc:  # noqa: BLE001 - sweep continues after a failed run
                status = None
                status_path = registry.runs_dir / run_id / "status.json"
                if status_path.exists():
                    status = read_json(status_path)
                records.append(
                    _run_record_base(
                        config,
                        run_id,
                        seed,
                        status,
                        note="failed_this_session",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                if verbose:
                    print(f"  sweep: run {run_id} failed, continuing ({type(exc).__name__}: {exc})")
    return pd.DataFrame(records)


def run_final_seeds(
    configs: str | Path | Sequence[Mapping[str, Any]],
    seeds: Sequence[int] | None = None,
    final: bool = True,
    *,
    workspace: str | Path | None = None,
    repo_root: str | Path | None = None,
    raw_root: str | Path | None = None,
    retry: bool = False,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run each base config across the given seeds (optionally marked final)."""
    if isinstance(configs, (str, Path)):
        final_cfg = load_final_config(configs, repo_root=repo_root)
        resolved_configs = list(final_cfg["configs"])
        resolved_seeds = [int(seed) for seed in final_cfg["seeds"]]
        final = bool(final_cfg["final"])
    else:
        if seeds is None:
            raise ValueError("seeds are required when passing config mappings")
        resolved_configs = [dict(config) for config in configs]
        resolved_seeds = [int(seed) for seed in seeds]

    records: list[dict[str, Any]] = []
    for config in resolved_configs:
        validate_config(config, require_experiment=True)
        for seed in resolved_seeds:
            try:
                context = run_single(
                    config,
                    seed,
                    final=final,
                    workspace=workspace,
                    repo_root=repo_root,
                    raw_root=raw_root,
                    retry=retry,
                    device=device,
                    verbose=verbose,
                )
                status = context.read_status()
                val_f1 = None
                if context.metrics_val_path.exists():
                    val_f1 = read_json(context.metrics_val_path)["metrics"]["macro_f1"]
                test_f1 = None
                if context.metrics_test_path.exists():
                    test_f1 = read_json(context.metrics_test_path)["metrics"]["macro_f1"]
                records.append(
                    {
                        "run_id": context.run_id,
                        "experiment": context.experiment,
                        "seed": int(seed),
                        "status": status.get("status"),
                        "final": bool(status.get("final")),
                        "test_evaluated": bool(status.get("test_evaluated")),
                        "val_macro_f1": val_f1,
                        "test_macro_f1": test_f1,
                        "error": status.get("error"),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - record failure and continue
                records.append(
                    {
                        "run_id": None,
                        "experiment": str(config["experiment"]["id"]),
                        "seed": int(seed),
                        "status": "failed",
                        "final": bool(final),
                        "test_evaluated": False,
                        "val_macro_f1": None,
                        "test_macro_f1": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if verbose:
                    print(
                        f"  final seeds: {config['experiment']['id']} seed={seed} failed "
                        f"({type(exc).__name__}: {exc})"
                    )
    return pd.DataFrame(records)


def expand_bounds_candidates(
    values: Sequence[float],
    default_bounds: Sequence[float] = (0.05, 0.25),
    quantile_pairs: Sequence[Sequence[float]] = ((0.25, 0.75), (0.10, 0.90)),
) -> list[dict[str, Any]]:
    """Build unique valid bounds candidates from validation D values."""
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError("Cannot build bounds candidates from empty disagreement values")

    candidates: list[dict[str, Any]] = []
    seen: set[tuple[float, float]] = set()

    def add_candidate(delta_min: float, delta_max: float, source: str, q_low: float | None = None, q_high: float | None = None) -> None:
        delta_min = float(delta_min)
        delta_max = float(delta_max)
        if not (0.0 <= delta_min < delta_max <= 1.0):
            return
        key = (round(delta_min, 6), round(delta_max, 6))
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "delta_min": delta_min,
                "delta_max": delta_max,
                "bounds_source": source,
                "q_low": q_low,
                "q_high": q_high,
            }
        )

    add_candidate(float(default_bounds[0]), float(default_bounds[1]), "default", 0.0, 1.0)
    for pair in quantile_pairs:
        q_low, q_high = float(pair[0]), float(pair[1])
        low_value, high_value = np.quantile(array, [q_low, q_high])
        add_candidate(
            float(low_value),
            float(high_value),
            f"q{q_low:.2f}-q{q_high:.2f}",
            q_low,
            q_high,
        )
    return candidates


def _find_reference_run(
    registry: RunRegistry,
    experiment: str,
    seed: int,
    require_final: bool = False,
) -> RunContext:
    candidates: list[RunContext] = []
    for context in registry.list_runs():
        status = context.status
        if status.get("status") != "completed":
            continue
        if status.get("experiment") != experiment:
            continue
        if int(status.get("seed", -1)) != int(seed):
            continue
        if require_final and not status.get("final", False):
            continue
        candidates.append(context)
    if not candidates:
        raise FileNotFoundError(
            f"No completed run found for experiment={experiment} seed={seed} in {registry.runs_dir}"
        )
    candidates.sort(key=lambda ctx: str(ctx.status.get("finished_at") or ""))
    return candidates[-1]


def run_bounds_sweep(
    sweep: str | Path | Mapping[str, Any],
    alpha: float,
    lambda_: float,
    *,
    reference_run_id: str | None = None,
    reference_experiment: str = "E2",
    max_runs: int | None = None,
    workspace: str | Path | None = None,
    repo_root: str | Path | None = None,
    raw_root: str | Path | None = None,
    retry: bool = False,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Stage B bounds tuning driven by an E2 validation disagreement distribution.

    Candidates are the default bounds plus quantile candidates from the
    completed reference run's ``disagreement_val.json``. Configs that already
    completed (e.g. the default-bound config from stage A) are skipped.
    """
    if max_runs is not None and int(max_runs) < 0:
        raise ValueError("max_runs must be non-negative or None")
    sweep_cfg = (
        load_sweep_config(sweep, repo_root=repo_root)
        if isinstance(sweep, (str, Path))
        else dict(sweep)
    )
    if sweep_cfg.get("mode") != "bounds_from_validation_distribution":
        raise ConfigError(
            "run_bounds_sweep expects mode='bounds_from_validation_distribution'"
        )
    if sweep_cfg.get("final"):
        raise ConfigError("Sweep runs are tuning runs and must not be final (test lock)")

    workspace_path = resolve_workspace(workspace)
    registry = RunRegistry(workspace_path, code_root=repo_root)
    seeds = [int(seed) for seed in sweep_cfg["seeds"]]
    reference_seed = seeds[0]

    if reference_run_id is not None:
        reference = registry.load(reference_run_id)
        if not reference.read_status().get("status") == "completed":
            raise RuntimeError(f"Reference run {reference_run_id} is not completed")
    else:
        reference = _find_reference_run(registry, reference_experiment, reference_seed)
    disagreement_path = reference.disagreement_val_path
    if not disagreement_path.exists():
        raise FileNotFoundError(
            f"Reference run {reference.run_id} has no disagreement_val.json ({disagreement_path}). "
            "The reference run must be a CBAM variant."
        )
    reference_payload = read_json(disagreement_path)
    values = reference_payload.get("values", [])
    candidates = expand_bounds_candidates(
        values,
        default_bounds=sweep_cfg["default_bounds"],
        quantile_pairs=sweep_cfg["quantile_pairs"],
    )

    base = sweep_cfg["base_config"]
    manifest_dir = resolve_manifest_dir(base, workspace_path)
    checksums = require_manifests(manifest_dir)
    records: list[dict[str, Any]] = []
    attempted = 0
    limit = None if max_runs is None else int(max_runs)

    for candidate in candidates:
        config = set_dotted(base, "loss.mcsdr.alpha", float(alpha))
        config = set_dotted(config, "loss.mcsdr.lambda", float(lambda_))
        config = set_dotted(config, "loss.mcsdr.delta_min", candidate["delta_min"])
        config = set_dotted(config, "loss.mcsdr.delta_max", candidate["delta_max"])
        validate_config(config, require_experiment=True)
        for seed in seeds:
            if limit is not None and attempted >= limit:
                return pd.DataFrame(records)
            run_id, existing = _existing_run_status(registry, config, seed, checksums)
            record_base = _run_record_base(config, run_id, seed, existing)
            record_base.update(
                {
                    "bounds_source": candidate["bounds_source"],
                    "q_low": candidate["q_low"],
                    "q_high": candidate["q_high"],
                    "reference_run_id": reference.run_id,
                }
            )
            if existing is not None and existing.get("status") == "completed":
                record_base["note"] = "skipped_completed"
                records.append(record_base)
                continue
            if existing is not None and existing.get("status") == "failed" and not retry:
                record_base["note"] = "skipped_failed"
                records.append(record_base)
                continue
            attempted += 1
            try:
                context = run_single(
                    config,
                    seed,
                    final=False,
                    workspace=workspace_path,
                    repo_root=repo_root,
                    raw_root=raw_root,
                    retry=retry,
                    device=device,
                    verbose=verbose,
                )
                status = context.read_status()
                record_base.update(
                    {"status": status.get("status"), "error": status.get("error"), "note": "executed"}
                )
            except Exception as exc:  # noqa: BLE001
                status_path = registry.runs_dir / run_id / "status.json"
                status = read_json(status_path) if status_path.exists() else None
                record_base.update(
                    {
                        "status": status.get("status") if status else "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "note": "failed_this_session",
                    }
                )
            records.append(record_base)
    return pd.DataFrame(records)


def rank_tuning_runs(
    run_ids: Sequence[str],
    workspace: str | Path | None = None,
) -> pd.DataFrame:
    """Rank validation-only tuning runs by macro F1, Monilia F1, then val loss."""
    workspace_path = resolve_workspace(workspace)
    registry = RunRegistry(workspace_path)
    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        context = registry.load(run_id)
        if not context.metrics_val_path.exists():
            raise FileNotFoundError(
                f"Validation metrics for run '{run_id}' not found: {context.metrics_val_path}"
            )
        payload = read_json(context.metrics_val_path)
        config = context.config
        mcsdr = config["loss"]["mcsdr"]
        per_class = payload["metrics"]["per_class"]
        rows.append(
            {
                "run_id": run_id,
                "experiment": context.experiment,
                "seed": int(context.seed),
                "alpha": float(mcsdr["alpha"]),
                "lambda": float(mcsdr["lambda"]),
                "delta_min": float(mcsdr["delta_min"]),
                "delta_max": float(mcsdr["delta_max"]),
                "ce_weighting": str(config["loss"]["ce_weighting"]),
                "mcsdr_weighting": str(mcsdr["weighting"]),
                "val_macro_f1": float(payload["metrics"]["macro_f1"]),
                "val_monilia_f1": float(per_class["monilia"]["f1"]),
                "val_loss": float(payload["loss"]) if payload.get("loss") is not None else float("inf"),
                "val_accuracy": float(payload["metrics"]["accuracy"]),
                "finished_at": context.status.get("finished_at"),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values(
        by=["val_macro_f1", "val_monilia_f1", "val_loss"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame


def materialize_selected_config(
    run_id: str,
    output_path: str | Path | None = None,
    workspace: str | Path | None = None,
    filename: str = "e3_selected.json",
) -> Path:
    """Write the resolved config of the selected run as canonical JSON."""
    workspace_path = resolve_workspace(workspace)
    registry = RunRegistry(workspace_path)
    context = registry.load(run_id)
    if not context.config:
        raise FileNotFoundError(f"Run '{run_id}' has no config.json in {context.run_dir}")
    validate_config(context.config, require_experiment=True)
    if output_path is None:
        target = resolve_artifact_path(workspace_path, f"configs/{filename}")
    else:
        target = Path(output_path)
    write_json_atomic(target, context.config)
    return target
