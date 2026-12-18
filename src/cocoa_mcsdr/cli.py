"""Command-line interface for the cocoa MCSDR research pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from cocoa_mcsdr.config import (
    ConfigError,
    canonical_json,
    config_hash,
    default_repo_root,
    expand_grid,
    load_config,
    load_experiment_config,
    load_final_config,
    load_sweep_config,
    load_yaml,
    set_dotted,
    validate_config,
)
from cocoa_mcsdr.data.audit import (
    audit_dataset,
    phash_sensitivity,
    run_audit_pipeline,
    summarize_audit,
)
from cocoa_mcsdr.data.split import SplitError, run_split_pipeline
from cocoa_mcsdr.evaluation.evaluator import final_evaluate
from cocoa_mcsdr.experiments.aggregate import aggregate_runs, write_aggregate_reports
from cocoa_mcsdr.experiments.registry import RunRegistry
from cocoa_mcsdr.experiments.runner import (
    run_bounds_sweep,
    run_single,
    run_sweep,
)
from cocoa_mcsdr.utils.io import read_json
from cocoa_mcsdr.utils.workspace import (
    resolve_artifact_path,
    resolve_code_root,
    resolve_data_root,
    resolve_raw_root,
    resolve_workspace,
)


def _resolve_config_file(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    alternative = (default_repo_root() / candidate).resolve()
    if alternative.exists():
        return alternative
    raise ConfigError(f"Config file not found: {path}")


def _raw_override(args: argparse.Namespace) -> Path | None:
    data_root = getattr(args, "data_root", None)
    if not data_root:
        return None
    return resolve_data_root(data_root, repo_root=resolve_code_root())


def _cmd_audit(args: argparse.Namespace) -> int:
    config = load_config(args.config, require_experiment=False)
    workspace = resolve_workspace(args.workspace)
    code_root = resolve_code_root()
    raw_root = (
        _raw_override(args)
        if getattr(args, "data_root", None)
        else resolve_raw_root(config, repo_root=code_root)
    )
    data_cfg = config["data"]
    threshold = int(data_cfg["phash_threshold"])
    class_names = list(config["project"]["class_names"])

    if args.dry_run:
        audit_df = audit_dataset(raw_root, class_names=class_names)
        sensitivity = phash_sensitivity(audit_df, (0, 2, 4, 6, 8))
        summary = summarize_audit(audit_df, threshold=threshold, sensitivity=sensitivity)
        print("DRY RUN audit (no artifacts written)")
        print(f"  raw_root: {raw_root}")
        print(f"  total_files: {summary['total_files']} readable={summary['readable']} unreadable={summary['unreadable']}")
        print(f"  per_class: {summary['per_class']}")
        print(f"  per_source: {summary['per_source']}")
        print(f"  sha_duplicate_excess: {summary['sha_duplicate_excess']} conflicts={summary['sha_conflict_groups']}")
        print(
            f"  phash(th={threshold}): clusters={summary['phash_clusters']} "
            f"duplicate_excess={summary['phash_duplicate_excess']} conflicts={summary['phash_conflict_groups']}"
        )
        print(f"  phash_sensitivity: {json.dumps(summary['phash_sensitivity'], sort_keys=True)}")
        return 0

    summary = run_audit_pipeline(config, workspace, raw_root=raw_root)
    manifest_dir = resolve_artifact_path(workspace, data_cfg["manifest_dir"])
    cleaning = summary["cleaning"]
    grouping = summary["grouping"]
    print("Audit + dedupe + grouping selesai")
    print(f"  raw_root: {raw_root}")
    print(f"  total_files: {summary['total_files']} readable={summary['readable']} unreadable={summary['unreadable']}")
    print(f"  per_class_before: {cleaning['before_per_class']}")
    print(f"  clean_total: {cleaning['clean_total']}")
    print(f"  clean_per_class: {cleaning['clean_per_class']}")
    print(f"  excluded_total: {cleaning['excluded_total']}")
    print(f"  excluded_by_reason: {cleaning['excluded_by_reason']}")
    print(
        f"  sha_duplicate_excess: {summary['sha_duplicate_excess']} "
        f"conflicts={summary['sha_conflict_groups']}"
    )
    print(
        f"  phash(th={threshold}): clusters={summary['phash_clusters']} "
        f"duplicate_excess={summary['phash_duplicate_excess']} "
        f"conflicts={summary['phash_conflict_groups']}"
    )
    print(
        f"  groups: {grouping['group_count']} singletons={grouping['singleton_groups']} "
        f"largest={grouping['largest_group_size']} multi_class={grouping['multi_class_group_count']}"
    )
    print(f"  manifest_dir: {manifest_dir}")
    for name in ("audit_summary.json", "audit_samples.csv", "clean_manifest.csv", "excluded.csv"):
        print(f"  wrote: {manifest_dir / name}")
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    config = load_config(args.config, require_experiment=False)
    workspace = resolve_workspace(args.workspace)
    summary = run_split_pipeline(config, workspace)
    manifest_dir = resolve_artifact_path(workspace, config["data"]["manifest_dir"])
    print("Split selesai dan lolos validasi")
    print(f"  total: {summary['total']} split_counts: {summary['split_counts']}")
    print(f"  split_percentages: {json.dumps(summary['split_percentages'], sort_keys=True)}")
    print(f"  total_deviation_pp: {json.dumps(summary['total_deviation_pp'], sort_keys=True)}")
    print(f"  group_counts: {summary['group_counts']}")
    print(f"  per_class_counts: {json.dumps(summary['per_class_counts'], sort_keys=True)}")
    print(f"  per_class_deviation_pp: {json.dumps(summary['per_class_deviation_pp'], sort_keys=True)}")
    print(f"  manifest_dir: {manifest_dir}")
    print(f"  wrote: {manifest_dir / 'split_summary.json'}")
    return 0


def _cmd_config_check(args: argparse.Namespace) -> int:
    resolved = _resolve_config_file(args.config)
    raw = load_yaml(resolved)
    if "base_configs" in raw:
        final_cfg = load_final_config(resolved)
        print(
            f"OK final config: {resolved} | configs={len(final_cfg['configs'])} "
            f"seeds={final_cfg['seeds']} final={final_cfg['final']}"
        )
        return 0
    if "grid" in raw or "mode" in raw:
        sweep_cfg = load_sweep_config(resolved)
        if sweep_cfg["mode"] == "grid":
            combos = expand_grid(sweep_cfg["base_config"], sweep_cfg["grid"])
            print(
                f"OK sweep config: {resolved} | runs={len(combos) * len(sweep_cfg['seeds'])} "
                f"seeds={sweep_cfg['seeds']} final=False"
            )
        else:
            print(
                f"OK bounds sweep config: {resolved} | mode={sweep_cfg['mode']} "
                f"seeds={sweep_cfg['seeds']} default_bounds={sweep_cfg['default_bounds']} "
                f"quantile_pairs={sweep_cfg['quantile_pairs']} final=False"
            )
        return 0
    if resolved.name in {"base.yaml", "data.yaml"}:
        config = load_config(resolved, require_experiment=False)
        print(f"OK data config: {resolved} | hash={config_hash(config)[:12]}")
        return 0
    config = load_experiment_config(resolved)
    experiment = config["experiment"]
    print(
        f"OK experiment config: {experiment['id']} ({experiment['name']}) | "
        f"variant={config['model']['variant']} ce_weighting={config['loss']['ce_weighting']} "
        f"mcsdr={config['loss']['mcsdr']['enabled']}/{config['loss']['mcsdr']['weighting']} | "
        f"hash={config_hash(config)[:12]}"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    config = load_experiment_config(args.config)
    override_keys: list[str] = []
    if args.max_epochs is not None:
        if int(args.max_epochs) < 1:
            raise ConfigError("--max-epochs must be >= 1")
        config = set_dotted(config, "training.epochs", int(args.max_epochs))
        override_keys.append("training.epochs")
    if args.limit_train is not None:
        if int(args.limit_train) < 1:
            raise ConfigError("--limit-train must be >= 1")
        config = set_dotted(config, "training.limit_train", int(args.limit_train))
        override_keys.append("training.limit_train")
    if args.limit_val is not None:
        if int(args.limit_val) < 1:
            raise ConfigError("--limit-val must be >= 1")
        config = set_dotted(config, "training.limit_val", int(args.limit_val))
        override_keys.append("training.limit_val")
    if override_keys:
        if args.final:
            raise ConfigError(
                "Smoke-test overrides (--max-epochs/--limit-train/--limit-val) "
                "cannot be combined with --final"
            )
        validate_config(config, require_experiment=True)
        print(f"Smoke overrides applied: {', '.join(override_keys)} (recorded in run config)")

    seed = 42 if args.seed is None else int(args.seed)
    context = run_single(
        config,
        seed,
        final=bool(args.final),
        workspace=args.workspace,
        raw_root=_raw_override(args),
        retry=bool(args.retry),
        verbose=True,
    )
    status = context.read_status()
    print(f"run_id: {context.run_id}")
    print(f"status: {status.get('status')} final={status.get('final')} test_evaluated={status.get('test_evaluated')}")
    print(f"run_dir: {context.run_dir}")
    if context.metrics_val_path.exists():
        val = read_json(context.metrics_val_path)
        print(f"val_metrics: {context.metrics_val_path}")
        print(
            f"  val_macro_f1={val['metrics']['macro_f1']:.4f} "
            f"val_monilia_f1={val['metrics']['per_class']['monilia']['f1']:.4f} "
            f"val_loss={val['loss']:.4f}"
        )
    if context.metrics_test_path.exists():
        test = read_json(context.metrics_test_path)
        print(f"test_metrics: {context.metrics_test_path}")
        print(
            f"  test_macro_f1={test['metrics']['macro_f1']:.4f} "
            f"test_monilia_f1={test['metrics']['per_class']['monilia']['f1']:.4f}"
        )
    return 0 if status.get("status") == "completed" else 1


def _cmd_sweep(args: argparse.Namespace) -> int:
    sweep_cfg = load_sweep_config(args.config)
    if sweep_cfg["mode"] == "bounds_from_validation_distribution":
        if args.alpha is None or args.lam is None:
            raise ConfigError(
                "Bounds sweep requires --alpha and --lambda (selected from stage A tuning)"
            )
        frame = run_bounds_sweep(
            sweep_cfg,
            alpha=float(args.alpha),
            lambda_=float(args.lam),
            reference_run_id=args.reference_run_id,
            max_runs=args.max_runs,
            workspace=args.workspace,
            raw_root=_raw_override(args),
            retry=bool(args.retry),
            verbose=True,
        )
    else:
        frame = run_sweep(
            sweep_cfg,
            max_runs=args.max_runs,
            workspace=args.workspace,
            raw_root=_raw_override(args),
            retry=bool(args.retry),
            verbose=True,
        )
    if frame.empty:
        print("Sweep: no runs executed (max_runs=0 or nothing to do)")
        return 0
    print(frame.to_string(index=False))
    print(f"Sweep selesai: {len(frame)} baris tercatat")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    workspace = resolve_workspace(args.workspace)
    registry = RunRegistry(workspace)
    context = registry.load(args.run_id)
    previous_status = context.read_status()
    payload = final_evaluate(
        context,
        workspace=workspace,
        raw_root=_raw_override(args),
    )
    metrics = payload["metrics"]
    print(f"Test evaluation selesai untuk {args.run_id}")
    print(
        f"  accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"monilia_f1={metrics['per_class']['monilia']['f1']:.4f}"
    )
    print(f"  previous_test_evaluated={previous_status.get('test_evaluated')}")
    print(f"  wrote: {context.metrics_test_path}")
    print(f"  wrote: {context.predictions_test_path}")
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    workspace = resolve_workspace(args.workspace)
    result = aggregate_runs(args.run_ids, workspace=workspace, splits=tuple(args.splits))
    output_dir = resolve_artifact_path(workspace, args.output)
    paths = write_aggregate_reports(result, output_dir)
    print(result["summary"].to_string(index=False))
    print("Aggregate selesai")
    for key, path in paths.items():
        print(f"  {key}: {path}")
    return 0


def _cmd_list_runs(args: argparse.Namespace) -> int:
    workspace = resolve_workspace(args.workspace)
    registry = RunRegistry(workspace)
    rows: list[dict[str, Any]] = []
    for context in registry.list_runs():
        status = context.status
        val_f1 = None
        if context.metrics_val_path.exists():
            val_f1 = read_json(context.metrics_val_path)["metrics"]["macro_f1"]
        test_f1 = None
        if context.metrics_test_path.exists():
            test_f1 = read_json(context.metrics_test_path)["metrics"]["macro_f1"]
        rows.append(
            {
                "run_id": context.run_id,
                "experiment": context.experiment,
                "seed": context.seed,
                "status": status.get("status"),
                "final": bool(status.get("final")),
                "test_evaluated": bool(status.get("test_evaluated")),
                "val_macro_f1": val_f1,
                "test_macro_f1": test_f1,
            }
        )
    if not rows:
        print(f"No runs found in {registry.runs_dir}")
        return 0
    import pandas as pd

    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cocoa-mcsdr",
        description="Cocoa disease classification research pipeline (MobileNetV2 + CBAM + MCSDR)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="Audit raw images, deduplicate, and assign groups")
    audit.add_argument("--config", default="configs/data.yaml")
    audit.add_argument("--workspace", default=None)
    audit.add_argument("--data-root", default=None)
    audit.add_argument("--dry-run", action="store_true", help="Compute summaries without writing artifacts")
    audit.set_defaults(func=_cmd_audit)

    split = subparsers.add_parser("split", help="Build group-stratified train/val/test manifests")
    split.add_argument("--config", default="configs/data.yaml")
    split.add_argument("--workspace", default=None)
    split.set_defaults(func=_cmd_split)

    config_check = subparsers.add_parser("config-check", help="Validate a data/experiment/sweep/final config")
    config_check.add_argument("--config", required=True)
    config_check.add_argument("--dry-run", action="store_true", help="No-op; config-check never writes artifacts")
    config_check.set_defaults(func=_cmd_config_check)

    train = subparsers.add_parser("train", help="Train (or resume/skip) one experiment run")
    train.add_argument("--config", required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--final", action="store_true", help="Mark run final and evaluate test once after training")
    train.add_argument("--workspace", default=None)
    train.add_argument("--data-root", default=None)
    train.add_argument("--max-epochs", type=int, default=None, help="Smoke-test override only")
    train.add_argument("--limit-train", type=int, default=None, help="Smoke-test override only")
    train.add_argument("--limit-val", type=int, default=None, help="Smoke-test override only")
    train.add_argument("--retry", action="store_true", help="Retry a previously failed run")
    train.set_defaults(func=_cmd_train)

    sweep = subparsers.add_parser("sweep", help="Run a tuning sweep (grid or bounds) without touching test")
    sweep.add_argument("--config", required=True)
    sweep.add_argument("--max-runs", type=int, default=None)
    sweep.add_argument("--alpha", type=float, default=None, help="Stage B: selected alpha")
    sweep.add_argument("--lambda", dest="lam", type=float, default=None, help="Stage B: selected lambda")
    sweep.add_argument("--reference-run-id", default=None, help="Stage B: E2 reference run id")
    sweep.add_argument("--workspace", default=None)
    sweep.add_argument("--data-root", default=None)
    sweep.add_argument("--retry", action="store_true")
    sweep.set_defaults(func=_cmd_sweep)

    evaluate = subparsers.add_parser("evaluate", help="Run the locked one-time test evaluation for a final run")
    evaluate.add_argument("--run-id", required=True)
    evaluate.add_argument("--workspace", default=None)
    evaluate.add_argument("--data-root", default=None)
    evaluate.set_defaults(func=_cmd_evaluate)

    aggregate = subparsers.add_parser("aggregate", help="Aggregate cached run metrics into report tables")
    aggregate.add_argument("--run-ids", nargs="+", required=True)
    aggregate.add_argument("--output", default="artifacts/reports/aggregate")
    aggregate.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    aggregate.add_argument("--workspace", default=None)
    aggregate.set_defaults(func=_cmd_aggregate)

    list_runs = subparsers.add_parser("list-runs", help="List runs and artifact status in the workspace")
    list_runs.add_argument("--workspace", default=None)
    list_runs.set_defaults(func=_cmd_list_runs)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SplitError as exc:
        print(f"SplitError: {exc}", file=sys.stderr)
        return 1
    except (ConfigError, FileNotFoundError, PermissionError, RuntimeError, ValueError) as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
