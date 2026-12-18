"""Configuration loading, merging, validation, and hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

EXPECTED_CLASS_NAMES = ("healthy", "black_pod_rot", "monilia")
ALLOWED_VARIANTS = {"baseline", "cbam"}
ALLOWED_CE_WEIGHTING = {"none", "minority"}
ALLOWED_MCSDR_WEIGHTING = {"uniform", "minority"}

ALLOWED_KEYS: dict[str, set[str]] = {
    "project": {"name", "class_names"},
    "data": {
        "raw_root",
        "manifest_dir",
        "image_size",
        "num_workers",
        "phash_threshold",
        "session_gap_minutes",
        "split_ratio",
        "split_seed",
        "tolerance_total_pp",
        "tolerance_class_pp",
    },
    "model": {"variant", "pretrained", "dropout", "cbam_reduction", "cbam_kernel_size"},
    "training": {
        "epochs",
        "batch_size",
        "optimizer",
        "lr",
        "weight_decay",
        "amp",
        "limit_train",
        "limit_val",
        "early_stopping",
        "scheduler",
    },
    "early_stopping": {"monitor", "patience", "min_delta"},
    "scheduler": {"name", "monitor", "factor", "patience", "min_lr"},
    "loss": {"ce_weighting", "mcsdr"},
    "mcsdr": {"enabled", "weighting", "lambda", "alpha", "delta_min", "delta_max"},
    "experiment": {"id", "name"},
}


def _collect_unknown_keys(config: Mapping[str, Any], errors: list[str]) -> None:
    for top_key, value in config.items():
        if top_key not in ALLOWED_KEYS:
            errors.append(f"{top_key}: unknown configuration key")
            continue
        if not isinstance(value, Mapping):
            continue
        for key in value:
            if key not in ALLOWED_KEYS[top_key]:
                errors.append(f"{top_key}.{key}: unknown configuration key")
    training = config.get("training")
    if isinstance(training, Mapping):
        for nested_name in ("early_stopping", "scheduler"):
            nested = training.get(nested_name)
            if isinstance(nested, Mapping):
                for key in nested:
                    if key not in ALLOWED_KEYS[nested_name]:
                        errors.append(f"training.{nested_name}.{key}: unknown configuration key")
    loss = config.get("loss")
    if isinstance(loss, Mapping) and isinstance(loss.get("mcsdr"), Mapping):
        for key in loss["mcsdr"]:
            if key not in ALLOWED_KEYS["mcsdr"]:
                errors.append(f"loss.mcsdr.{key}: unknown configuration key")


class ConfigError(ValueError):
    """Raised when a configuration file is missing fields or has invalid values."""


def default_repo_root() -> Path:
    """Return the repository/code root inferred from this package location."""
    return Path(__file__).resolve().parents[2]


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge two mappings without mutating either input."""
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def set_dotted(config: Mapping[str, Any], dotted_key: str, value: Any) -> dict[str, Any]:
    """Return a deep copy with a dotted key set, creating intermediate dicts."""
    result = copy.deepcopy(dict(config))
    cursor: dict[str, Any] = result
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        current = cursor.get(part)
        if current is None:
            current = {}
            cursor[part] = current
        if not isinstance(current, dict):
            raise ConfigError(f"Cannot set '{dotted_key}': '{part}' is not a mapping")
        cursor = current
    cursor[parts[-1]] = copy.deepcopy(value)
    return result


def _resolve_existing_path(path: str | Path, roots: Iterable[Path]) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        if candidate.exists():
            return candidate
        raise ConfigError(f"Config file not found: {candidate}")
    for root in roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved
    return candidate.resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"YAML file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"YAML root must be a mapping: {path}")
    return data


def load_config(
    config_path: str | Path,
    base_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    require_experiment: bool | None = None,
) -> dict[str, Any]:
    """Load base.yaml and merge an overlay/experiment YAML on top.

    Relative paths are searched from the current directory first, then from
    ``repo_root``. When ``require_experiment`` is None, it is required unless
    the file is ``base.yaml`` or ``data.yaml``.
    """
    repo = Path(repo_root).resolve() if repo_root is not None else default_repo_root()
    roots = [Path.cwd(), repo]
    resolved_path = _resolve_existing_path(config_path, roots)

    if base_path is None:
        if resolved_path.name == "base.yaml":
            merged = load_yaml(resolved_path)
            validate_config(merged, require_experiment=False)
            return merged
        candidate_base = _resolve_existing_path(Path("configs/base.yaml"), [repo])
        merged = load_yaml(candidate_base)
    else:
        merged = load_yaml(_resolve_existing_path(base_path, roots))

    overlay = load_yaml(resolved_path)
    merged = deep_merge(merged, overlay)
    if require_experiment is None:
        require_experiment = resolved_path.name not in {"base.yaml", "data.yaml"}
    validate_config(merged, require_experiment=require_experiment)
    return merged


SWEEP_ALLOWED_KEYS = {"base_config", "seeds", "final", "grid", "mode", "default_bounds", "quantile_pairs"}
FINAL_ALLOWED_KEYS = {"base_configs", "seeds", "final"}


def _validate_seed_list(value: Any, field: str) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(seed, int) and not isinstance(seed, bool) for seed in value)
    ):
        raise ConfigError(f"{field}: must be a non-empty list of integers")
    return [int(seed) for seed in value]


def load_experiment_config(
    config_path: str | Path,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate an experiment overlay on top of ``configs/base.yaml``."""
    return load_config(config_path, repo_root=repo_root, require_experiment=True)


def load_sweep_config(
    sweep_path: str | Path,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load a sweep config, validate it, and return resolved base config + overrides."""
    repo = Path(repo_root).resolve() if repo_root is not None else default_repo_root()
    resolved = _resolve_existing_path(sweep_path, [Path.cwd(), repo])
    raw = load_yaml(resolved)
    unknown = set(raw) - SWEEP_ALLOWED_KEYS
    if unknown:
        raise ConfigError(f"Sweep config has unknown keys: {sorted(unknown)}")
    if "base_config" not in raw:
        raise ConfigError("Sweep config requires 'base_config'")
    seeds = _validate_seed_list(raw.get("seeds", [42]), "seeds")
    final = raw.get("final", False)
    if not isinstance(final, bool):
        raise ConfigError("final: must be a boolean")
    if final:
        raise ConfigError("final: sweeps must use final=false so the test set stays locked")
    base = load_experiment_config(raw["base_config"], repo_root=repo)
    base_resolved = _resolve_existing_path(raw["base_config"], [Path.cwd(), repo])

    if "grid" in raw:
        if "mode" in raw:
            raise ConfigError("Sweep config cannot define both 'grid' and 'mode'")
        grid = raw["grid"]
        if not isinstance(grid, Mapping) or not grid:
            raise ConfigError("grid: must be a non-empty mapping of dotted keys to value lists")
        normalized_grid: dict[str, list[Any]] = {}
        for dotted_key, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ConfigError(f"grid.{dotted_key}: must be a non-empty list")
            try:
                trial = set_dotted(base, dotted_key, values[0])
                validate_config(trial, require_experiment=True)
            except ConfigError as exc:
                raise ConfigError(
                    f"grid.{dotted_key}: invalid override for base config: {exc}"
                ) from exc
            for value in values[1:]:
                try:
                    validate_config(set_dotted(base, dotted_key, value), require_experiment=True)
                except ConfigError as exc:
                    raise ConfigError(
                        f"grid.{dotted_key}: invalid override value {value!r}: {exc}"
                    ) from exc
            normalized_grid[str(dotted_key)] = list(values)
        return {
            "path": str(resolved),
            "base_config_path": str(base_resolved),
            "base_config": base,
            "seeds": seeds,
            "final": False,
            "grid": normalized_grid,
            "mode": "grid",
        }

    mode = raw.get("mode")
    if mode != "bounds_from_validation_distribution":
        raise ConfigError(
            "Sweep config requires a 'grid' mapping or mode='bounds_from_validation_distribution'"
        )
    default_bounds = raw.get("default_bounds", [0.05, 0.25])
    if (
        not isinstance(default_bounds, list)
        or len(default_bounds) != 2
        or not all(_is_number(value) for value in default_bounds)
    ):
        raise ConfigError("default_bounds: must be a two-number list [delta_min, delta_max]")
    quantile_pairs = raw.get("quantile_pairs", [[0.25, 0.75], [0.10, 0.90]])
    if not isinstance(quantile_pairs, list) or not quantile_pairs:
        raise ConfigError("quantile_pairs: must be a non-empty list of quantile pairs")
    normalized_pairs: list[list[float]] = []
    for pair in quantile_pairs:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(_is_number(value) and 0.0 <= float(value) <= 1.0 for value in pair)
            or not float(pair[0]) < float(pair[1])
        ):
            raise ConfigError(f"quantile_pairs: invalid pair {pair!r}; require 0 <= q_low < q_high <= 1")
        normalized_pairs.append([float(pair[0]), float(pair[1])])
    return {
        "path": str(resolved),
        "base_config_path": str(base_resolved),
        "base_config": base,
        "seeds": seeds,
        "final": False,
        "mode": mode,
        "default_bounds": [float(default_bounds[0]), float(default_bounds[1])],
        "quantile_pairs": normalized_pairs,
    }


def expand_grid(base_config: Mapping[str, Any], grid: Mapping[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Expand a cartesian grid of dotted-key overrides deterministically."""
    keys = list(grid.keys())
    if not keys:
        return [(copy.deepcopy(dict(base_config)), {})]
    expanded: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def recurse(index: int, current: dict[str, Any], overrides: dict[str, Any]) -> None:
        if index == len(keys):
            validate_config(current, require_experiment=True)
            expanded.append((current, dict(overrides)))
            return
        key = keys[index]
        for value in grid[key]:
            next_config = set_dotted(current, key, value)
            next_overrides = dict(overrides)
            next_overrides[key] = value
            recurse(index + 1, next_config, next_overrides)

    recurse(0, copy.deepcopy(dict(base_config)), {})
    return expanded


def load_final_config(
    final_path: str | Path,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load a final-seeds config and resolve each base experiment config."""
    repo = Path(repo_root).resolve() if repo_root is not None else default_repo_root()
    resolved = _resolve_existing_path(final_path, [Path.cwd(), repo])
    raw = load_yaml(resolved)
    unknown = set(raw) - FINAL_ALLOWED_KEYS
    if unknown:
        raise ConfigError(f"Final config has unknown keys: {sorted(unknown)}")
    base_configs = raw.get("base_configs")
    if not isinstance(base_configs, list) or not base_configs:
        raise ConfigError("base_configs: must be a non-empty list of config paths")
    seeds = _validate_seed_list(raw.get("seeds"), "seeds")
    final = raw.get("final", True)
    if not isinstance(final, bool):
        raise ConfigError("final: must be a boolean")
    resolved_configs = [
        load_experiment_config(path, repo_root=repo) for path in base_configs
    ]
    return {
        "path": str(resolved),
        "configs": resolved_configs,
        "base_configs": [str(path) for path in base_configs],
        "seeds": seeds,
        "final": final,
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_config(config: Mapping[str, Any], require_experiment: bool = True) -> None:
    """Validate config values and raise ConfigError with field-specific messages."""
    errors: list[str] = []

    project = config.get("project")
    if not isinstance(project, Mapping):
        errors.append("project: must be a mapping")
    else:
        class_names = project.get("class_names")
        if not isinstance(class_names, list) or tuple(class_names) != EXPECTED_CLASS_NAMES:
            errors.append(
                "project.class_names: must be exactly "
                f"{list(EXPECTED_CLASS_NAMES)}"
            )

    data = config.get("data")
    if not isinstance(data, Mapping):
        errors.append("data: must be a mapping")
    else:
        raw_root = data.get("raw_root")
        if raw_root is not None and not isinstance(raw_root, str):
            errors.append("data.raw_root: must be a string path or null")
        if not isinstance(data.get("manifest_dir"), str) or not data.get("manifest_dir"):
            errors.append("data.manifest_dir: must be a non-empty string")
        if not isinstance(data.get("image_size"), int) or data.get("image_size", 0) <= 0:
            errors.append("data.image_size: must be a positive integer")
        if not isinstance(data.get("num_workers"), int) or data.get("num_workers", -1) < 0:
            errors.append("data.num_workers: must be a non-negative integer")
        threshold = data.get("phash_threshold")
        if not isinstance(threshold, int) or isinstance(threshold, bool) or threshold < 0:
            errors.append("data.phash_threshold: must be a non-negative integer")
        gap = data.get("session_gap_minutes")
        if not _is_number(gap) or gap < 0:
            errors.append("data.session_gap_minutes: must be a non-negative number")
        ratios = data.get("split_ratio")
        if (
            not isinstance(ratios, list)
            or len(ratios) != 3
            or not all(_is_number(value) and value >= 0 for value in ratios)
            or abs(sum(ratios) - 1.0) > 1e-6
        ):
            errors.append("data.split_ratio: must contain three non-negative numbers summing to 1.0")
        if not isinstance(data.get("split_seed"), int) or isinstance(data.get("split_seed"), bool):
            errors.append("data.split_seed: must be an integer")
        for tolerance_key in ("tolerance_total_pp", "tolerance_class_pp"):
            value = data.get(tolerance_key)
            if not _is_number(value) or value < 0:
                errors.append(f"data.{tolerance_key}: must be a non-negative number")

    model = config.get("model")
    if not isinstance(model, Mapping):
        errors.append("model: must be a mapping")
    else:
        if model.get("variant") not in ALLOWED_VARIANTS:
            errors.append(f"model.variant: must be one of {sorted(ALLOWED_VARIANTS)}")
        if not isinstance(model.get("pretrained"), bool):
            errors.append("model.pretrained: must be a boolean")
        dropout = model.get("dropout")
        if not _is_number(dropout) or not (0 <= dropout < 1):
            errors.append("model.dropout: must be in [0, 1)")
        reduction = model.get("cbam_reduction")
        if not isinstance(reduction, int) or isinstance(reduction, bool) or reduction < 1:
            errors.append("model.cbam_reduction: must be a positive integer")
        kernel = model.get("cbam_kernel_size")
        if not isinstance(kernel, int) or isinstance(kernel, bool) or kernel < 1 or kernel % 2 == 0:
            errors.append("model.cbam_kernel_size: must be a positive odd integer")

    training = config.get("training")
    if not isinstance(training, Mapping):
        errors.append("training: must be a mapping")
    else:
        epochs = training.get("epochs")
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            errors.append("training.epochs: must be a positive integer")
        batch_size = training.get("batch_size")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            errors.append("training.batch_size: must be a positive integer")
        if training.get("optimizer") != "adam":
            errors.append("training.optimizer: only 'adam' is supported")
        lr = training.get("lr")
        if not _is_number(lr) or lr <= 0:
            errors.append("training.lr: must be positive")
        weight_decay = training.get("weight_decay")
        if not _is_number(weight_decay) or weight_decay < 0:
            errors.append("training.weight_decay: must be non-negative")
        if not isinstance(training.get("amp"), bool):
            errors.append("training.amp: must be a boolean")
        for limit_key in ("limit_train", "limit_val"):
            limit = training.get(limit_key)
            if limit is not None and (
                not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
            ):
                errors.append(f"training.{limit_key}: must be null or a positive integer")
        early = training.get("early_stopping")
        if not isinstance(early, Mapping):
            errors.append("training.early_stopping: must be a mapping")
        else:
            if early.get("monitor") != "val_macro_f1":
                errors.append("training.early_stopping.monitor: only 'val_macro_f1' is supported")
            if not isinstance(early.get("patience"), int) or early.get("patience", 0) < 1:
                errors.append("training.early_stopping.patience: must be a positive integer")
            min_delta = early.get("min_delta")
            if not _is_number(min_delta) or min_delta < 0:
                errors.append("training.early_stopping.min_delta: must be non-negative")
        scheduler = training.get("scheduler")
        if not isinstance(scheduler, Mapping):
            errors.append("training.scheduler: must be a mapping")
        else:
            if scheduler.get("name") != "reduce_lr_on_plateau":
                errors.append("training.scheduler.name: only 'reduce_lr_on_plateau' is supported")
            if scheduler.get("monitor") != "val_loss":
                errors.append("training.scheduler.monitor: only 'val_loss' is supported")
            factor = scheduler.get("factor")
            if not _is_number(factor) or not (0 < factor < 1):
                errors.append("training.scheduler.factor: must be in (0, 1)")
            if not isinstance(scheduler.get("patience"), int) or scheduler.get("patience", 0) < 1:
                errors.append("training.scheduler.patience: must be a positive integer")
            min_lr = scheduler.get("min_lr")
            if not _is_number(min_lr) or min_lr < 0:
                errors.append("training.scheduler.min_lr: must be non-negative")

    loss = config.get("loss")
    if not isinstance(loss, Mapping):
        errors.append("loss: must be a mapping")
    else:
        if loss.get("ce_weighting") not in ALLOWED_CE_WEIGHTING:
            errors.append(f"loss.ce_weighting: must be one of {sorted(ALLOWED_CE_WEIGHTING)}")
        mcsdr = loss.get("mcsdr")
        if not isinstance(mcsdr, Mapping):
            errors.append("loss.mcsdr: must be a mapping")
        else:
            if not isinstance(mcsdr.get("enabled"), bool):
                errors.append("loss.mcsdr.enabled: must be a boolean")
            if mcsdr.get("weighting") not in ALLOWED_MCSDR_WEIGHTING:
                errors.append(
                    f"loss.mcsdr.weighting: must be one of {sorted(ALLOWED_MCSDR_WEIGHTING)}"
                )
            lam = mcsdr.get("lambda")
            if not _is_number(lam) or lam < 0:
                errors.append("loss.mcsdr.lambda: must be non-negative")
            alpha = mcsdr.get("alpha")
            if not _is_number(alpha) or alpha <= 0:
                errors.append("loss.mcsdr.alpha: must be positive")
            delta_min = mcsdr.get("delta_min")
            delta_max = mcsdr.get("delta_max")
            if not _is_number(delta_min) or not (0 <= delta_min <= 1):
                errors.append("loss.mcsdr.delta_min: must be in [0, 1]")
            if not _is_number(delta_max) or not (0 <= delta_max <= 1):
                errors.append("loss.mcsdr.delta_max: must be in [0, 1]")
            if _is_number(delta_min) and _is_number(delta_max) and delta_min >= delta_max:
                errors.append("loss.mcsdr.delta_min must be smaller than loss.mcsdr.delta_max")

    experiment = config.get("experiment")
    if require_experiment:
        if not isinstance(experiment, Mapping):
            errors.append("experiment: must be a mapping with id and name")
        elif isinstance(experiment, Mapping):
            if not isinstance(experiment.get("id"), str) or not experiment.get("id"):
                errors.append("experiment.id: must be a non-empty string")
            if not isinstance(experiment.get("name"), str) or not experiment.get("name"):
                errors.append("experiment.name: must be a non-empty string")
    elif experiment is not None and not isinstance(experiment, Mapping):
        errors.append("experiment: must be a mapping when present")

    _collect_unknown_keys(config, errors)

    if errors:
        raise ConfigError("Invalid configuration:\n- " + "\n- ".join(errors))


def canonical_json(config: Mapping[str, Any]) -> str:
    """Serialize config canonically for hashing and persistence."""
    return json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
