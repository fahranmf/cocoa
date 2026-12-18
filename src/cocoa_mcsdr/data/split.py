"""Group-stratified 70/15/15 split with deterministic multi-start search."""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from cocoa_mcsdr.utils.io import sha256_file, write_csv_atomic, write_json_atomic
from cocoa_mcsdr.utils.io import manifest_checksums
from cocoa_mcsdr.utils.workspace import resolve_manifest_dir

SPLITS = ("train", "val", "test")


class SplitError(RuntimeError):
    """Raised when a split cannot satisfy group-disjoint and stratification rules."""


def compute_targets(
    class_counts: Sequence[int] | Mapping[int, int],
    ratios: Sequence[float],
) -> dict[str, dict[int, int]]:
    """Allocate per-class counts to splits using largest-remainder rounding."""
    if isinstance(class_counts, Mapping):
        class_ids = sorted(int(key) for key in class_counts)
        counts = {class_id: int(class_counts[class_id]) for class_id in class_ids}
    else:
        counts = {index: int(value) for index, value in enumerate(class_counts)}
    targets: dict[str, dict[int, int]] = {split: {} for split in SPLITS}
    for class_id, total in counts.items():
        raw = [total * float(ratio) for ratio in ratios]
        floors = [int(math.floor(value)) for value in raw]
        remainder = total - sum(floors)
        fractions = sorted(
            range(len(ratios)),
            key=lambda idx: (-(raw[idx] - floors[idx]), idx),
        )
        for idx in fractions[:remainder]:
            floors[idx] += 1
        for split, value in zip(SPLITS, floors):
            targets[split][class_id] = int(value)
    return targets


def _group_vectors(frame: pd.DataFrame, num_classes: int) -> tuple[list[str], np.ndarray]:
    group_ids = sorted(frame["group_id"].astype(str).unique().tolist())
    index = {group_id: idx for idx, group_id in enumerate(group_ids)}
    vectors = np.zeros((len(group_ids), num_classes), dtype=np.int64)
    for group_id, class_idx in zip(frame["group_id"].astype(str), frame["class_idx"].astype(int)):
        vectors[index[group_id], class_idx] += 1
    return group_ids, vectors


def _target_arrays(
    targets: Mapping[str, Mapping[int, int]],
    num_classes: int,
) -> np.ndarray:
    arr = np.zeros((len(SPLITS), num_classes), dtype=np.float64)
    for s_idx, split in enumerate(SPLITS):
        for class_id in range(num_classes):
            arr[s_idx, class_id] = float(targets[split].get(class_id, 0))
    return arr


def _objective(current: np.ndarray, target: np.ndarray) -> float:
    denominator = np.maximum(target, 1.0)
    score = float(np.sum(((current - target) / denominator) ** 2))
    for s_idx in range(len(SPLITS)):
        if current[s_idx].sum() == 0:
            score += 100.0
        for class_id in range(target.shape[1]):
            if target[s_idx, class_id] > 0 and current[s_idx, class_id] == 0:
                score += 100.0
    return score


def _current_from_assignment(
    assignment: Mapping[str, int],
    vectors: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    current = np.zeros((len(SPLITS), num_classes), dtype=np.float64)
    for group_idx, split_idx in assignment.items():
        current[split_idx] += vectors[group_idx]
    return current


def _greedy_assign(
    order: Sequence[int],
    vectors: np.ndarray,
    targets: np.ndarray,
) -> dict[int, int]:
    num_classes = targets.shape[1]
    current = np.zeros_like(targets, dtype=np.float64)
    assignment: dict[int, int] = {}
    for group_idx in order:
        best_split = 0
        best_score = float("inf")
        for split_idx in range(len(SPLITS)):
            trial = current.copy()
            trial[split_idx] += vectors[group_idx]
            score = _objective(trial, targets)
            if score < best_score - 1e-15:
                best_score = score
                best_split = split_idx
        assignment[group_idx] = best_split
        current[best_split] += vectors[group_idx]
    return assignment


def _single_move_refinement(
    assignment: dict[int, int],
    vectors: np.ndarray,
    targets: np.ndarray,
    max_moves: int = 500,
) -> tuple[dict[int, int], float]:
    current = _current_from_assignment(assignment, vectors, targets.shape[1])
    best_score = _objective(current, targets)
    group_ids = sorted(assignment)
    for _ in range(max_moves):
        best_move: tuple[int, int] | None = None
        best_delta = 0.0
        for group_idx in group_ids:
            old_split = assignment[group_idx]
            for new_split in range(len(SPLITS)):
                if new_split == old_split:
                    continue
                trial = current.copy()
                trial[old_split] -= vectors[group_idx]
                trial[new_split] += vectors[group_idx]
                score = _objective(trial, targets)
                delta = score - best_score
                if delta < best_delta - 1e-15:
                    best_delta = delta
                    best_move = (group_idx, new_split)
        if best_move is None:
            break
        group_idx, new_split = best_move
        old_split = assignment[group_idx]
        current[old_split] -= vectors[group_idx]
        current[new_split] += vectors[group_idx]
        assignment[group_idx] = new_split
        best_score += best_delta
    return assignment, best_score


def _swap_refinement(
    assignment: dict[int, int],
    vectors: np.ndarray,
    targets: np.ndarray,
    rng: random.Random,
    max_swaps: int = 100,
    sample_pairs: int = 4000,
) -> tuple[dict[int, int], float]:
    current = _current_from_assignment(assignment, vectors, targets.shape[1])
    best_score = _objective(current, targets)
    group_ids = sorted(assignment)
    for _ in range(max_swaps):
        if len(group_ids) < 2:
            break
        best_pair: tuple[int, int] | None = None
        best_delta = 0.0
        for _ in range(sample_pairs):
            left = rng.choice(group_ids)
            right = rng.choice(group_ids)
            if left == right:
                continue
            left_split = assignment[left]
            right_split = assignment[right]
            if left_split == right_split:
                continue
            trial = current.copy()
            trial[left_split] += vectors[right] - vectors[left]
            trial[right_split] += vectors[left] - vectors[right]
            score = _objective(trial, targets)
            delta = score - best_score
            if delta < best_delta - 1e-15:
                best_delta = delta
                best_pair = (left, right)
        if best_pair is None:
            break
        left, right = best_pair
        left_split = assignment[left]
        right_split = assignment[right]
        current[left_split] += vectors[right] - vectors[left]
        current[right_split] += vectors[left] - vectors[right]
        assignment[left], assignment[right] = right_split, left_split
        best_score += best_delta
    return assignment, best_score


def assign_groups(
    frame: pd.DataFrame,
    targets: Mapping[str, Mapping[int, int]],
    num_classes: int,
    seed: int = 42,
    restarts: int = 24,
) -> dict[str, int]:
    """Return group_id -> split assignment using deterministic multi-start search."""
    group_ids, vectors = _group_vectors(frame, num_classes)
    if not group_ids:
        raise SplitError("No groups available for split")
    target_arr = _target_arrays(targets, num_classes)
    best_assignment: dict[int, int] | None = None
    best_score = float("inf")

    for restart in range(max(1, restarts)):
        rng = random.Random(int(seed) + restart * 1009)
        order = list(range(len(group_ids)))
        rng.shuffle(order)
        order.sort(key=lambda idx: -int(vectors[idx].sum()))
        assignment = _greedy_assign(order, vectors, target_arr)
        assignment, score = _single_move_refinement(assignment, vectors, target_arr)
        assignment, score = _swap_refinement(assignment, vectors, target_arr, rng)
        assignment, score = _single_move_refinement(assignment, vectors, target_arr)
        if score < best_score - 1e-15:
            best_score = score
            best_assignment = assignment
        if best_score <= 1e-12:
            break

    assert best_assignment is not None
    return {
        group_ids[group_idx]: SPLITS[split_idx]
        for group_idx, split_idx in best_assignment.items()
    }


def validate_split(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    ratios: Sequence[float],
    tolerance_total_pp: float = 2.0,
    tolerance_class_pp: float = 5.0,
) -> dict[str, Any]:
    """Validate group disjointness, class coverage, tolerance, and build summary."""
    errors: list[str] = []
    frame = frame.copy()
    frame["split"] = frame["split"].astype(str)

    if set(frame["split"].unique()) - set(SPLITS):
        errors.append(f"Unknown split labels: {sorted(set(frame['split'].unique()) - set(SPLITS))}")

    group_splits = frame.groupby("group_id")["split"].nunique()
    leaking_groups = sorted(group_splits[group_splits > 1].index.tolist())
    if leaking_groups:
        errors.append(f"{len(leaking_groups)} groups appear in multiple splits: {leaking_groups[:10]}")

    for split in SPLITS:
        subset = frame[frame["split"] == split]
        if subset.empty:
            errors.append(f"Split '{split}' is empty")
        for class_id, class_name in enumerate(class_names):
            if not (subset["class_idx"].astype(int) == class_id).any():
                errors.append(f"Class '{class_name}' is missing from split '{split}'")

    total = len(frame)
    split_counts = {split: int((frame["split"] == split).sum()) for split in SPLITS}
    group_counts = {
        split: int(frame.loc[frame["split"] == split, "group_id"].nunique()) for split in SPLITS
    }
    split_percentages = {
        split: (100.0 * split_counts[split] / total if total else 0.0) for split in SPLITS
    }
    total_deviation_pp = {
        split: float(split_percentages[split] - 100.0 * float(ratios[idx]))
        for idx, split in enumerate(SPLITS)
    }
    for split in SPLITS:
        if abs(total_deviation_pp[split]) > float(tolerance_total_pp) + 1e-9:
            errors.append(
                f"Total proportion for '{split}' deviates by {total_deviation_pp[split]:.2f} pp "
                f"(tolerance {tolerance_total_pp} pp)"
            )

    per_class_counts: dict[str, dict[str, int]] = {}
    per_class_percentages: dict[str, dict[str, float]] = {}
    per_class_deviation_pp: dict[str, dict[str, float]] = {}
    for class_id, class_name in enumerate(class_names):
        class_subset = frame[frame["class_idx"].astype(int) == class_id]
        class_total = len(class_subset)
        per_class_counts[class_name] = {}
        per_class_percentages[class_name] = {}
        per_class_deviation_pp[class_name] = {}
        for split in SPLITS:
            count = int((class_subset["split"] == split).sum())
            percentage = 100.0 * count / class_total if class_total else 0.0
            deviation = percentage - 100.0 * float(ratios[SPLITS.index(split)])
            per_class_counts[class_name][split] = count
            per_class_percentages[class_name][split] = float(percentage)
            per_class_deviation_pp[class_name][split] = float(deviation)
            if class_total and abs(deviation) > float(tolerance_class_pp) + 1e-9:
                errors.append(
                    f"Class '{class_name}' proportion in '{split}' deviates by {deviation:.2f} pp "
                    f"(tolerance {tolerance_class_pp} pp)"
                )

    source_distribution: dict[str, dict[str, int]] = {}
    for source, subset in frame.groupby("source", sort=True):
        source_distribution[str(source)] = {
            split: int((subset["split"] == split).sum()) for split in SPLITS
        }

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "total": int(total),
        "split_counts": split_counts,
        "split_percentages": {k: float(v) for k, v in split_percentages.items()},
        "total_deviation_pp": {k: float(v) for k, v in total_deviation_pp.items()},
        "group_counts": group_counts,
        "per_class_counts": per_class_counts,
        "per_class_percentages": per_class_percentages,
        "per_class_deviation_pp": per_class_deviation_pp,
        "source_distribution": source_distribution,
        "tolerance_total_pp": float(tolerance_total_pp),
        "tolerance_class_pp": float(tolerance_class_pp),
        "leaking_groups": leaking_groups,
    }


def split_frame(
    clean_df: pd.DataFrame,
    class_names: Sequence[str],
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    tolerance_total_pp: float = 2.0,
    tolerance_class_pp: float = 5.0,
    restarts: int = 24,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign splits to a clean manifest and return (manifest_with_split, summary)."""
    required = {"sample_id", "rel_path", "class_name", "class_idx", "source", "group_id"}
    missing = required - set(clean_df.columns)
    if missing:
        raise SplitError(f"Clean manifest missing columns: {sorted(missing)}")
    if clean_df["group_id"].isna().any() or (clean_df["group_id"].astype(str) == "").any():
        raise SplitError("Every clean-manifest row must have a non-empty group_id")

    counts = clean_df["class_idx"].astype(int).value_counts().to_dict()
    class_counts = [int(counts.get(idx, 0)) for idx in range(len(class_names))]
    targets = compute_targets(class_counts, ratios)
    assignment = assign_groups(
        clean_df,
        targets,
        num_classes=len(class_names),
        seed=seed,
        restarts=restarts,
    )
    manifest = clean_df.copy()
    manifest["split"] = manifest["group_id"].astype(str).map(assignment)
    if manifest["split"].isna().any():
        missing_groups = sorted(manifest.loc[manifest["split"].isna(), "group_id"].unique().tolist())
        raise SplitError(f"Groups without split assignment: {missing_groups[:10]}")
    summary = validate_split(
        manifest,
        class_names=class_names,
        ratios=ratios,
        tolerance_total_pp=tolerance_total_pp,
        tolerance_class_pp=tolerance_class_pp,
    )
    summary["targets"] = {
        split: {class_names[idx]: int(value) for idx, value in class_map.items()}
        for split, class_map in targets.items()
    }
    summary["seed"] = int(seed)
    return manifest, summary


def run_split_pipeline(
    config: Mapping[str, Any],
    workspace: str | Path,
    clean_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Read clean manifest, split into train/val/test, validate, and persist."""
    workspace = Path(workspace)
    manifest_dir = resolve_manifest_dir(config, workspace)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    if clean_df is None:
        path = manifest_dir / "clean_manifest.csv"
        if not path.exists():
            raise FileNotFoundError(f"clean_manifest.csv not found: {path}. Run audit first.")
        clean_df = pd.read_csv(path)

    data_cfg = config["data"]
    class_names = list(config["project"]["class_names"])
    manifest, summary = split_frame(
        clean_df,
        class_names=class_names,
        ratios=list(data_cfg["split_ratio"]),
        seed=int(data_cfg["split_seed"]),
        tolerance_total_pp=float(data_cfg["tolerance_total_pp"]),
        tolerance_class_pp=float(data_cfg["tolerance_class_pp"]),
    )

    if not summary["valid"]:
        summary["checksums"] = {}
        write_json_atomic(manifest_dir / "split_summary.json", summary)
        raise SplitError("Split validation failed:\n- " + "\n- ".join(summary["errors"]))

    for split in SPLITS:
        subset = manifest[manifest["split"] == split].sort_values("rel_path").reset_index(drop=True)
        write_csv_atomic(manifest_dir / f"{split}.csv", subset)

    checksums = manifest_checksums(manifest_dir)
    summary["checksums"] = checksums
    summary["config"] = {
        "split_ratio": [float(v) for v in data_cfg["split_ratio"]],
        "split_seed": int(data_cfg["split_seed"]),
        "session_gap_minutes": float(data_cfg["session_gap_minutes"]),
        "phash_threshold": int(data_cfg["phash_threshold"]),
    }
    write_json_atomic(manifest_dir / "split_summary.json", summary)
    return summary
