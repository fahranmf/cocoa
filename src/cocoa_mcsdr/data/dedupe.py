"""Deterministic deduplication and exclusion manifest generation."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from cocoa_mcsdr.data.audit import find_phash_clusters

EXCLUDED_COLUMNS = [
    "sample_id",
    "rel_path",
    "class_name",
    "source",
    "reason",
    "canonical_rel_path",
    "sha256",
    "phash",
]


def _canonical_index(group: pd.DataFrame) -> Any:
    """Pick the canonical row: largest resolution, largest file, smallest path."""
    ordered = group.assign(
        _area=group["width"].astype(int) * group["height"].astype(int),
    ).sort_values(
        by=["_area", "file_size", "rel_path"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    return ordered.index[0]


def _excluded_row(row: pd.Series, reason: str, canonical_rel_path: str | None) -> dict[str, Any]:
    return {
        "sample_id": row["sample_id"],
        "rel_path": row["rel_path"],
        "class_name": row["class_name"],
        "source": row["source"],
        "reason": reason,
        "canonical_rel_path": canonical_rel_path,
        "sha256": row["sha256"],
        "phash": row["phash"],
    }


def build_clean_manifest(
    audit_df: pd.DataFrame,
    phash_threshold: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_manifest, excluded) following the approved dedupe rules."""
    audit = audit_df.copy().reset_index(drop=True)
    excluded: list[dict[str, Any]] = []

    # 1. Unreadable files are excluded first.
    unreadable = audit[~audit["readable"].astype(bool)]
    for _, row in unreadable.iterrows():
        excluded.append(_excluded_row(row, "unreadable", None))

    readable = audit[audit["readable"].astype(bool)].copy()

    # 2. Exact SHA-256 duplicate clusters.
    sha_survivor_indices: list[Any] = []
    for _, group in readable.groupby("sha256", sort=True):
        if len(group) == 1:
            sha_survivor_indices.append(group.index[0])
            continue
        classes = group["class_name"].unique()
        if len(classes) > 1:
            for _, row in group.iterrows():
                excluded.append(_excluded_row(row, "label_conflict", None))
            continue
        canonical_index = _canonical_index(group)
        canonical_path = str(readable.loc[canonical_index, "rel_path"])
        sha_survivor_indices.append(canonical_index)
        for index, row in group.iterrows():
            if index != canonical_index:
                excluded.append(_excluded_row(row, "exact_duplicate", canonical_path))

    survivors = readable.loc[sha_survivor_indices].copy()

    # 3. Perceptual-hash near-duplicate clusters among SHA survivors.
    labels = find_phash_clusters(survivors["phash"].tolist(), int(phash_threshold))
    survivors["_phash_cluster"] = labels
    kept_indices: list[Any] = []
    for _, group in survivors.groupby("_phash_cluster", sort=True):
        if len(group) == 1:
            kept_indices.append(group.index[0])
            continue
        classes = group["class_name"].unique()
        if len(classes) > 1:
            for _, row in group.iterrows():
                excluded.append(_excluded_row(row, "label_conflict", None))
            continue
        canonical_index = _canonical_index(group)
        canonical_path = str(survivors.loc[canonical_index, "rel_path"])
        kept_indices.append(canonical_index)
        for index, row in group.iterrows():
            if index != canonical_index:
                excluded.append(_excluded_row(row, "near_duplicate", canonical_path))

    clean = survivors.loc[kept_indices].drop(columns=["_phash_cluster"]).copy()
    clean["group_id"] = ""
    clean = clean.sort_values("rel_path").reset_index(drop=True)
    excluded_frame = pd.DataFrame(excluded, columns=EXCLUDED_COLUMNS)
    if not excluded_frame.empty:
        excluded_frame = excluded_frame.sort_values(
            by=["reason", "rel_path"], kind="mergesort"
        ).reset_index(drop=True)
    return clean, excluded_frame


def summarize_cleaning(
    audit_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    excluded_df: pd.DataFrame,
) -> dict[str, Any]:
    before = audit_df["class_name"].value_counts().sort_index()
    after = clean_df["class_name"].value_counts().sort_index()
    reasons = excluded_df["reason"].value_counts().sort_index() if len(excluded_df) else Counter()
    return {
        "before_total": int(len(audit_df)),
        "before_per_class": {str(k): int(v) for k, v in before.items()},
        "clean_total": int(len(clean_df)),
        "clean_per_class": {str(k): int(v) for k, v in after.items()},
        "excluded_total": int(len(excluded_df)),
        "excluded_by_reason": {str(k): int(v) for k, v in reasons.items()},
        "excluded_per_class": {
            str(k): int(v)
            for k, v in excluded_df["class_name"].value_counts().sort_index().items()
        }
        if len(excluded_df)
        else {},
    }
