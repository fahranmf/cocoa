"""Raw dataset audit: metadata, SHA-256, pHash, duplicate clusters."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

from cocoa_mcsdr.config import EXPECTED_CLASS_NAMES
from cocoa_mcsdr.utils.io import (
    sha256_file,
    sha256_text,
    write_csv_atomic,
    write_json_atomic,
)
from cocoa_mcsdr.utils.workspace import (
    resolve_manifest_dir,
    resolve_raw_root,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SENSITIVITY_THRESHOLDS = (0, 2, 4, 6, 8)
PHASH_HEX_LENGTH = 16

_BITCOUNT = np.array(
    [bin(i).count("1") for i in range(65536)],
    dtype=np.uint8,
)


# ============================================================
# BASIC UTILITIES
# ============================================================

def parse_source(filename: str) -> str:
    """Return the source prefix before the first underscore."""
    name = Path(filename).name
    return name.split("_", 1)[0] if "_" in name else "unknown"


def compute_sha256(path: str | Path) -> str:
    return sha256_file(path)


def phash_from_image(image: Image.Image) -> int:
    """Compute a 64-bit DCT perceptual hash from an image."""
    gray = image.convert("L").resize(
        (32, 32),
        Image.Resampling.LANCZOS,
    )

    pixels = np.asarray(gray, dtype=np.float64)
    coeffs = dctn(
        pixels,
        type=2,
        norm="ortho",
    )[:8, :8].copy()

    coeffs[0, 0] = 0.0
    median = float(np.median(coeffs))
    bits = (coeffs.reshape(-1) > median).astype(np.uint64)

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)

    return int(value)


def compute_phash(path: str | Path) -> int:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        return phash_from_image(image)


def phash_to_hex(value: int | None) -> str | None:
    if value is None:
        return None

    return f"{int(value):016x}"


def phash_from_hex(value: Any) -> int | None:
    if value is None:
        return None

    if isinstance(value, float) and np.isnan(value):
        return None

    if isinstance(value, (int, np.integer)):
        return int(value)

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null"}:
        return None

    try:
        if len(text) == PHASH_HEX_LENGTH:
            return int(text, 16)

        return int(text)

    except ValueError:
        return None


def _inspect_one(
    path: Path,
) -> tuple[bool, int, int, int | None, str | None]:

    readable = True
    width = 0
    height = 0
    phash: int | None = None
    error: str | None = None

    try:
        with Image.open(path) as image:
            image.load()

            transposed = ImageOps.exif_transpose(image)

            width, height = transposed.size
            phash = phash_from_image(transposed)

    except Exception as exc:
        readable = False
        error = f"{type(exc).__name__}: {exc}"

    return readable, width, height, phash, error


# ============================================================
# DATASET AUDIT
# ============================================================

def audit_dataset(
    raw_root: str | Path,
    class_names: Sequence[str] = EXPECTED_CLASS_NAMES,
) -> pd.DataFrame:
    """Scan all class folders and return one row per file."""

    raw_root = Path(raw_root)

    if not raw_root.is_dir():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_root}"
        )

    rows: list[dict[str, Any]] = []

    print("\n========== DATASET AUDIT ==========")

    for class_idx, class_name in enumerate(class_names):

        class_dir = raw_root / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Class directory not found: {class_dir}"
            )

        files = sorted(
            (
                path
                for path in class_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda p: p.relative_to(raw_root).as_posix(),
        )

        for path in tqdm(
            files,
            desc=f"Inspecting {class_name}",
            unit="image",
        ):

            rel_path = path.relative_to(raw_root).as_posix()

            readable, width, height, phash, error = _inspect_one(path)

            rows.append({
                "sample_id": sha256_text(rel_path)[:16],
                "rel_path": rel_path,
                "class_name": class_name,
                "class_idx": class_idx,
                "source": parse_source(path.name),
                "sha256": compute_sha256(path),
                "phash": phash_to_hex(phash),
                "width": int(width),
                "height": int(height),
                "file_size": int(path.stat().st_size),
                "readable": bool(readable),
                "error": error,
            })

    columns = [
        "sample_id",
        "rel_path",
        "class_name",
        "class_idx",
        "source",
        "sha256",
        "phash",
        "width",
        "height",
        "file_size",
        "readable",
        "error",
    ]

    frame = pd.DataFrame(rows, columns=columns)

    if frame["sample_id"].duplicated().any():
        frame["sample_id"] = frame["rel_path"].map(sha256_text)

    print("\nDataset inspection completed.")
    print(f"Total images: {len(frame)}")

    return frame


# ============================================================
# SHA-256 DUPLICATE DETECTION
# ============================================================

def find_sha_groups(audit_df: pd.DataFrame) -> pd.DataFrame:
    """Return SHA-256 groups with more than one readable file."""

    readable = audit_df[audit_df["readable"]].copy()

    rows: list[dict[str, Any]] = []

    for sha, group in readable.groupby("sha256", sort=True):

        if len(group) <= 1:
            continue

        rows.append({
            "sha256": sha,
            "count": int(len(group)),
            "classes": ",".join(
                sorted(group["class_name"].unique())
            ),
            "class_count": int(group["class_name"].nunique()),
            "sample_ids": ",".join(group["sample_id"].tolist()),
            "rel_paths": ",".join(group["rel_path"].tolist()),
        })

    return pd.DataFrame(
        rows,
        columns=[
            "sha256",
            "count",
            "classes",
            "class_count",
            "sample_ids",
            "rel_paths",
        ],
    )


# ============================================================
# UNION FIND
# ============================================================

class _UnionFind:

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:

        parent = self.parent

        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]

        return item

    def union(self, left: int, right: int) -> None:

        root_left = self.find(left)
        root_right = self.find(right)

        if root_left != root_right:

            if root_left < root_right:
                self.parent[root_right] = root_left

            else:
                self.parent[root_left] = root_right


# ============================================================
# PHASH CLUSTERING
# ============================================================

def find_phash_clusters(
    phash_values: Sequence[Any],
    threshold: int,
    chunk_size: int = 512,
    show_progress: bool = True,
) -> np.ndarray:
    """
    Cluster pHash values by Hamming distance <= threshold.

    Returns cluster labels (0..K-1).
    -1 marks missing values.
    """

    if not 0 <= int(threshold) <= 64:
        raise ValueError(
            "pHash threshold must be between 0 and 64"
        )

    n = len(phash_values)
    labels = np.full(n, -1, dtype=np.int64)

    valid_indices: list[int] = []
    valid_values: list[int] = []

    for index, raw in enumerate(phash_values):

        value = phash_from_hex(raw)

        if value is not None:
            valid_indices.append(index)
            valid_values.append(value)

    if not valid_values:
        return labels

    values = np.asarray(valid_values, dtype=np.uint64)

    count = len(values)
    union_find = _UnionFind(count)
    threshold = int(threshold)

    chunk_starts = range(0, count, chunk_size)

    for start in tqdm(
        chunk_starts,
        desc=f"pHash clustering (threshold={threshold})",
        unit="chunk",
        leave=False,
        disable=not show_progress,
    ):

        end = min(start + chunk_size, count)

        xor = values[start:end, None] ^ values[None, :]

        distance = np.zeros(
            xor.shape,
            dtype=np.uint8,
        )

        for shift in (0, 16, 32, 48):

            chunk = (
                (xor >> np.uint64(shift))
                & np.uint64(0xFFFF)
            ).astype(np.uint16)

            distance += _BITCOUNT[chunk]

        rows, cols = np.where(distance <= threshold)

        for row_offset, col in zip(
            rows.tolist(),
            cols.tolist(),
        ):

            row = start + row_offset

            if col > row:
                union_find.union(row, col)

    root_to_label: dict[int, int] = {}

    for local_index, original_index in enumerate(valid_indices):

        root = union_find.find(local_index)

        label = root_to_label.setdefault(
            root,
            len(root_to_label),
        )

        labels[original_index] = label

    return labels


# ============================================================
# PHASH CLUSTER FRAME
# ============================================================

def phash_cluster_frame(
    audit_df: pd.DataFrame,
    threshold: int,
) -> pd.DataFrame:

    readable = audit_df[audit_df["readable"]].copy()

    labels = find_phash_clusters(
        readable["phash"].tolist(),
        threshold,
    )

    readable["cluster"] = labels

    rows: list[dict[str, Any]] = []

    for cluster_id, group in readable[
        readable["cluster"] >= 0
    ].groupby("cluster", sort=True):

        rows.append({
            "cluster_id": int(cluster_id),
            "size": int(len(group)),
            "classes": ",".join(
                sorted(group["class_name"].unique())
            ),
            "class_count": int(group["class_name"].nunique()),
            "sample_ids": ",".join(group["sample_id"].tolist()),
            "rel_paths": ",".join(group["rel_path"].tolist()),
        })

    rows.sort(
        key=lambda row: (-row["size"], row["cluster_id"])
    )

    return pd.DataFrame(
        rows,
        columns=[
            "cluster_id",
            "size",
            "classes",
            "class_count",
            "sample_ids",
            "rel_paths",
        ],
    )


# ============================================================
# PHASH SENSITIVITY
# ============================================================

def phash_sensitivity(
    audit_df: pd.DataFrame,
    thresholds: Iterable[int],
) -> dict[str, dict[str, int]]:

    readable = audit_df[audit_df["readable"]]
    phashes = readable["phash"].tolist()

    result: dict[str, dict[str, int]] = {}

    threshold_list = sorted(
        set(int(t) for t in thresholds)
    )

    for threshold in tqdm(
        threshold_list,
        desc="pHash sensitivity",
        unit="threshold",
    ):

        labels = find_phash_clusters(
            phashes,
            threshold,
            show_progress=False,
        )

        counts = Counter(
            int(label)
            for label in labels
            if label >= 0
        )

        multi_sizes = [
            size
            for size in counts.values()
            if size > 1
        ]

        result[str(threshold)] = {
            "clusters_total": len(counts),
            "clusters_with_duplicates": len(multi_sizes),
            "duplicate_excess": int(
                sum(size - 1 for size in multi_sizes)
            ),
            "largest_cluster": (
                int(max(counts.values()))
                if counts
                else 0
            ),
        }

    return result


# ============================================================
# AUDIT SUMMARY
# ============================================================

def summarize_audit(
    audit_df: pd.DataFrame,
    threshold: int,
    sensitivity: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:

    readable = audit_df[audit_df["readable"]]

    sha_groups = find_sha_groups(audit_df)

    phash_clusters = phash_cluster_frame(
        audit_df,
        threshold,
    )

    multi_phash = phash_clusters[
        phash_clusters["size"] > 1
    ]

    summary: dict[str, Any] = {

        "total_files": int(len(audit_df)),

        "per_class": {
            str(k): int(v)
            for k, v in audit_df[
                "class_name"
            ].value_counts().sort_index().items()
        },

        "per_source": {
            str(k): int(v)
            for k, v in audit_df[
                "source"
            ].value_counts().sort_index().items()
        },

        "readable": int(len(readable)),

        "unreadable": int(
            len(audit_df) - len(readable)
        ),

        "unreadable_files": audit_df.loc[
            ~audit_df["readable"],
            "rel_path",
        ].tolist(),

        "sha_unique_readable": int(
            readable["sha256"].nunique()
        ),

        "sha_duplicate_groups": int(
            len(sha_groups)
        ),

        "sha_duplicate_files": (
            int(sha_groups["count"].sum())
            if len(sha_groups)
            else 0
        ),

        "sha_duplicate_excess": (
            int((sha_groups["count"] - 1).sum())
            if len(sha_groups)
            else 0
        ),

        "sha_conflict_groups": (
            int((sha_groups["class_count"] > 1).sum())
            if len(sha_groups)
            else 0
        ),

        "phash_threshold": int(threshold),

        "phash_clusters": int(
            len(phash_clusters)
        ),

        "phash_duplicate_groups": int(
            len(multi_phash)
        ),

        "phash_duplicate_files": (
            int(multi_phash["size"].sum())
            if len(multi_phash)
            else 0
        ),

        "phash_duplicate_excess": (
            int((multi_phash["size"] - 1).sum())
            if len(multi_phash)
            else 0
        ),

        "phash_conflict_groups": (
            int(
                (multi_phash["class_count"] > 1).sum()
            )
            if len(multi_phash)
            else 0
        ),
    }

    if sensitivity is not None:
        summary["phash_sensitivity"] = {
            str(k): dict(v)
            for k, v in sensitivity.items()
        }

    return summary


# ============================================================
# FULL AUDIT PIPELINE
# ============================================================

def run_audit_pipeline(
    config: Mapping[str, Any],
    workspace: str | Path,
    raw_root: str | Path | None = None,
) -> dict[str, Any]:
    """
    Audit raw data, deduplicate, assign groups,
    and write all data manifests.
    """

    from cocoa_mcsdr.data.dedupe import (
        build_clean_manifest,
        summarize_cleaning,
    )

    from cocoa_mcsdr.data.grouping import (
        assign_group_ids,
        summarize_groups,
    )

    workspace = Path(workspace)

    manifest_dir = resolve_manifest_dir(
        config,
        workspace,
    )

    manifest_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw = (
        Path(raw_root)
        if raw_root is not None
        else resolve_raw_root(config)
    )

    class_names = list(
        config["project"]["class_names"]
    )

    threshold = int(
        config["data"]["phash_threshold"]
    )

    print("\n" + "=" * 60)
    print("COCOA DATASET AUDIT PIPELINE")
    print("=" * 60)

    print(f"Raw dataset : {raw}")
    print(f"Workspace   : {workspace}")
    print(f"Manifest    : {manifest_dir}")
    print(f"Classes     : {class_names}")
    print(f"Threshold   : {threshold}")

    # --------------------------------------------------------
    # STEP 1: Dataset inspection
    # --------------------------------------------------------

    audit_df = audit_dataset(
        raw,
        class_names=class_names,
    )

    # --------------------------------------------------------
    # STEP 2: pHash sensitivity
    # --------------------------------------------------------

    print("\n========== PHASH SENSITIVITY ==========")

    sensitivity = phash_sensitivity(
        audit_df,
        DEFAULT_SENSITIVITY_THRESHOLDS,
    )

    # --------------------------------------------------------
    # STEP 3: Audit summary
    # --------------------------------------------------------

    print("\n========== AUDIT SUMMARY ==========")

    audit_summary = summarize_audit(
        audit_df,
        threshold=threshold,
        sensitivity=sensitivity,
    )

    # --------------------------------------------------------
    # STEP 4: Duplicate detection
    # --------------------------------------------------------

    print("\n========== DUPLICATE DETECTION ==========")

    sha_groups = find_sha_groups(audit_df)

    phash_clusters = phash_cluster_frame(
        audit_df,
        threshold,
    )

    phash_clusters.to_csv(
        manifest_dir / "phash_clusters.csv",
        index=False,
        lineterminator="\n",
    )

    write_csv_atomic(
        manifest_dir / "audit_samples.csv",
        audit_df,
    )

    write_csv_atomic(
        manifest_dir / "sha_groups.csv",
        sha_groups,
    )

    print(f"SHA duplicate groups   : {len(sha_groups)}")
    print(f"pHash clusters         : {len(phash_clusters)}")

    # --------------------------------------------------------
    # STEP 5: Build clean manifest
    # --------------------------------------------------------

    print("\n========== BUILD CLEAN MANIFEST ==========")

    clean_df, excluded_df = build_clean_manifest(
        audit_df,
        phash_threshold=threshold,
    )

    # --------------------------------------------------------
    # STEP 6: Group assignment
    # --------------------------------------------------------

    print("\n========== GROUP ASSIGNMENT ==========")

    clean_df = assign_group_ids(
        clean_df,
        session_gap_minutes=float(
            config["data"]["session_gap_minutes"]
        ),
    )

    clean_df = clean_df.sort_values(
        "rel_path"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # STEP 7: Final summaries
    # --------------------------------------------------------

    print("\n========== FINAL SUMMARY ==========")

    cleaning_summary = summarize_cleaning(
        audit_df,
        clean_df,
        excluded_df,
    )

    group_summary = summarize_groups(clean_df)

    full_summary = {
        **audit_summary,
        "cleaning": cleaning_summary,
        "grouping": group_summary,
        "config": {
            "phash_threshold": threshold,
            "session_gap_minutes": float(
                config["data"]["session_gap_minutes"]
            ),
        },
    }

    # --------------------------------------------------------
    # STEP 8: Save manifests
    # --------------------------------------------------------

    print("\n========== SAVING MANIFESTS ==========")

    write_csv_atomic(
        manifest_dir / "clean_manifest.csv",
        clean_df,
    )

    write_csv_atomic(
        manifest_dir / "excluded.csv",
        excluded_df,
    )

    write_json_atomic(
        manifest_dir / "audit_summary.json",
        full_summary,
    )

    print("\n" + "=" * 60)
    print("AUDIT PIPELINE COMPLETED")
    print("=" * 60)

    print(f"Total images  : {len(audit_df)}")
    print(f"Readable      : {audit_summary['readable']}")
    print(f"Unreadable    : {audit_summary['unreadable']}")
    print(f"Clean samples : {len(clean_df)}")
    print(f"Excluded      : {len(excluded_df)}")
    print(f"Manifest dir  : {manifest_dir}")

    return full_summary


# ============================================================
# LOAD CLEAN MANIFEST
# ============================================================

def load_clean_manifest(
    config: Mapping[str, Any],
    workspace: str | Path,
) -> pd.DataFrame:

    manifest_dir = resolve_manifest_dir(
        config,
        Path(workspace),
    )

    path = manifest_dir / "clean_manifest.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"clean_manifest.csv not found: {path}. Run audit first."
        )

    frame = pd.read_csv(path)

    required = {
        "sample_id",
        "rel_path",
        "class_name",
        "class_idx",
        "source",
        "group_id",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"clean_manifest.csv missing columns: {sorted(missing)}"
        )

    return frame
