from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from helpers import make_synthetic_raw, write_noise_image, write_structured_image

from cocoa_mcsdr.config import load_config
from cocoa_mcsdr.data.audit import (
    audit_dataset,
    compute_phash,
    compute_sha256,
    find_phash_clusters,
    find_sha_groups,
    parse_source,
    phash_cluster_frame,
    phash_from_hex,
    phash_sensitivity,
    phash_to_hex,
    run_audit_pipeline,
    summarize_audit,
)
from cocoa_mcsdr.data.dedupe import build_clean_manifest, summarize_cleaning
from cocoa_mcsdr.utils.io import read_json


def _row(
    rel_path: str,
    class_name: str,
    sha: str,
    phash: str | None,
    *,
    width: int = 64,
    height: int = 64,
    file_size: int = 1000,
    readable: bool = True,
    error: str | None = None,
) -> dict:
    class_idx = {"healthy": 0, "black_pod_rot": 1, "monilia": 2}[class_name]
    return {
        "sample_id": f"id-{rel_path}",
        "rel_path": rel_path,
        "class_name": class_name,
        "class_idx": class_idx,
        "source": parse_source(Path(rel_path).name),
        "sha256": sha,
        "phash": phash,
        "width": width,
        "height": height,
        "file_size": file_size,
        "readable": readable,
        "error": error,
    }


def test_identical_files_have_same_sha_and_phash(tmp_path: Path) -> None:
    first = write_structured_image(tmp_path / "a.png", seed=1, size=(48, 40))
    second = tmp_path / "b.png"
    second.write_bytes(first.read_bytes())
    third = write_structured_image(tmp_path / "c.png", seed=2, size=(48, 40))
    assert compute_sha256(first) == compute_sha256(second)
    assert compute_sha256(first) != compute_sha256(third)
    phash_a = compute_phash(first)
    phash_b = compute_phash(second)
    phash_c = compute_phash(third)
    assert phash_a == phash_b
    assert phash_a != phash_c
    assert 0 <= phash_a < 2**64
    assert len(phash_to_hex(phash_a)) == 16
    assert phash_from_hex(phash_to_hex(phash_a)) == phash_a
    assert phash_to_hex(None) is None
    assert phash_from_hex(None) is None


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("bryan_IMG_20240720_125436.jpg", "bryan"),
        ("cocoa3_abc_jpg.rf.deadbeef.jpg", "cocoa3"),
        ("nyarko_xyz_jpg.rf.1234.jpg", "nyarko"),
        ("serrano_leaf_01.jpg", "serrano"),
        ("ID_base7_1.jpg", "ID"),
        ("monilia_m3_IMG_20240720_125436.jpg", "monilia"),
        ("no_prefix_here.png", "no"),
        ("nounderscore.png", "unknown"),
    ],
)
def test_parse_source_prefix(filename: str, expected: str) -> None:
    assert parse_source(filename) == expected


def test_audit_detects_corrupt_file_without_raising(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    write_noise_image(raw / "healthy" / "a.png", seed=1, size=(32, 32))
    write_noise_image(raw / "black_pod_rot" / "b.png", seed=2, size=(32, 32))
    write_noise_image(raw / "monilia" / "c.png", seed=3, size=(32, 32))
    corrupt = raw / "healthy" / "broken.jpg"
    corrupt.write_bytes(b"not an image at all")
    frame = audit_dataset(raw)
    assert len(frame) == 4
    assert set(frame.columns) >= {
        "sample_id",
        "rel_path",
        "class_name",
        "class_idx",
        "source",
        "sha256",
        "phash",
        "width",
        "height",
        "readable",
        "error",
    }
    broken = frame[frame["rel_path"] == "healthy/broken.jpg"].iloc[0]
    assert bool(broken["readable"]) is False
    assert broken["error"]
    assert pd.isna(broken["phash"]) or broken["phash"] is None
    summary = summarize_audit(frame, threshold=4)
    assert summary["total_files"] == 4
    assert summary["readable"] == 3
    assert summary["unreadable"] == 1
    assert summary["unreadable_files"] == ["healthy/broken.jpg"]

    clean, excluded = build_clean_manifest(frame, phash_threshold=4)
    assert "healthy/broken.jpg" not in set(clean["rel_path"])
    reason_row = excluded[excluded["rel_path"] == "healthy/broken.jpg"].iloc[0]
    assert reason_row["reason"] == "unreadable"
    assert len(clean) == 3
    assert summarize_cleaning(frame, clean, excluded)["excluded_by_reason"]["unreadable"] == 1


def test_phash_near_duplicate_detected_on_pixel_modified_image(tmp_path: Path) -> None:
    first = write_structured_image(tmp_path / "a.png", seed=5, size=(64, 64))
    with Image.open(first) as image:
        array = np.asarray(image).copy()
    array[10, 10, 0] = np.uint8((int(array[10, 10, 0]) + 1) % 256)
    second = tmp_path / "b.png"
    Image.fromarray(array, mode="RGB").save(second, format="PNG")
    assert compute_sha256(first) != compute_sha256(second)
    distance = (compute_phash(first) ^ compute_phash(second)).bit_count()
    assert distance <= 4


def test_find_phash_clusters_threshold_and_missing_values() -> None:
    far = (1 << 64) - 1
    values = [0, 0b1, 0b11, far, None, far]
    labels_zero = find_phash_clusters(values, 0)
    # Distinct values at threshold 0; the two far values share a cluster; missing is -1.
    assert labels_zero[4] == -1
    assert labels_zero[3] == labels_zero[5]
    assert len({labels_zero[0], labels_zero[1], labels_zero[2], labels_zero[3]}) == 4

    labels_one = find_phash_clusters(values, 1)
    # 0b01 is within distance 1 of both 0b00 and 0b11, connecting them transitively.
    assert labels_one[0] == labels_one[1] == labels_one[2]
    assert labels_one[3] != labels_one[0]
    # 0 and 0b11 are distance 2 apart, so they stay separate at threshold 1.
    assert find_phash_clusters([0, 0b11], 1)[0] != find_phash_clusters([0, 0b11], 1)[1]

    with pytest.raises(ValueError):
        find_phash_clusters(values, 65)
    with pytest.raises(ValueError):
        find_phash_clusters(values, -1)
    assert find_phash_clusters([], 4).tolist() == []


def test_find_sha_groups_and_phash_cluster_frame() -> None:
    frame = pd.DataFrame(
        [
            _row("healthy/a.png", "healthy", "sha1", phash_to_hex(0)),
            _row("healthy/b.png", "healthy", "sha1", phash_to_hex(1)),
            _row("monilia/c.png", "monilia", "sha2", phash_to_hex(3)),
            _row("monilia/d.png", "monilia", "sha3", phash_to_hex(3)),
        ]
    )
    sha_groups = find_sha_groups(frame)
    assert len(sha_groups) == 1
    assert sha_groups.iloc[0]["count"] == 2
    assert sha_groups.iloc[0]["class_count"] == 1
    clusters = phash_cluster_frame(frame, threshold=1)
    assert clusters["size"].sum() == 4
    assert "monilia" in clusters.iloc[0]["classes"] or any("monilia" in c for c in clusters["classes"])
    any_multi = clusters[clusters["size"] > 1]
    assert len(any_multi) >= 1
    sensitivity = phash_sensitivity(frame, (0, 1, 2))
    assert set(sensitivity) == {"0", "1", "2"}
    assert sensitivity["1"]["clusters_total"] <= sensitivity["0"]["clusters_total"]


def test_build_clean_manifest_exact_duplicates_same_and_cross_label(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    base = write_structured_image(raw / "healthy" / "b_same.png", seed=11, size=(64, 64))
    raw_dup = raw / "healthy" / "a_same_dup.png"
    raw_dup.write_bytes(base.read_bytes())
    conflict = raw / "monilia" / "conflict.png"
    conflict.parent.mkdir(parents=True, exist_ok=True)
    conflict.write_bytes(base.read_bytes())
    write_noise_image(raw / "healthy" / "unique.png", seed=111, size=(64, 64))
    write_noise_image(raw / "black_pod_rot" / "unique.png", seed=222, size=(64, 64))
    write_noise_image(raw / "monilia" / "unique.png", seed=333, size=(64, 64))

    audit = audit_dataset(raw)
    clean, excluded = build_clean_manifest(audit, phash_threshold=4)
    # Three identical files across two classes => all three are label_conflict.
    conflict_paths = set(excluded.loc[excluded["reason"] == "label_conflict", "rel_path"])
    assert conflict_paths == {"healthy/b_same.png", "healthy/a_same_dup.png", "monilia/conflict.png"}
    assert not conflict_paths & set(clean["rel_path"])
    assert len(clean) == 3
    assert set(clean["class_name"]) == {"healthy", "black_pod_rot", "monilia"}


def test_build_clean_manifest_same_label_exact_and_near_duplicates(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    base = write_structured_image(raw / "healthy" / "duplicate.png", seed=21, size=(96, 96))
    raw_dup = raw / "healthy" / "exact_copy.png"
    raw_dup.write_bytes(base.read_bytes())
    # Near duplicate: downscaled copy (smaller resolution => base stays canonical)
    # with a tiny pixel perturbation keeps pHash within threshold 4.
    with Image.open(base) as image:
        small = image.resize((48, 48), Image.Resampling.LANCZOS)
        array = np.asarray(small).copy()
    array[5, 5, 1] = np.uint8((int(array[5, 5, 1]) + 1) % 256)
    near = raw / "healthy" / "near.png"
    Image.fromarray(array, mode="RGB").save(near, format="PNG")
    write_noise_image(raw / "black_pod_rot" / "unique.png", seed=444, size=(64, 64))
    write_noise_image(raw / "monilia" / "unique.png", seed=555, size=(64, 64))

    audit = audit_dataset(raw)
    clean, excluded = build_clean_manifest(audit, phash_threshold=4)
    reasons = excluded.set_index("rel_path")["reason"].to_dict()
    assert reasons.get("healthy/exact_copy.png") == "exact_duplicate"
    assert reasons.get("healthy/near.png") == "near_duplicate"
    assert "healthy/duplicate.png" in set(clean["rel_path"])
    canonical = excluded.loc[excluded["rel_path"] == "healthy/near.png", "canonical_rel_path"].iloc[0]
    assert canonical == "healthy/duplicate.png"
    assert len(clean) == 3
    assert excluded["canonical_rel_path"].isna().sum() == 0


def test_build_clean_manifest_canonical_selection_is_deterministic() -> None:
    frame = pd.DataFrame(
        [
            _row("healthy/z_small.png", "healthy", "shaX", phash_to_hex(0), width=32, height=32, file_size=5000),
            _row("healthy/a_large.png", "healthy", "shaX", phash_to_hex(0), width=64, height=64, file_size=1000),
            _row("healthy/b_large_bigger_file.png", "healthy", "shaX", phash_to_hex(0), width=64, height=64, file_size=2000),
            _row("monilia/other.png", "monilia", "shaY", phash_to_hex((1 << 64) - 1)),
        ]
    )
    clean, excluded = build_clean_manifest(frame, phash_threshold=4)
    assert list(clean["rel_path"]) == ["healthy/b_large_bigger_file.png", "monilia/other.png"]
    duplicates = excluded.set_index("rel_path")
    assert duplicates.loc["healthy/z_small.png", "reason"] == "exact_duplicate"
    assert duplicates.loc["healthy/a_large.png", "canonical_rel_path"] == "healthy/b_large_bigger_file.png"
    # Re-running on shuffled input yields the same survivors/exclusions.
    clean_again, excluded_again = build_clean_manifest(frame.sample(frac=1.0, random_state=3), phash_threshold=4)
    assert sorted(clean_again["rel_path"]) == sorted(clean["rel_path"])
    assert sorted(excluded_again["rel_path"]) == sorted(excluded["rel_path"])
    assert excluded_again.set_index("rel_path")["reason"].to_dict() == duplicates["reason"].to_dict()


def test_build_clean_manifest_tie_breaks_by_smallest_path() -> None:
    frame = pd.DataFrame(
        [
            _row("healthy/b.png", "healthy", "shaT", phash_to_hex(0), width=64, height=64, file_size=1000),
            _row("healthy/a.png", "healthy", "shaT", phash_to_hex(0), width=64, height=64, file_size=1000),
        ]
    )
    clean, excluded = build_clean_manifest(frame, phash_threshold=4)
    assert list(clean["rel_path"]) == ["healthy/a.png"]
    assert excluded.iloc[0]["rel_path"] == "healthy/b.png"


def test_run_audit_pipeline_writes_artifacts_and_is_idempotent(repo_root: Path, tmp_path: Path) -> None:
    raw = make_synthetic_raw(tmp_path / "raw", per_class=6, size=(32, 32), with_groups=True)
    workspace = tmp_path / "ws"
    config = load_config(repo_root / "configs/data.yaml", repo_root=repo_root, require_experiment=False)
    summary = run_audit_pipeline(config, workspace, raw_root=raw)
    manifest_dir = workspace / "manifests"
    for name in (
        "audit_samples.csv",
        "sha_groups.csv",
        "phash_clusters.csv",
        "clean_manifest.csv",
        "excluded.csv",
        "audit_summary.json",
    ):
        assert (manifest_dir / name).exists(), name
    clean = pd.read_csv(manifest_dir / "clean_manifest.csv")
    assert len(clean) == 18
    assert (clean["group_id"].astype(str).str.len() > 0).all()
    # healthy: one nyarko group of 5 + 1 singleton = 2; bpr & monilia: group of 2 + 4 singles = 5 each.
    assert summary["grouping"]["group_count"] == 12
    assert summary["grouping"]["multi_class_group_count"] == 0
    first_bytes = (manifest_dir / "clean_manifest.csv").read_bytes()
    stored_summary = read_json(manifest_dir / "audit_summary.json")
    assert stored_summary["cleaning"]["clean_total"] == 18
    assert stored_summary["grouping"]["group_count"] == summary["grouping"]["group_count"]

    run_audit_pipeline(config, workspace, raw_root=raw)
    assert (manifest_dir / "clean_manifest.csv").read_bytes() == first_bytes
