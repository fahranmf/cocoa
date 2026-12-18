from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import CLASS_NAMES

from cocoa_mcsdr.config import load_config
from cocoa_mcsdr.data.audit import parse_source
from cocoa_mcsdr.data.grouping import (
    assign_group_ids,
    parse_timestamp,
    parse_timestamp_info,
    summarize_groups,
)
from cocoa_mcsdr.data.split import (
    SplitError,
    compute_targets,
    run_split_pipeline,
    split_frame,
    validate_split,
)
from cocoa_mcsdr.utils.io import manifest_checksums, read_json, sha256_file, write_csv_atomic


def _frame(items: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for index, (rel_path, class_name) in enumerate(items):
        rows.append(
            {
                "sample_id": f"s{index:04d}",
                "rel_path": rel_path,
                "class_name": class_name,
                "class_idx": CLASS_NAMES.index(class_name),
                "source": parse_source(Path(rel_path).name),
                "sha256": f"sha{index}",
                "phash": "0" * 16,
                "width": 64,
                "height": 64,
                "file_size": 100 + index,
                "readable": True,
                "error": None,
            }
        )
    return pd.DataFrame(rows)


def test_parse_timestamp_three_patterns_and_unknown() -> None:
    assert parse_timestamp("bryan_IMG_20240720_125436.jpg") == datetime(2024, 7, 20, 12, 54, 36)
    assert parse_timestamp("bryan_Image 2024-07-20 12.54.36.jpg") == datetime(2024, 7, 20, 12, 54, 36)
    assert parse_timestamp("monilia_m3_IMG_20240720_125436.jpg") == datetime(2024, 7, 20, 12, 54, 36)
    assert parse_timestamp("bryan_Image 2024-07-20 8.05.09.jpg") == datetime(2024, 7, 20, 8, 5, 9)
    assert parse_timestamp("nyarko_abc_jpg.rf.1.jpg") is None
    info = parse_timestamp_info("monilia_m3_IMG_20240720_125436.jpg")
    assert info is not None and info[1] == "monilia_m3_IMG"


def test_bryan_sessions_respect_10_minute_gap_and_form_multi_class_group() -> None:
    items = [
        ("healthy/bryan_IMG_20240720_125436.jpg", "healthy"),
        ("monilia/bryan_IMG_20240720_125600.jpg", "monilia"),
        ("healthy/bryan_IMG_20240720_130600.jpg", "healthy"),  # exactly 10:00 after 12:56:00
        ("black_pod_rot/bryan_IMG_20240720_131601.jpg", "black_pod_rot"),  # 10:01 after 13:06:00
    ]
    assigned = assign_group_ids(_frame(items), session_gap_minutes=10.0)
    groups = assigned["group_id"].tolist()
    assert groups[0] == groups[1] == groups[2] == "bryan:bryan_IMG:20240720T125436"
    assert groups[3] == "bryan:bryan_IMG:20240720T131601"
    assert groups[3] != groups[0]
    summary = summarize_groups(assigned)
    assert summary["group_count"] == 2
    assert summary["multi_class_group_count"] == 1
    assert summary["multi_class_groups"] == ["bryan:bryan_IMG:20240720T125436"]
    first = summary["top_groups"][0]
    assert first["size"] == 3 and first["classes"] == "healthy,monilia"


def test_timestamp_assignment_sorts_before_applying_gaps() -> None:
    items = [
        ("healthy/bryan_IMG_20240720_130600.jpg", "healthy"),
        ("healthy/bryan_IMG_20240720_125436.jpg", "healthy"),
        ("healthy/bryan_IMG_20240720_125500.jpg", "healthy"),
    ]
    assigned = assign_group_ids(_frame(items), session_gap_minutes=10.0)
    # 12:54:36 and 12:55:00 form a session; 13:06:00 is > 10 minutes after 12:55:00.
    assert assigned["group_id"].nunique() == 2
    assert assigned.loc[1, "group_id"] == assigned.loc[2, "group_id"]
    assert assigned.loc[0, "group_id"] != assigned.loc[1, "group_id"]
    assert assigned.loc[0, "group_id"] == "bryan:bryan_IMG:20240720T130600"


def test_bryan_image_and_monilia_sessions() -> None:
    image_items = [
        ("healthy/bryan_Image 2024-07-21 08.00.00.jpg", "healthy"),
        ("healthy/bryan_Image 2024-07-21 08.10.00.jpg", "healthy"),
        ("healthy/bryan_Image 2024-07-21 08.20.01.jpg", "healthy"),
    ]
    assigned = assign_group_ids(_frame(image_items), session_gap_minutes=10.0)
    assert assigned.loc[0, "group_id"] == assigned.loc[1, "group_id"]
    assert assigned.loc[2, "group_id"] != assigned.loc[0, "group_id"]
    assert str(assigned.loc[0, "group_id"]).startswith("bryan:bryan_Image:20240721T080000")

    monilia_items = [
        ("monilia/monilia_m3_IMG_20240720_090000.jpg", "monilia"),
        ("monilia/monilia_m3_IMG_20240720_090500.jpg", "monilia"),
        ("monilia/monilia_m3_IMG_20240720_091501.jpg", "monilia"),
    ]
    assigned = assign_group_ids(_frame(monilia_items), session_gap_minutes=10.0)
    assert assigned.loc[0, "group_id"] == assigned.loc[1, "group_id"]
    assert assigned.loc[2, "group_id"] != assigned.loc[1, "group_id"]
    assert assigned.loc[0, "group_id"] == "monilia:monilia_m3_IMG:20240720T090000"


def test_static_base_ids_and_uuid_singletons() -> None:
    items = [
        ("healthy/nyarko_abc123_jpg.rf.aaa.jpg", "healthy"),
        ("healthy/nyarko_abc123_jpg.rf.bbb.jpg", "healthy"),
        ("healthy/nyarko_other_jpg.rf.ccc.jpg", "healthy"),
        ("healthy/cocoa3_xyz_jpg.rf.1.jpg", "healthy"),
        ("healthy/cocoa3_xyz_jpg.rf.2.jpg", "healthy"),
        ("healthy/serrano_leaf_01.jpg", "healthy"),
        ("healthy/serrano_leaf_02.jpg", "healthy"),
        ("healthy/ID_base7_1.jpg", "healthy"),
        ("healthy/ID_base7_2.jpg", "healthy"),
    ]
    assigned = assign_group_ids(_frame(items))
    groups = assigned["group_id"].tolist()
    assert groups[0] == groups[1] == "nyarko:abc123"
    assert groups[2] == "nyarko:other"
    assert groups[3] == groups[4] == "cocoa3:xyz"
    assert groups[5] == groups[6] == "serrano:leaf"
    assert groups[7] == groups[8] == "ID:base7"

    uuid_items = [
        ("healthy/0001a1b2-3c4d-4e5f-8a9b-0c1d2e3f4a5b.jpg", "healthy"),
        ("healthy/9f8e7d6c-5b4a-4321-8765-abcdefabcdef.jpg", "healthy"),
        ("bryan/unknown_pattern_file.jpg", "healthy"),
    ]
    assigned_uuid = assign_group_ids(_frame(uuid_items))
    assert assigned_uuid["group_id"].nunique() == 3
    assert assigned_uuid.loc[0, "group_id"] == "unknown:0001a1b2-3c4d-4e5f-8a9b-0c1d2e3f4a5b"
    summary = summarize_groups(assigned_uuid)
    assert summary["group_count"] == 3
    assert summary["singleton_groups"] == 3
    assert summary["largest_group_size"] == 1


def test_summarize_groups_empty_and_source_distribution() -> None:
    empty = summarize_groups(pd.DataFrame(columns=["group_id", "class_name", "sample_id", "rel_path"]))
    assert empty["group_count"] == 0
    assert empty["singleton_groups"] == 0
    items = [
        ("healthy/nyarko_abc_jpg.rf.1.jpg", "healthy"),
        ("healthy/nyarko_abc_jpg.rf.2.jpg", "healthy"),
        ("healthy/ID_x_1.jpg", "healthy"),
        ("healthy/ID_y_1.jpg", "healthy"),
    ]
    summary = summarize_groups(assign_group_ids(_frame(items)))
    assert summary["group_count"] == 3
    assert summary["singleton_groups"] == 2
    assert summary["largest_group_size"] == 2
    assert summary["groups_per_source"] == {"ID": 2, "nyarko": 1}
    assert summary["group_size_distribution"] == {"1": 2, "2": 1}


def test_compute_targets_largest_remainder() -> None:
    targets = compute_targets([100, 50, 25], [0.70, 0.15, 0.15])
    assert targets["train"] == {0: 70, 1: 35, 2: 17}
    assert targets["val"] == {0: 15, 1: 8, 2: 4}
    assert targets["test"] == {0: 15, 1: 7, 2: 4}
    for class_id, total in enumerate([100, 50, 25]):
        assert sum(targets[split][class_id] for split in ("train", "val", "test")) == total
    mapping = compute_targets({2: 25, 0: 100, 1: 50}, [0.7, 0.15, 0.15])
    assert mapping == targets


def _split_frame(class_counts: tuple[int, int, int] = (100, 60, 40)) -> pd.DataFrame:
    rows: list[dict] = []
    counters = [0, 0, 0]

    def add(class_idx: int, group_id: str | None = None) -> None:
        index = counters[class_idx]
        counters[class_idx] += 1
        rel_path = f"{CLASS_NAMES[class_idx]}/img_{index:04d}.png"
        rows.append(
            {
                "sample_id": rel_path,
                "rel_path": rel_path,
                "class_name": CLASS_NAMES[class_idx],
                "class_idx": class_idx,
                "source": f"src{class_idx}",
                "group_id": group_id or f"single_{class_idx}_{index}",
            }
        )

    # Three multi-class groups (2 healthy, 1 bpr, 1 monilia each).
    for group_index in range(3):
        group_id = f"multi_{group_index}"
        add(0, group_id)
        add(0, group_id)
        add(1, group_id)
        add(2, group_id)
    for class_idx, total in enumerate(class_counts):
        group_index = 0
        while total - counters[class_idx] >= 16:
            group_id = f"grp_{class_idx}_{group_index}"
            for _ in range(4):
                add(class_idx, group_id)
            group_index += 1
        while counters[class_idx] < total:
            add(class_idx)
    return pd.DataFrame(rows)


def test_split_is_group_disjoint_and_within_tolerances() -> None:
    frame = _split_frame((100, 60, 40))
    manifest, summary = split_frame(frame, CLASS_NAMES, ratios=[0.7, 0.15, 0.15], seed=42)
    assert summary["valid"] is True, summary["errors"]
    assert summary["errors"] == []
    assert manifest["group_id"].nunique() == frame["group_id"].nunique()
    group_splits = manifest.groupby("group_id")["split"].nunique()
    assert int(group_splits.max()) == 1
    assert set(manifest["split"]) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        assert set(manifest.loc[manifest["split"] == split, "class_idx"]) == {0, 1, 2}
    assert abs(summary["split_percentages"]["train"] - 70.0) <= 2.0
    assert abs(summary["split_percentages"]["val"] - 15.0) <= 2.0
    assert abs(summary["split_percentages"]["test"] - 15.0) <= 2.0
    for class_name in CLASS_NAMES:
        for split in ("train", "val", "test"):
            assert abs(summary["per_class_deviation_pp"][class_name][split]) <= 5.0
    # Large multi-class groups stay intact and their samples land in the same split.
    multi = manifest[manifest["group_id"].str.startswith("multi_")]
    assert multi.groupby("group_id")["split"].nunique().max() == 1
    # Source distribution is reported for every source.
    assert set(summary["source_distribution"]) == {"src0", "src1", "src2"}


def test_split_is_deterministic_for_same_seed_and_valid_for_other_seeds() -> None:
    frame = _split_frame((100, 60, 40))
    first, summary_first = split_frame(frame, CLASS_NAMES, seed=42)
    second, summary_second = split_frame(frame, CLASS_NAMES, seed=42)
    assert first["split"].tolist() == second["split"].tolist()
    assert summary_first["split_counts"] == summary_second["split_counts"]
    for seed in (7, 123, 2024):
        manifest, summary = split_frame(frame, CLASS_NAMES, seed=seed)
        assert summary["valid"] is True, (seed, summary["errors"])
        assert manifest.groupby("group_id")["split"].nunique().max() == 1


def test_split_handles_imbalance_within_tolerance() -> None:
    frame = _split_frame((200, 120, 40))
    manifest, summary = split_frame(frame, CLASS_NAMES, seed=42)
    assert summary["valid"] is True, summary["errors"]
    for class_name, expected in (("healthy", 200), ("black_pod_rot", 120), ("monilia", 40)):
        assert sum(summary["per_class_counts"][class_name].values()) == expected
        for deviation in summary["per_class_deviation_pp"][class_name].values():
            assert abs(deviation) <= 5.0 + 1e-9
    # The minority class still has every split populated.
    monilia = manifest[manifest["class_name"] == "monilia"]
    assert set(monilia["split"]) == {"train", "val", "test"}


def test_validate_split_detects_leakage_missing_classes_and_tolerance_failures() -> None:
    rows: list[dict] = []
    for class_idx in range(3):
        for j in range(10):
            if j < 7:
                split = "train"
            elif j < 9:
                split = "val"
            else:
                split = "test"
            rows.append(
                {
                    "sample_id": f"s{class_idx}_{j}",
                    "class_idx": class_idx,
                    "group_id": f"g{class_idx}_{j}",
                    "source": "src",
                    "split": split,
                }
            )
    base = pd.DataFrame(rows)
    ok = validate_split(base, CLASS_NAMES, [0.7, 0.15, 0.15], tolerance_total_pp=5.0, tolerance_class_pp=10.0)
    assert ok["valid"] is True, ok["errors"]

    leaked = base.copy()
    leaked.loc[leaked["sample_id"] == "s0_9", "group_id"] = "g0_0"  # same group in train and test
    leak_report = validate_split(leaked, CLASS_NAMES, [0.7, 0.15, 0.15], 10.0, 20.0)
    assert leak_report["valid"] is False
    assert any("groups appear in multiple splits" in error for error in leak_report["errors"])
    assert leak_report["leaking_groups"] == ["g0_0"]

    missing_class = base.copy()
    missing_class.loc[missing_class["class_idx"] == 2, "split"] = "train"  # monilia gone from val/test
    missing_report = validate_split(missing_class, CLASS_NAMES, [0.7, 0.15, 0.15], 10.0, 20.0)
    assert missing_report["valid"] is False
    assert any("missing from split 'val'" in error for error in missing_report["errors"])

    skewed = base.copy()
    skewed["split"] = ["train"] * 25 + ["val"] * 3 + ["test"] * 2
    skewed_report = validate_split(skewed, CLASS_NAMES, [0.7, 0.15, 0.15], 2.0, 5.0)
    assert skewed_report["valid"] is False
    assert any("deviates" in error for error in skewed_report["errors"])
    assert abs(skewed_report["total_deviation_pp"]["train"] - (100 * 25 / 30 - 70)) < 1e-6


def test_run_split_pipeline_writes_manifests_and_checksums(repo_root: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    manifest_dir = workspace / "manifests"
    manifest_dir.mkdir(parents=True)
    frame = _split_frame((120, 80, 60))
    write_csv_atomic(manifest_dir / "clean_manifest.csv", frame)
    config = load_config(repo_root / "configs/data.yaml", repo_root=repo_root, require_experiment=False)
    summary = run_split_pipeline(config, workspace)
    assert summary["valid"] is True
    assert summary["config"]["split_seed"] == 42
    assert summary["config"]["split_ratio"] == [0.7, 0.15, 0.15]
    for name in ("train.csv", "val.csv", "test.csv"):
        assert (manifest_dir / name).exists()
    split_frames = {name: pd.read_csv(manifest_dir / f"{name}.csv") for name in ("train", "val", "test")}
    assert sum(len(frame_) for frame_ in split_frames.values()) == len(frame)
    for name, split_frame_df in split_frames.items():
        assert set(split_frame_df["split"]) == {name}
        assert not (set(split_frame_df["group_id"]) & set(
            pd.concat([f for k, f in split_frames.items() if k != name])["group_id"]
        ))
    checksums = summary["checksums"]
    for name in ("clean_manifest.csv", "train.csv", "val.csv", "test.csv"):
        assert checksums[name] == sha256_file(manifest_dir / name)
    stored = read_json(manifest_dir / "split_summary.json")
    assert stored["checksums"] == checksums
    assert stored["total"] == len(frame)

    second = run_split_pipeline(config, workspace)
    assert second["checksums"] == checksums
    assert manifest_checksums(manifest_dir) == checksums


def test_run_split_pipeline_fails_loudly_when_tolerance_impossible(repo_root: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    manifest_dir = workspace / "manifests"
    manifest_dir.mkdir(parents=True)
    rows = []
    for class_idx, count in enumerate((10, 10, 10)):
        for index in range(count):
            rel_path = f"{CLASS_NAMES[class_idx]}/{index}.png"
            rows.append(
                {
                    "sample_id": rel_path,
                    "rel_path": rel_path,
                    "class_name": CLASS_NAMES[class_idx],
                    "class_idx": class_idx,
                    "source": "test",
                    "group_id": "one_giant_group",
                }
            )
    write_csv_atomic(manifest_dir / "clean_manifest.csv", pd.DataFrame(rows))
    config = load_config(repo_root / "configs/data.yaml", repo_root=repo_root, require_experiment=False)
    with pytest.raises(SplitError, match="Split validation failed"):
        run_split_pipeline(config, workspace)
    stored = read_json(manifest_dir / "split_summary.json")
    assert stored["valid"] is False
    assert stored["errors"]
    assert not (manifest_dir / "train.csv").exists()
