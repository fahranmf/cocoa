"""Shared helpers for building synthetic datasets, manifests, and configs in tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cocoa_mcsdr.config import (
    default_repo_root,
    load_config,
    load_experiment_config,
    set_dotted,
    validate_config,
)
from cocoa_mcsdr.data.audit import run_audit_pipeline
from cocoa_mcsdr.data.split import run_split_pipeline
from cocoa_mcsdr.utils.io import write_csv_atomic, write_json_atomic

CLASS_NAMES = ["healthy", "black_pod_rot", "monilia"]


def write_noise_image(path: str | Path, seed: int, size: tuple[int, int] = (64, 64)) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    width, height = size
    array = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path, format="PNG")
    return path


def write_structured_image(
    path: str | Path,
    seed: int,
    size: tuple[int, int] = (64, 64),
    background: tuple[int, int, int] | None = None,
) -> Path:
    """Image with shapes and a bit of noise; deterministic per seed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    width, height = size
    if background is None:
        background = tuple(int(v) for v in rng.integers(0, 256, size=3))
    image = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        x1 = int(rng.integers(x0, width + 1))
        y1 = int(rng.integers(y0, height + 1))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        draw.rectangle([x0, y0, x1, y1], fill=color)
    noise = rng.integers(-8, 9, size=(height, width, 3))
    array = np.clip(np.asarray(image, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    Image.fromarray(array, mode="RGB").save(path, format="PNG")
    return path


def make_synthetic_raw(
    root: str | Path,
    per_class: int = 40,
    size: tuple[int, int] = (64, 64),
    with_groups: bool = True,
) -> Path:
    """Create a raw dataset with the three class folders and distinct images.

    With ``with_groups=True`` a few images share a ``nyarko`` base ID so the
    grouping stage produces multi-image groups; all other images are unique.
    """
    root = Path(root)
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in range(per_class):
            seed = (CLASS_NAMES.index(class_name) + 1) * 100000 + index
            if with_groups and class_name == "healthy" and index < 5 and per_class >= 5:
                filename = f"nyarko_batchA_jpg.rf.{index:03d}.png"
            elif with_groups and class_name == "black_pod_rot" and index < 2 and per_class >= 2:
                filename = f"nyarko_batchB_jpg.rf.{index:03d}.png"
            elif with_groups and class_name == "monilia" and index < 2 and per_class >= 2:
                filename = f"nyarko_batchC_jpg.rf.{index:03d}.png"
            else:
                filename = f"ID_{class_name}_{index:04d}_0.png"
            write_noise_image(class_dir / filename, seed=seed, size=size)
    return root


def make_tiny_raw(
    root: str | Path,
    per_class: int = 4,
    size: tuple[int, int] = (64, 64),
) -> Path:
    """Create unique-image raw dataset (all singleton groups) for engine tests."""
    root = Path(root)
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in range(per_class):
            filename = f"ID_{class_name}_{index:04d}_0.png"
            write_noise_image(
                class_dir / filename,
                seed=(class_idx + 1) * 50000 + index,
                size=size,
            )
    return root


def frame_from_raw(
    raw_root: str | Path,
    class_names: list[str] | None = None,
    split: str | None = None,
    group_per_file: bool = True,
) -> pd.DataFrame:
    raw_root = Path(raw_root)
    class_names = class_names or CLASS_NAMES
    rows: list[dict[str, Any]] = []
    for class_idx, class_name in enumerate(class_names):
        for path in sorted((raw_root / class_name).glob("*")):
            if not path.is_file():
                continue
            rel_path = path.relative_to(raw_root).as_posix()
            row = {
                "sample_id": hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:16],
                "rel_path": rel_path,
                "class_name": class_name,
                "class_idx": class_idx,
                "source": path.name.split("_", 1)[0],
                "group_id": f"g:{rel_path}" if group_per_file else f"g:{class_name}:{path.stem}",
            }
            if split is not None:
                row["split"] = split
            rows.append(row)
    return pd.DataFrame(rows)


def write_manifests(
    workspace: str | Path,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> Path:
    manifest_dir = Path(workspace) / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    train = train.copy()
    val = val.copy()
    test = test.copy()
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"
    write_csv_atomic(manifest_dir / "train.csv", train)
    write_csv_atomic(manifest_dir / "val.csv", val)
    write_csv_atomic(manifest_dir / "test.csv", test)
    write_csv_atomic(manifest_dir / "clean_manifest.csv", pd.concat([train, val, test], ignore_index=True))
    write_json_atomic(manifest_dir / "dummy_summary.json", {"note": "test manifests"})
    return manifest_dir


def make_raw_manifests(
    tmp_path: str | Path,
    per_class_train: int = 4,
    per_class_val: int = 2,
    per_class_test: int = 2,
    size: tuple[int, int] = (64, 64),
) -> tuple[Path, Path]:
    """Create raw images and explicit train/val/test manifests in tmp workspace."""
    tmp_path = Path(tmp_path)
    raw_root = tmp_path / "raw"
    total_per_class = per_class_train + per_class_val + per_class_test
    make_tiny_raw(raw_root, per_class=total_per_class, size=size)
    frame = frame_from_raw(raw_root)
    train_parts, val_parts, test_parts = [], [], []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        subset = frame[frame["class_name"] == class_name].reset_index(drop=True)
        train_parts.append(subset.iloc[:per_class_train])
        val_parts.append(subset.iloc[per_class_train : per_class_train + per_class_val])
        test_parts.append(
            subset.iloc[per_class_train + per_class_val : per_class_train + per_class_val + per_class_test]
        )
    workspace = tmp_path / "ws"
    write_manifests(
        workspace,
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )
    return raw_root, workspace


def make_config(
    experiment: str = "e1_mobilenetv2",
    *,
    image_size: int = 64,
    batch_size: int = 8,
    epochs: int = 1,
    num_workers: int = 0,
    pretrained: bool = False,
    repo_root: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Load an experiment config and apply fast synthetic-data overrides."""
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    config = load_experiment_config(root / "configs" / "experiments" / f"{experiment}.yaml", repo_root=root)
    config = set_dotted(config, "model.pretrained", bool(pretrained))
    config = set_dotted(config, "data.num_workers", int(num_workers))
    config = set_dotted(config, "data.image_size", int(image_size))
    config = set_dotted(config, "training.batch_size", int(batch_size))
    config = set_dotted(config, "training.epochs", int(epochs))
    config = set_dotted(config, "training.amp", False)
    if overrides:
        for key, value in overrides.items():
            config = set_dotted(config, key, value)
    if validate:
        validate_config(config, require_experiment=True)
    return config


def run_audit_and_split(
    raw_root: str | Path,
    workspace: str | Path,
    repo_root: str | Path | None = None,
    require_valid_split: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    data_config = load_config(root / "configs" / "data.yaml", repo_root=root, require_experiment=False)
    audit_summary = run_audit_pipeline(data_config, workspace, raw_root=raw_root)
    try:
        split_summary = run_split_pipeline(data_config, workspace)
    except Exception:
        if require_valid_split:
            raise
        split_summary = {}
    return audit_summary, split_summary
