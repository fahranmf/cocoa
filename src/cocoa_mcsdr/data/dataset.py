"""Manifest-backed dataset and deterministic DataLoader builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from cocoa_mcsdr.config import EXPECTED_CLASS_NAMES
from cocoa_mcsdr.data.transforms import build_eval_transform, build_train_transform
from cocoa_mcsdr.utils.seed import make_generator, seed_worker


class CocoaDataset(Dataset):
    """Read images directly from the raw dataset using a manifest CSV/DataFrame."""

    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        raw_root: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        class_names: Sequence[str] = EXPECTED_CLASS_NAMES,
        limit: int | None = None,
    ) -> None:
        if isinstance(manifest, pd.DataFrame):
            frame = manifest.copy()
        else:
            manifest_path = Path(manifest)
            if not manifest_path.exists():
                raise FileNotFoundError(f"Manifest not found: {manifest_path}")
            frame = pd.read_csv(manifest_path)
        required = {"sample_id", "rel_path", "class_idx"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        if limit is not None:
            frame = frame.head(int(limit)).copy()
        if frame.empty:
            raise ValueError("Manifest is empty")
        self.frame = frame.reset_index(drop=True)
        self.raw_root = Path(raw_root)
        self.transform = transform if transform is not None else build_eval_transform()
        self.class_names = list(class_names)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.frame.iloc[index]
        sample_id = str(row["sample_id"])
        rel_path = str(row["rel_path"])
        image_path = self.raw_root / Path(rel_path)
        try:
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                tensor = self.transform(image)
        except Exception as exc:  # noqa: BLE001 - add sample context
            raise RuntimeError(f"Failed to load image for sample {sample_id}: {image_path}") from exc
        return tensor, int(row["class_idx"]), sample_id


def _as_frame(manifest: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(manifest, pd.DataFrame):
        return manifest.copy()
    path = Path(manifest)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return pd.read_csv(path)


def stratified_limit_frame(frame: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """Deterministically take ``limit`` rows while covering every present class.

    Used for smoke-test subsets (``training.limit_train``/``limit_val``) so every
    class keeps a positive count for class weights and criterion construction.
    Rows are picked round-robin by class in manifest order; when ``limit`` is
    None or covers the whole frame, the frame is returned unchanged.
    """
    if limit is None:
        return frame
    limit = int(limit)
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if limit >= len(frame):
        return frame.copy()
    if "class_idx" not in frame.columns:
        return frame.head(limit).copy().reset_index(drop=True)
    working = frame.reset_index(drop=True)
    class_values = sorted(working["class_idx"].astype(int).unique().tolist())
    if limit < len(class_values):
        return working.head(limit).copy()
    buckets = {
        class_value: working[working["class_idx"].astype(int) == class_value]
        for class_value in class_values
    }
    positions: list[int] = []
    rank = 0
    while len(positions) < limit:
        added = False
        for class_value in class_values:
            bucket = buckets[class_value]
            if rank < len(bucket):
                positions.append(int(bucket.index[rank]))
                added = True
                if len(positions) >= limit:
                    break
        if not added:
            break
        rank += 1
    return working.iloc[positions].reset_index(drop=True)


def build_dataloaders(
    train_manifest: str | Path | pd.DataFrame,
    val_manifest: str | Path | pd.DataFrame,
    raw_root: str | Path,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 42,
    image_size: int = 224,
    class_names: Sequence[str] = EXPECTED_CLASS_NAMES,
    limit_train: int | None = None,
    limit_val: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_frame = _as_frame(train_manifest)
    val_frame = _as_frame(val_manifest)
    if limit_train is not None:
        train_frame = stratified_limit_frame(train_frame, int(limit_train))
    if limit_val is not None:
        val_frame = stratified_limit_frame(val_frame, int(limit_val))
    train_dataset = CocoaDataset(
        train_frame,
        raw_root,
        transform=build_train_transform(image_size),
        class_names=class_names,
    )
    val_dataset = CocoaDataset(
        val_frame,
        raw_root,
        transform=build_eval_transform(image_size),
        class_names=class_names,
    )
    train_generator = make_generator(seed)
    val_generator = make_generator(seed + 1)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=train_generator,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=val_generator,
        persistent_workers=False,
    )
    return train_loader, val_loader


def build_eval_loader(
    manifest: str | Path | pd.DataFrame,
    raw_root: str | Path,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 42,
    image_size: int = 224,
    class_names: Sequence[str] = EXPECTED_CLASS_NAMES,
    limit: int | None = None,
) -> DataLoader:
    dataset = CocoaDataset(
        manifest,
        raw_root,
        transform=build_eval_transform(image_size),
        class_names=class_names,
        limit=limit,
    )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=make_generator(seed + 1),
        persistent_workers=False,
    )
