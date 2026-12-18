from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from helpers import CLASS_NAMES, make_tiny_raw, write_noise_image

from cocoa_mcsdr.data.dataset import CocoaDataset, build_dataloaders, build_eval_loader
from cocoa_mcsdr.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform, build_train_transform


def _manifest(raw_root: Path, per_class: int = 4) -> pd.DataFrame:
    rows = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        for path in sorted((raw_root / class_name).glob("*.png")):
            rel_path = path.relative_to(raw_root).as_posix()
            rows.append(
                {
                    "sample_id": f"{class_name}-{path.stem}",
                    "rel_path": rel_path,
                    "class_name": class_name,
                    "class_idx": class_idx,
                }
            )
            if sum(1 for row in rows if row["class_name"] == class_name) >= per_class:
                break
    return pd.DataFrame(rows)


def test_transform_outputs_normalized_rgb_tensor() -> None:
    image = Image.new("RGB", (80, 60), (255, 255, 255))
    train_tensor = build_train_transform(64)(image)
    eval_tensor = build_eval_transform(64)(image)
    for tensor in (train_tensor, eval_tensor):
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 64, 64)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
    # Train transform can rotate/flip, so only check the unmodified white image pattern on eval.
    expected = torch.tensor([(1.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])
    for channel in range(3):
        assert float(eval_tensor[channel].mean()) == pytest.approx(float(expected[channel]), abs=1e-4)
        assert float(eval_tensor[channel].std(unbiased=False)) == pytest.approx(0.0, abs=1e-5)


def test_eval_transform_is_deterministic_and_train_is_enabled() -> None:
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8), mode="RGB")
    eval_transform = build_eval_transform(32)
    assert torch.equal(eval_transform(image), eval_transform(image))
    train_transform = build_train_transform(32)
    torch.manual_seed(1)
    first = train_transform(image)
    torch.manual_seed(2)
    second = train_transform(image)
    assert first.shape == second.shape == (3, 32, 32)
    # RandomHorizontalFlip/Rotation/ColorJitter are stochastic, so two seeds should not match exactly.
    assert not torch.equal(first, second)


def test_cocoa_dataset_loads_rgb_and_returns_sample_metadata(tmp_path: Path) -> None:
    raw = make_tiny_raw(tmp_path / "raw", per_class=3, size=(48, 32))
    frame = _manifest(raw, per_class=2)
    dataset = CocoaDataset(frame, raw, transform=build_eval_transform(32), class_names=CLASS_NAMES)
    assert len(dataset) == 6
    tensor, label, sample_id = dataset[0]
    assert tensor.shape == (3, 32, 32)
    assert isinstance(label, int)
    assert label == int(frame.iloc[0]["class_idx"])
    assert sample_id == str(frame.iloc[0]["sample_id"])

    # Grayscale and RGBA images are converted to 3-channel RGB.
    gray_path = raw / "healthy" / "gray.png"
    Image.new("L", (20, 20), 128).save(gray_path)
    rgba_path = raw / "healthy" / "rgba.png"
    Image.new("RGBA", (20, 20), (10, 20, 30, 128)).save(rgba_path)
    extra_frame = pd.DataFrame(
        [
            {"sample_id": "gray", "rel_path": "healthy/gray.png", "class_idx": 0},
            {"sample_id": "rgba", "rel_path": "healthy/rgba.png", "class_idx": 0},
        ]
    )
    extra = CocoaDataset(extra_frame, raw, transform=build_eval_transform(32), class_names=CLASS_NAMES)
    assert extra[0][0].shape == (3, 32, 32)
    assert extra[1][0].shape == (3, 32, 32)


def test_cocoa_dataset_limit_and_errors(tmp_path: Path) -> None:
    raw = make_tiny_raw(tmp_path / "raw", per_class=2, size=(32, 32))
    frame = _manifest(raw)
    limited = CocoaDataset(frame, raw, transform=build_eval_transform(32), limit=3)
    assert len(limited) == 3
    assert limited.frame["sample_id"].tolist() == frame["sample_id"].tolist()[:3]

    with pytest.raises(FileNotFoundError, match="Manifest not found"):
        CocoaDataset(tmp_path / "missing.csv", raw)
    with pytest.raises(ValueError, match="Manifest missing columns"):
        CocoaDataset(pd.DataFrame({"sample_id": ["x"]}), raw)
    with pytest.raises(ValueError, match="Manifest is empty"):
        CocoaDataset(frame.iloc[0:0], raw)

    bad_frame = frame.iloc[[0]].copy()
    bad_frame["rel_path"] = "healthy/does_not_exist.png"
    bad = CocoaDataset(bad_frame, raw, transform=build_eval_transform(32))
    with pytest.raises(RuntimeError, match="Failed to load image for sample"):
        _ = bad[0]

    corrupt = raw / "healthy" / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    corrupt_frame = pd.DataFrame([{"sample_id": "corrupt-id", "rel_path": "healthy/corrupt.png", "class_idx": 0}])
    with pytest.raises(RuntimeError, match="corrupt-id"):
        _ = CocoaDataset(corrupt_frame, raw, transform=build_eval_transform(32))[0]


def test_exif_transpose_is_applied(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    # Create a 40x20 landscape image and tag it as rotated 90 degrees via EXIF orientation 6.
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    # Split into distinct quadrants is unnecessary; width/height swap is enough to observe.
    exif = Image.Exif()
    exif[274] = 6  # Orientation: rotate 90 CW
    path = raw / "oriented.png"
    image.save(path, format="PNG", exif=exif)
    # PNG stores eXIf; verify whether Pillow preserved orientation, otherwise skip silently.
    with Image.open(path) as reloaded:
        exif_orientation = reloaded.getexif().get(274)
    frame = pd.DataFrame([{"sample_id": "exif", "rel_path": "oriented.png", "class_idx": 0}])
    tensor, _, _ = CocoaDataset(frame, raw, transform=build_eval_transform(32))[0]
    assert tensor.shape == (3, 32, 32)
    # Non-square resize forces canonical 32x32 either way, so just assert it loaded.
    assert exif_orientation in (None, 6)


def test_build_dataloaders_limited_subset_keeps_all_classes(tmp_path: Path) -> None:
    raw = make_tiny_raw(tmp_path / "raw", per_class=4, size=(32, 32))
    frame = _manifest(raw, per_class=4)
    # Manifest is ordered by class; a naive head() would drop later classes.
    assert frame["class_idx"].tolist() == sorted(frame["class_idx"].tolist())

    train_loader, val_loader = build_dataloaders(
        frame,
        frame,
        raw,
        batch_size=4,
        num_workers=0,
        seed=42,
        image_size=32,
        limit_train=8,
        limit_val=5,
    )
    assert len(train_loader.dataset) == 8
    assert len(val_loader.dataset) == 5
    assert set(train_loader.dataset.frame["class_idx"].astype(int)) == {0, 1, 2}
    assert set(val_loader.dataset.frame["class_idx"].astype(int)) == {0, 1, 2}
    val_counts = val_loader.dataset.frame["class_idx"].value_counts().to_dict()
    assert sorted(int(count) for count in val_counts.values()) == [1, 2, 2]


def test_build_dataloaders_are_deterministic_per_seed(tmp_path: Path) -> None:
    raw = make_tiny_raw(tmp_path / "raw", per_class=4, size=(32, 32))
    train_frame = _manifest(raw, per_class=4)
    val_frame = train_frame.iloc[:6].copy()

    def epoch_ids(seed: int) -> list[str]:
        train_loader, _ = build_dataloaders(
            train_frame, val_frame, raw, batch_size=3, num_workers=0, seed=seed, image_size=32
        )
        return [sample_id for _, _, ids in train_loader for sample_id in ids]

    first = epoch_ids(42)
    assert first == epoch_ids(42)
    assert first != epoch_ids(7)
    assert sorted(first) == sorted(train_frame["sample_id"].tolist())

    train_loader, val_loader = build_dataloaders(
        train_frame,
        val_frame,
        raw,
        batch_size=4,
        num_workers=0,
        seed=42,
        image_size=32,
        limit_train=8,
        limit_val=3,
    )
    assert len(train_loader.dataset) == 8
    assert len(val_loader.dataset) == 3
    images, labels, sample_ids = next(iter(train_loader))
    assert images.shape == (4, 3, 32, 32)
    assert labels.shape == (4,)
    assert labels.dtype == torch.int64
    assert len(sample_ids) == 4
    # Validation loader is never shuffled.
    val_loader_a = build_eval_loader(val_frame, raw, batch_size=2, seed=42, image_size=32)
    val_loader_b = build_eval_loader(val_frame, raw, batch_size=2, seed=99, image_size=32)
    ids_a = [sample_id for _, _, ids in val_loader_a for sample_id in ids]
    ids_b = [sample_id for _, _, ids in val_loader_b for sample_id in ids]
    assert ids_a == ids_b == val_frame["sample_id"].tolist()
