from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from helpers import (
    CLASS_NAMES,
    make_config,
    make_raw_manifests,
    write_manifests,
)

from cocoa_mcsdr.config import ConfigError, canonical_json, load_experiment_config, set_dotted
from cocoa_mcsdr.data.dataset import build_dataloaders
from cocoa_mcsdr.experiments import runner
from cocoa_mcsdr.experiments.registry import (
    RunRegistry,
    compute_code_hash,
    compute_run_fingerprint,
    make_run_id,
    slugify,
)
from cocoa_mcsdr.models.mobilenetv2 import ModelOutput, build_model_from_config
from cocoa_mcsdr.training import engine
from cocoa_mcsdr.training.checkpoint import (
    CHECKPOINT_VERSION,
    load_checkpoint,
    load_training_checkpoint,
    save_checkpoint,
    save_training_checkpoint,
)
from cocoa_mcsdr.training.engine import (
    Criterion,
    NonFiniteLossError,
    build_criterion,
    build_optimizer,
    build_scheduler,
    class_counts_from_frame,
    fit,
    train_one_epoch,
    validate,
)
from cocoa_mcsdr.utils.io import read_json, write_csv_atomic
from cocoa_mcsdr.utils.seed import capture_rng_state, restore_rng_state, set_seed


# ---------------------------------------------------------------------------
# Registry and fingerprints
# ---------------------------------------------------------------------------


def _manifest_checksums() -> dict[str, str]:
    return {"train.csv": "a" * 64, "val.csv": "b" * 64, "test.csv": "c" * 64}


def test_code_hash_tracks_package_sources(tmp_path: Path) -> None:
    code_root = tmp_path / "code"
    package = code_root / "src" / "cocoa_mcsdr"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    first = compute_code_hash(code_root)
    assert len(first) == 64
    assert compute_code_hash(code_root) == first
    (package / "module.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    second = compute_code_hash(code_root)
    assert second != first
    # Bytecode caches are excluded from the hash.
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "module.cpython-310.pyc").write_bytes(b"junk")
    assert compute_code_hash(code_root) == second
    missing = compute_code_hash(tmp_path / "does_not_exist")
    assert len(missing) == 64


def test_fingerprint_and_run_id_sensitivity() -> None:
    config = make_config("e1_mobilenetv2", image_size=32, batch_size=4, epochs=1, pretrained=False)
    checksums = _manifest_checksums()
    code_hash = "d" * 64
    base = compute_run_fingerprint(config, checksums, code_hash, 42)
    assert len(base) == 64
    assert compute_run_fingerprint(copy.deepcopy(config), checksums, code_hash, 42) == base
    assert compute_run_fingerprint(set_dotted(config, "training.lr", 0.5), checksums, code_hash, 42) != base
    assert compute_run_fingerprint(config, {**checksums, "test.csv": "e" * 64}, code_hash, 42) != base
    assert compute_run_fingerprint(config, checksums, "f" * 64, 42) != base
    assert compute_run_fingerprint(config, checksums, code_hash, 43) != base
    # Key order in the config must not affect the fingerprint.
    reordered = {key: config[key] for key in reversed(list(config.keys()))}
    assert compute_run_fingerprint(reordered, checksums, code_hash, 42) == base

    run_id = make_run_id("E1", 42, base)
    assert run_id == f"e1-s42-{base[:8]}"
    assert make_run_id("E1", 123, base) != run_id
    assert make_run_id("E3", 42, base) != run_id
    assert slugify("My Experiment 01") == "my-experiment-01"
    assert slugify("!!!") == "run"


def test_registry_lifecycle_atomic_writes_and_final_rules(repo_root: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    registry = RunRegistry(workspace, code_root=repo_root)
    config = make_config("e1_mobilenetv2", image_size=32, batch_size=4, epochs=1, pretrained=False, repo_root=repo_root)
    checksums = _manifest_checksums()
    context = registry.create_or_load("E1", config, 42, checksums, final=False)
    assert context.run_id.startswith("e1-s42-")
    assert context.run_dir == workspace / "runs" / context.run_id
    assert context.config_path.exists() and context.status_path.exists()
    assert read_json(context.config_path) == json.loads(json.dumps(config))
    status = read_json(context.status_path)
    assert status["run_id"] == context.run_id
    assert status["experiment"] == "E1"
    assert status["seed"] == 42
    assert status["status"] == "pending"
    assert status["final"] is False
    assert status["test_evaluated"] is False
    assert status["test_evaluated_at"] is None
    assert status["fingerprint"] == context.fingerprint
    assert status["manifest_checksums"] == checksums
    assert status["code_hash"] == registry.code_hash
    # Atomic writes must not leave hidden temp files.
    leftovers = [p.name for p in context.run_dir.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []

    context.mark_running()
    status = read_json(context.status_path)
    assert status["status"] == "running"
    assert status["started_at"] is not None
    assert status["finished_at"] is None
    context.update_status(custom_field="hello")
    assert read_json(context.status_path)["custom_field"] == "hello"

    # mark_final is refused while the run is not completed.
    with pytest.raises(RuntimeError, match="completed"):
        context.mark_final()
    with pytest.raises(PermissionError, match="final"):
        context.mark_test_evaluated()

    context.mark_completed()
    status = read_json(context.status_path)
    assert status["status"] == "completed"
    assert status["finished_at"] is not None
    assert status["error"] is None
    run_id_before = context.run_id
    context.mark_final()
    assert context.run_id == run_id_before
    assert read_json(context.status_path)["final"] is True
    context.mark_test_evaluated()
    status = read_json(context.status_path)
    assert status["test_evaluated"] is True
    assert status["test_evaluated_at"] is not None

    # Creating a fresh run with final=True marks it final from the start.
    fresh_config = set_dotted(config, "experiment.id", "E2")
    fresh_config = set_dotted(fresh_config, "experiment.name", "fresh")
    fresh = registry.create_or_load("E2", fresh_config, 7, checksums, final=True)
    assert fresh.is_final is True
    assert fresh.is_completed is False

    # list_runs returns every registered run and reloading preserves flags.
    listed_ids = {ctx.run_id for ctx in registry.list_runs()}
    assert {context.run_id, fresh.run_id} <= listed_ids
    reloaded = registry.load(context.run_id)
    reloaded.read_status()
    assert reloaded.is_completed and reloaded.is_final and reloaded.was_test_evaluated

    # Same config/seed/checksums map to the same run ID; completed runs are detected.
    same = registry.create_or_load("E1", config, 42, checksums, final=False)
    assert same.run_id == context.run_id
    assert same.is_completed is True
    # Passing final=True for an already-completed run promotes it without changing its ID.
    promoted = registry.create_or_load("E1", config, 42, checksums, final=True)
    assert promoted.run_id == context.run_id
    assert promoted.is_final is True


def test_registry_rejects_fingerprint_mismatch_and_separates_variants(repo_root: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    registry = RunRegistry(workspace, code_root=repo_root)
    config = make_config("e1_mobilenetv2", image_size=32, batch_size=4, epochs=1, pretrained=False, repo_root=repo_root)
    checksums = _manifest_checksums()
    first = registry.create_or_load("E1", config, 42, checksums)
    other_seed = registry.create_or_load("E1", config, 43, checksums)
    other_config = registry.create_or_load("E1", set_dotted(config, "training.lr", 0.5), 42, checksums)
    assert len({first.run_id, other_seed.run_id, other_config.run_id}) == 3

    status = read_json(first.status_path)
    status["fingerprint"] = "tampered"
    first.status_path.write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        registry.create_or_load("E1", config, 42, checksums)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _checkpoint_components() -> tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
    torch.manual_seed(0)
    model = _TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    return model, optimizer, scheduler


def test_training_checkpoint_roundtrip_restores_model_optimizer_scheduler_and_rng(tmp_path: Path) -> None:
    model, optimizer, scheduler = _checkpoint_components()
    inputs = torch.randn(6, 4)
    targets = torch.tensor([0, 1, 2, 0, 1, 2])
    nn.functional.cross_entropy(model(inputs), targets).backward()
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step(1.0)
    config = make_config("e1_mobilenetv2", image_size=32, batch_size=4, epochs=2, pretrained=False)
    history = [{"epoch": 1, "val_macro_f1": 0.4}]
    set_seed(77)
    rng_state = capture_rng_state()
    saved_model_state = copy.deepcopy(model.state_dict())
    saved_lr = optimizer.param_groups[0]["lr"]

    path = tmp_path / "nested" / "last.pt"
    save_training_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        best_metric=0.4,
        history=history,
        config=config,
        rng_state=rng_state,
        best_selection=[0.4, 0.2, -0.9],
        best_epoch=1,
        extra={"note": "ok", "loader_generator_state": torch.tensor([1, 2, 3], dtype=torch.uint8)},
    )
    assert path.exists()
    assert [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")] == []
    payload = load_checkpoint(path)
    assert payload["checkpoint_version"] == CHECKPOINT_VERSION
    assert payload["canonical_config"] == canonical_json(config)

    # Restore RNG state must replay the stream from the moment of capture.
    first_draw = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    restore_rng_state(rng_state)
    second_draw = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert first_draw == second_draw

    # Mutate the live objects before loading.
    fresh_model, fresh_optimizer, fresh_scheduler = _checkpoint_components()
    with torch.no_grad():
        for parameter in fresh_model.parameters():
            parameter.add_(10.0)
    fresh_optimizer.param_groups[0]["lr"] = 9.0
    info = load_training_checkpoint(
        path,
        model=fresh_model,
        optimizer=fresh_optimizer,
        scheduler=fresh_scheduler,
        device="cpu",
    )
    assert info["epoch"] == 1
    assert info["best_metric"] == pytest.approx(0.4)
    assert info["best_epoch"] == 1
    assert info["best_selection"] == pytest.approx([0.4, 0.2, -0.9])
    assert info["history"] == history
    assert info["extra"]["note"] == "ok"
    assert info["config"] == json.loads(json.dumps(config))
    assert info["canonical_config"] == canonical_json(config)
    assert info["rng_state"] is not None and "python" in info["rng_state"]
    for key, value in saved_model_state.items():
        assert torch.equal(fresh_model.state_dict()[key], value), key
    assert fresh_optimizer.param_groups[0]["lr"] == pytest.approx(saved_lr)
    saved_groups = optimizer.state_dict()["state"]
    restored_groups = fresh_optimizer.state_dict()["state"]
    assert set(saved_groups) == set(restored_groups)
    for index in saved_groups:
        for key, value in saved_groups[index].items():
            restored_value = restored_groups[index][key]
            if isinstance(value, torch.Tensor):
                assert torch.equal(restored_value, value)
            else:
                assert restored_value == value
    assert fresh_scheduler.state_dict()["last_epoch"] == scheduler.state_dict()["last_epoch"]
    assert fresh_scheduler.state_dict()["patience"] == scheduler.state_dict()["patience"]
    assert fresh_scheduler.state_dict()["factor"] == pytest.approx(0.5)


def test_checkpoint_corruption_and_validation_errors(tmp_path: Path) -> None:
    path = tmp_path / "best.pt"
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(path)
    path.write_bytes(b"not a torch checkpoint")
    with pytest.raises(RuntimeError, match="Failed to load checkpoint"):
        load_checkpoint(path)

    list_path = tmp_path / "list.pt"
    save_checkpoint(list_path, [1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not a dictionary"):
        load_checkpoint(list_path)

    missing_fields = tmp_path / "missing.pt"
    save_checkpoint(missing_fields, {"epoch": 1})
    with pytest.raises(RuntimeError, match="missing required training fields"):
        load_training_checkpoint(missing_fields)

    wrong_version = tmp_path / "old.pt"
    save_checkpoint(wrong_version, {"checkpoint_version": 999, "model_state": {}, "epoch": 1})
    with pytest.raises(RuntimeError, match="Unsupported checkpoint version"):
        load_training_checkpoint(wrong_version)

    model, optimizer, scheduler = _checkpoint_components()
    mismatched = tmp_path / "mismatched.pt"
    save_training_checkpoint(
        mismatched,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        best_metric=0.1,
        history=[],
        config=make_config("e1_mobilenetv2", image_size=32, batch_size=4, epochs=1, pretrained=False),
    )
    with pytest.raises(RuntimeError, match="does not match model"):
        load_training_checkpoint(mismatched, model=nn.Linear(5, 3))


# ---------------------------------------------------------------------------
# Engine: criterion, epoch loop, fit, resume, early stopping, NaN guard
# ---------------------------------------------------------------------------


def _class_counts() -> list[int]:
    return [20, 12, 5]


def test_criterion_switches_weighted_ce_and_mcsdr(repo_root: Path) -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 3.0]], requires_grad=True)
    targets = torch.tensor([0, 2])

    e1_config = make_config("e1_mobilenetv2", pretrained=False, repo_root=repo_root)
    ce_criterion = build_criterion(e1_config, _class_counts())
    assert isinstance(ce_criterion, Criterion)
    assert ce_criterion.requires_attention is False
    assert ce_criterion.ce_weight is None
    breakdown = ce_criterion(logits, targets)
    expected_ce = torch.nn.functional.cross_entropy(logits, targets)
    assert breakdown.mcsdr is None and breakdown.disagreement is None
    assert float(breakdown.total.detach()) == pytest.approx(float(expected_ce.detach()), abs=1e-6)
    breakdown.total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    a2_config = make_config("a2_weighted_ce", pretrained=False, repo_root=repo_root)
    a2_criterion = build_criterion(a2_config, _class_counts())
    assert a2_criterion.requires_attention is False
    assert a2_criterion.ce_weight is not None
    assert float(a2_criterion.ce_weight.mean()) == pytest.approx(1.0, abs=1e-6)
    weighted_logits = logits.detach().clone().requires_grad_(True)
    weighted = a2_criterion(weighted_logits, targets)
    manual = torch.nn.functional.cross_entropy(weighted_logits, targets, weight=a2_criterion.ce_weight)
    assert float(weighted.total.detach()) == pytest.approx(float(manual.detach()), abs=1e-6)
    assert not torch.allclose(weighted.total.detach(), expected_ce.detach())

    e3_config = make_config("e3_mobilenetv2_cbam_mcsdr", pretrained=False, repo_root=repo_root)
    e3_criterion = build_criterion(e3_config, _class_counts())
    assert e3_criterion.requires_attention is True
    assert e3_criterion.mcsdr_loss_fn is not None
    with pytest.raises(RuntimeError, match="ModelOutput"):
        e3_criterion(logits, targets)

    output = ModelOutput(
        logits=logits,
        channel_refined=torch.randn(2, 4, 3, 3),
        spatial_attention=torch.rand(2, 1, 3, 3),
    )
    mcsdr_breakdown = e3_criterion(output, targets)
    assert mcsdr_breakdown.mcsdr is not None
    assert mcsdr_breakdown.disagreement is not None
    assert mcsdr_breakdown.penalty is not None
    assert mcsdr_breakdown.disagreement.shape == (2,)
    expected_total = torch.nn.functional.cross_entropy(logits, targets) + 0.05 * mcsdr_breakdown.mcsdr
    assert float(mcsdr_breakdown.total.detach()) == pytest.approx(float(expected_total.detach()), abs=1e-5)


def _tiny_loader_inputs(tmp_path: Path, repo_root: Path) -> tuple[dict, Path, Path]:
    raw, workspace = make_raw_manifests(
        tmp_path, per_class_train=2, per_class_val=1, per_class_test=1, size=(64, 64)
    )
    config = make_config(
        "e1_mobilenetv2",
        image_size=64,
        batch_size=3,
        epochs=1,
        num_workers=0,
        pretrained=False,
        repo_root=repo_root,
        overrides={"training.early_stopping.patience": 10},
    )
    return config, raw, workspace


def test_train_one_epoch_and_validate_baseline(repo_root: Path, tmp_path: Path) -> None:
    config, raw, workspace = _tiny_loader_inputs(tmp_path, repo_root)
    manifest_dir = workspace / "manifests"
    train_loader, val_loader = build_dataloaders(
        manifest_dir / "train.csv",
        manifest_dir / "val.csv",
        raw,
        batch_size=3,
        num_workers=0,
        seed=42,
        image_size=64,
    )
    model = build_model_from_config(config, init_seed=42, pretrained=False)
    criterion = build_criterion(config, class_counts_from_frame(train_loader.dataset.frame))
    optimizer = build_optimizer(model, config)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    train_metrics = train_one_epoch(model, train_loader, optimizer, None, criterion, "cpu", config)
    assert train_metrics["samples"] == 6
    assert train_metrics["mcsdr"] is None
    assert train_metrics["d_mean"] is None
    assert 0.0 <= train_metrics["accuracy"] <= 1.0
    assert 0.0 <= train_metrics["macro_f1"] <= 1.0
    assert np.isfinite(train_metrics["loss"]) and train_metrics["loss"] > 0
    changed = any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )
    assert changed, "Expected at least some parameters to update after an optimizer step"

    val_result = validate(model, val_loader, criterion, "cpu", config)
    assert val_result["disagreement"] is None
    assert val_result["disagreements"] is None
    assert np.isfinite(val_result["loss"])
    assert val_result["metrics"]["num_samples"] == 3
    for class_name in CLASS_NAMES:
        assert class_name in val_result["metrics"]["per_class"]


def test_train_one_epoch_e3_computes_disagreement_statistics(repo_root: Path, tmp_path: Path) -> None:
    config, raw, workspace = _tiny_loader_inputs(tmp_path, repo_root)
    config = make_config(
        "e3_mobilenetv2_cbam_mcsdr",
        image_size=64,
        batch_size=3,
        epochs=1,
        num_workers=0,
        pretrained=False,
        repo_root=repo_root,
    )
    manifest_dir = workspace / "manifests"
    train_loader, val_loader = build_dataloaders(
        manifest_dir / "train.csv",
        manifest_dir / "val.csv",
        raw,
        batch_size=3,
        num_workers=0,
        seed=42,
        image_size=64,
    )
    model = build_model_from_config(config, init_seed=42, pretrained=False)
    criterion = build_criterion(config, class_counts_from_frame(train_loader.dataset.frame))
    assert criterion.requires_attention is True
    optimizer = build_optimizer(model, config)

    train_metrics = train_one_epoch(model, train_loader, optimizer, None, criterion, "cpu", config)
    assert train_metrics["mcsdr"] is not None and np.isfinite(train_metrics["mcsdr"])
    assert train_metrics["d_mean"] is not None and 0.0 <= train_metrics["d_mean"] <= 1.0
    assert np.isfinite(train_metrics["loss"])

    val_result = validate(model, val_loader, criterion, "cpu", config)
    assert val_result["disagreements"] is not None
    assert len(val_result["disagreements"]) == 3
    assert np.all((val_result["disagreements"] >= 0.0) & (val_result["disagreements"] <= 1.0))
    summary = val_result["disagreement"]
    assert summary["count"] == 3
    for key in ("mean", "median", "q10", "q25", "q75", "q90", "outside_bounds_frac"):
        assert np.isfinite(summary[key]), key


def test_fit_early_stopping_best_tiebreak_and_history(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(
        "e1_mobilenetv2",
        image_size=32,
        batch_size=8,
        epochs=20,
        pretrained=False,
        repo_root=repo_root,
        overrides={"training.early_stopping.patience": 2},
    )
    val_specs = [
        (0.50, 0.30, 0.90),
        (0.60, 0.40, 0.80),
        (0.60, 0.50, 0.75),  # same macro F1; better Monilia F1 -> new best
        (0.55, 0.40, 0.70),  # no macro F1 improvement -> early stop at patience 2
    ]
    calls = {"train": 0, "val": 0}

    def fake_train(*args, **kwargs):
        calls["train"] += 1
        return {
            "loss": 0.5,
            "ce": 0.5,
            "mcsdr": None,
            "d_mean": None,
            "accuracy": 0.5,
            "macro_f1": 0.5,
            "samples": 6,
        }

    def fake_validate(*args, **kwargs):
        index = calls["val"]
        calls["val"] += 1
        macro_f1, monilia_f1, loss = val_specs[min(index, len(val_specs) - 1)]
        per_class = {
            name: {
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
                "support": 1,
                "predicted": 1,
            }
            for name in CLASS_NAMES
        }
        per_class["monilia"]["f1"] = monilia_f1
        metrics = {
            "accuracy": macro_f1,
            "macro_precision": 0.5,
            "macro_recall": 0.5,
            "macro_f1": macro_f1,
            "per_class": per_class,
            "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "confusion_matrix_normalized": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "num_samples": 3,
        }
        return {"loss": loss, "metrics": metrics, "disagreement": {}}

    monkeypatch.setattr(engine, "train_one_epoch", fake_train)
    monkeypatch.setattr(engine, "validate", fake_validate)

    torch.manual_seed(0)
    model = _TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    run_dir = tmp_path / "run"
    result = fit(
        model=model,
        train_loader=SimpleNamespace(generator=None),
        val_loader=SimpleNamespace(generator=None),
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=SimpleNamespace(),  # type: ignore[arg-type]
        device="cpu",
        config=config,
        run_dir=run_dir,
    )
    assert result.stopped_early is True
    assert result.last_epoch == 4
    assert result.epochs_this_session == 4
    assert result.resumed_from_epoch == 0
    assert result.best_epoch == 3
    assert result.best_macro_f1 == pytest.approx(0.6)
    assert result.best_selection == pytest.approx([0.6, 0.5, -0.75])
    assert [row["epoch"] for row in result.history] == [1, 2, 3, 4]
    assert calls == {"train": 4, "val": 4}

    history_frame = pd.read_csv(run_dir / "history.csv")
    assert history_frame["epoch"].tolist() == [1, 2, 3, 4]
    assert history_frame["val_macro_f1"].tolist() == pytest.approx([0.5, 0.6, 0.6, 0.55])
    assert (run_dir / "best.pt").exists() and (run_dir / "last.pt").exists()
    best_info = load_training_checkpoint(run_dir / "best.pt")
    assert best_info["epoch"] == 3
    assert best_info["best_epoch"] == 3
    assert best_info["best_metric"] == pytest.approx(0.6)
    assert best_info["best_selection"] == pytest.approx([0.6, 0.5, -0.75])
    last_info = load_training_checkpoint(run_dir / "last.pt")
    assert last_info["epoch"] == 4


class _FailOnSecondIter:
    """Wraps a loader and raises on the second ``__iter__`` call."""

    def __init__(self, loader: DataLoader) -> None:
        self.loader = loader
        self.iter_calls = 0
        self.generator = getattr(loader, "generator", None)

    def __iter__(self):
        self.iter_calls += 1
        if self.iter_calls == 2:
            raise RuntimeError("simulated crash")
        return iter(self.loader)

    def __len__(self) -> int:
        return len(self.loader)


def test_fit_resume_continues_from_last_checkpoint(repo_root: Path, tmp_path: Path) -> None:
    config, raw, workspace = _tiny_loader_inputs(tmp_path, repo_root)
    config = set_dotted(config, "training.epochs", 3)
    manifest_dir = workspace / "manifests"
    train_loader, val_loader = build_dataloaders(
        manifest_dir / "train.csv",
        manifest_dir / "val.csv",
        raw,
        batch_size=3,
        num_workers=0,
        seed=7,
        image_size=64,
    )
    model = build_model_from_config(config, init_seed=7, pretrained=False)
    criterion = build_criterion(config, class_counts_from_frame(train_loader.dataset.frame))
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    run_dir = tmp_path / "resume-run"

    with pytest.raises(RuntimeError, match="simulated crash"):
        fit(
            model=model,
            train_loader=train_loader,
            val_loader=_FailOnSecondIter(val_loader),
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device="cpu",
            config=config,
            run_dir=run_dir,
        )
    # Epoch 1 completed and was persisted before the simulated crash in epoch 2.
    assert (run_dir / "last.pt").exists() and (run_dir / "best.pt").exists()
    interrupted = load_training_checkpoint(run_dir / "last.pt")
    assert interrupted["epoch"] == 1
    assert len(interrupted["history"]) == 1
    assert pd.read_csv(run_dir / "history.csv")["epoch"].tolist() == [1]

    # A checkpoint written with a different config must be rejected on resume.
    other_config = set_dotted(config, "training.epochs", 4)
    other_model = build_model_from_config(other_config, init_seed=7, pretrained=False)
    other_criterion = build_criterion(other_config, class_counts_from_frame(train_loader.dataset.frame))
    other_optimizer = build_optimizer(other_model, other_config)
    other_scheduler = build_scheduler(other_optimizer, other_config)
    with pytest.raises(RuntimeError, match="does not match current config"):
        fit(
            model=other_model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=other_optimizer,
            scheduler=other_scheduler,
            criterion=other_criterion,
            device="cpu",
            config=other_config,
            run_dir=run_dir,
        )

    # Rebuild the original model, then resume from epoch 1 and finish epochs 2-3.
    model = build_model_from_config(config, init_seed=7, pretrained=False)
    criterion = build_criterion(config, class_counts_from_frame(train_loader.dataset.frame))
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device="cpu",
        config=config,
        run_dir=run_dir,
    )
    assert result.resumed_from_epoch == 1
    assert result.epochs_this_session == 2
    assert result.last_epoch == 3
    assert result.stopped_early is False
    assert [row["epoch"] for row in result.history] == [1, 2, 3]
    history_frame = pd.read_csv(run_dir / "history.csv")
    assert history_frame["epoch"].tolist() == [1, 2, 3]
    last_info = load_training_checkpoint(run_dir / "last.pt")
    assert last_info["epoch"] == 3
    best_info = load_training_checkpoint(run_dir / "best.pt")
    assert best_info["best_epoch"] == result.best_epoch
    assert best_info["epoch"] == result.best_epoch
    # Calling fit again on a fully completed run is a no-op.
    noop = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device="cpu",
        config=config,
        run_dir=run_dir,
    )
    assert noop.epochs_this_session == 0
    assert noop.last_epoch == 3
    assert len(noop.history) == 3


class _NaNModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        return torch.full((batch, 3), float("nan")) + 0.0 * self.scale


def test_train_one_epoch_raises_on_non_finite_loss(repo_root: Path, tmp_path: Path) -> None:
    config = make_config("e1_mobilenetv2", image_size=32, batch_size=2, epochs=1, pretrained=False, repo_root=repo_root)
    images = torch.randn(4, 3, 8, 8)
    targets = torch.tensor([0, 1, 2, 0])
    loader = DataLoader(
        TensorDataset(images, targets, torch.arange(4, dtype=torch.int64)), batch_size=2
    )
    model = _NaNModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = build_criterion(config, [2, 1, 1])
    with pytest.raises(NonFiniteLossError, match="Non-finite training loss"):
        train_one_epoch(model, loader, optimizer, None, criterion, "cpu", config)


# ---------------------------------------------------------------------------
# Runner: sweeps, bounds, ranking, selection
# ---------------------------------------------------------------------------


def _dummy_manifests(workspace: Path) -> Path:
    manifest_dir = workspace / "manifests"
    frame = pd.DataFrame({"sample_id": ["x"], "rel_path": ["healthy/x.png"], "class_idx": [0]})
    write_manifests(workspace, frame, frame, frame)
    return manifest_dir


def test_run_sweep_skips_completed_records_failures_and_respects_max_runs(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    _dummy_manifests(workspace)
    base = make_config(
        "e3_mobilenetv2_cbam_mcsdr",
        image_size=32,
        batch_size=4,
        epochs=1,
        pretrained=False,
        repo_root=repo_root,
        overrides={"loss.mcsdr.alpha": 0.25, "loss.mcsdr.lambda": 0.01},
    )
    sweep = {
        "mode": "grid",
        "final": False,
        "base_config": base,
        "seeds": [42],
        "grid": {"loss.mcsdr.alpha": [0.25, 0.5], "loss.mcsdr.lambda": [0.01, 0.05]},
    }
    calls: list[tuple[float, float]] = []

    def fake_run_single(config, seed, final=False, **kwargs):
        alpha = float(config["loss"]["mcsdr"]["alpha"])
        lambda_ = float(config["loss"]["mcsdr"]["lambda"])
        calls.append((alpha, lambda_))
        registry = RunRegistry(workspace, code_root=repo_root)
        if alpha == 0.25:
            context = registry.create_or_load(
                str(config["experiment"]["id"]),
                config,
                int(seed),
                runner.require_manifests(workspace / "manifests"),
                final=final,
            )
            context.mark_running()
            context.mark_failed("synthetic failure")
            raise RuntimeError("synthetic failure")
        context = registry.create_or_load(
            str(config["experiment"]["id"]),
            config,
            int(seed),
            runner.require_manifests(workspace / "manifests"),
            final=final,
        )
        context.mark_running()
        context.mark_completed()
        return context

    monkeypatch.setattr(runner, "run_single", fake_run_single)

    # max_runs=0 means no executions at all.
    empty = runner.run_sweep(sweep, max_runs=0, workspace=workspace, repo_root=repo_root, verbose=False)
    assert empty.empty and calls == []

    # First call attempts only 2 of the 4 combos; the alpha=0.25 combos fail but are recorded.
    first = runner.run_sweep(sweep, max_runs=2, workspace=workspace, repo_root=repo_root, verbose=False)
    assert len(first) == 2
    assert first["note"].tolist() == ["failed_this_session", "failed_this_session"]
    assert first["status"].tolist() == ["failed", "failed"]
    assert first["error"].str.contains("synthetic failure").all()
    assert calls == [(0.25, 0.01), (0.25, 0.05)]

    # Second call skips failed/completed runs without consuming the budget, then executes the rest.
    second = runner.run_sweep(sweep, max_runs=2, workspace=workspace, repo_root=repo_root, verbose=False)
    assert len(second) == 4
    assert second["note"].tolist() == [
        "skipped_failed",
        "skipped_failed",
        "executed",
        "executed",
    ]
    assert second["status"].tolist() == ["failed", "failed", "completed", "completed"]
    assert calls == [(0.25, 0.01), (0.25, 0.05), (0.5, 0.01), (0.5, 0.05)]

    # Without retry nothing new runs; with retry, failed combos are attempted again.
    third = runner.run_sweep(sweep, workspace=workspace, repo_root=repo_root, verbose=False)
    assert set(third["note"]) == {"skipped_failed", "skipped_completed"}
    assert len(calls) == 4
    retried = runner.run_sweep(sweep, workspace=workspace, repo_root=repo_root, retry=True, verbose=False)
    assert len(calls) == 6
    assert retried["note"].tolist() == [
        "failed_this_session",
        "failed_this_session",
        "skipped_completed",
        "skipped_completed",
    ]
    assert retried["status"].tolist() == ["failed", "failed", "completed", "completed"]

    with pytest.raises(ValueError):
        runner.run_sweep(sweep, max_runs=-1, workspace=workspace, repo_root=repo_root, verbose=False)
    with pytest.raises(ConfigError, match="bounds_from_validation_distribution"):
        runner.run_bounds_sweep(
            {"mode": "grid", "final": False},
            alpha=0.5,
            lambda_=0.05,
            workspace=workspace,
            repo_root=repo_root,
            verbose=False,
        )


def test_expand_bounds_candidates_and_run_bounds_sweep(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = np.linspace(0.1, 0.7, 101)
    candidates = runner.expand_bounds_candidates(values, default_bounds=(0.05, 0.25))
    sources = [candidate["bounds_source"] for candidate in candidates]
    assert sources == ["default", "q0.25-q0.75", "q0.10-q0.90"]
    q25, q75 = np.quantile(values, [0.25, 0.75])
    q10, q90 = np.quantile(values, [0.10, 0.90])
    assert candidates[1]["delta_min"] == pytest.approx(float(q25))
    assert candidates[1]["delta_max"] == pytest.approx(float(q75))
    assert candidates[2]["delta_min"] == pytest.approx(float(q10))
    assert candidates[2]["delta_max"] == pytest.approx(float(q90))
    assert all(0.0 <= c["delta_min"] < c["delta_max"] <= 1.0 for c in candidates)

    # Degenerate distributions: constant values produce equal quantiles -> dropped.
    constant = runner.expand_bounds_candidates([0.3] * 20)
    assert [c["bounds_source"] for c in constant] == ["default"]
    # Quantile pair identical to default bounds is deduplicated.
    duplicate = runner.expand_bounds_candidates(
        [0.05] * 30 + [0.15] * 40 + [0.25] * 30,
        default_bounds=(0.05, 0.25),
        quantile_pairs=[[0.25, 0.75]],
    )
    assert len(duplicate) == 1
    # Invalid default bounds are dropped; NaN values are ignored.
    invalid = runner.expand_bounds_candidates(
        [float("nan"), 0.2, 0.4, 0.6, float("inf")],
        default_bounds=(0.9, 0.1),
        quantile_pairs=[],
    )
    assert invalid == []
    with pytest.raises(ValueError):
        runner.expand_bounds_candidates([float("nan")])

    # Stage B sweep uses the reference E2 run disagreement distribution and skips existing configs.
    workspace = tmp_path / "ws"
    _dummy_manifests(workspace)
    reference_config = make_config(
        "e2_mobilenetv2_cbam", image_size=32, batch_size=4, epochs=1, pretrained=False, repo_root=repo_root
    )
    sweep_cfg = {
        "mode": "bounds_from_validation_distribution",
        "final": False,
        "base_config": make_config(
            "e3_mobilenetv2_cbam_mcsdr", image_size=32, batch_size=4, epochs=1, pretrained=False, repo_root=repo_root
        ),
        "seeds": [42],
        "default_bounds": [0.05, 0.25],
        "quantile_pairs": [[0.25, 0.75], [0.10, 0.90]],
    }
    registry = RunRegistry(workspace, code_root=repo_root)
    checksums = runner.require_manifests(workspace / "manifests")
    reference = registry.create_or_load("E2", reference_config, 42, checksums, final=False)
    reference.mark_running()
    reference.mark_completed()
    reference.disagreement_val_path.write_text(
        json.dumps({"values": values.tolist(), "sample_ids": [str(i) for i in range(len(values))]}),
        encoding="utf-8",
    )

    # Pre-create the completed default-bounds E3 run (stage A) to check reuse.
    stage_a_config = set_dotted(sweep_cfg["base_config"], "loss.mcsdr.alpha", 0.5)
    stage_a_config = set_dotted(stage_a_config, "loss.mcsdr.lambda", 0.05)
    stage_a = registry.create_or_load("E3", stage_a_config, 42, checksums, final=False)
    stage_a.mark_running()
    stage_a.mark_completed()

    calls: list[dict] = []

    def fake_run_single(config, seed, final=False, **kwargs):
        calls.append(config)
        context = registry.create_or_load("E3", config, int(seed), checksums, final=final)
        context.mark_running()
        context.mark_completed()
        return context

    monkeypatch.setattr(runner, "run_single", fake_run_single)
    frame = runner.run_bounds_sweep(
        sweep_cfg,
        alpha=0.5,
        lambda_=0.05,
        workspace=workspace,
        repo_root=repo_root,
        verbose=False,
    )
    assert len(frame) == 3
    assert frame["note"].tolist() == ["skipped_completed", "executed", "executed"]
    assert frame["bounds_source"].tolist() == ["default", "q0.25-q0.75", "q0.10-q0.90"]
    assert frame["reference_run_id"].nunique() == 1
    assert frame["reference_run_id"].iloc[0] == reference.run_id
    assert len(calls) == 2
    assert calls[0]["loss"]["mcsdr"]["delta_min"] == pytest.approx(float(q25))
    assert calls[0]["loss"]["mcsdr"]["delta_max"] == pytest.approx(float(q75))
    assert calls[1]["loss"]["mcsdr"]["delta_min"] == pytest.approx(float(q10))
    for config in calls:
        assert config["loss"]["mcsdr"]["alpha"] == pytest.approx(0.5)
        assert config["loss"]["mcsdr"]["lambda"] == pytest.approx(0.05)
        assert config["experiment"]["id"] == "E3"
    assert frame["q_low"].tolist()[0] == pytest.approx(0.0)
    assert frame["q_high"].tolist()[0] == pytest.approx(1.0)
    assert frame["q_low"].tolist()[1] == pytest.approx(0.25)
    assert frame["q_high"].tolist()[1] == pytest.approx(0.75)
    assert frame["q_low"].tolist()[2] == pytest.approx(0.10)
    assert frame["q_high"].tolist()[2] == pytest.approx(0.90)


def _write_val_metrics(context, macro_f1: float, monilia_f1: float, loss: float) -> None:
    per_class = {
        name: {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 1, "predicted": 1}
        for name in CLASS_NAMES
    }
    per_class["monilia"]["f1"] = monilia_f1
    payload = {
        "metrics": {
            "accuracy": macro_f1,
            "macro_precision": 0.5,
            "macro_recall": 0.5,
            "macro_f1": macro_f1,
            "per_class": per_class,
        },
        "loss": loss,
    }
    context.metrics_val_path.write_text(json.dumps(payload), encoding="utf-8")


def test_rank_tuning_runs_and_materialize_selected_config(repo_root: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    _dummy_manifests(workspace)
    registry = RunRegistry(workspace, code_root=repo_root)
    checksums = runner.require_manifests(workspace / "manifests")
    base = make_config(
        "e3_mobilenetv2_cbam_mcsdr",
        image_size=32,
        batch_size=4,
        epochs=1,
        pretrained=False,
        repo_root=repo_root,
    )
    specs = [
        (0.0, 0.75, 0.75, 0.9),  # best macro F1
        (0.1, 0.70, 0.50, 0.8),  # tie on macro F1; lower Monilia F1 than the next run
        (0.2, 0.70, 0.60, 0.85),  # tie on both; loss is worse than the next run
        (0.3, 0.70, 0.60, 0.80),  # same macro/monilia F1; (0.3,0.70,0.60,0.85) vs this loss 0.8 -> better
        (0.4, 0.65, 0.80, 0.5),
    ]
    contexts = []
    for index, (lambda_, macro_f1, monilia_f1, loss) in enumerate(specs):
        config = set_dotted(base, "loss.mcsdr.lambda", lambda_)
        context = registry.create_or_load("E3", config, index + 1, checksums, final=False)
        context.mark_running()
        context.mark_completed()
        _write_val_metrics(context, macro_f1, monilia_f1, loss)
        contexts.append(context)

    ranked = runner.rank_tuning_runs([ctx.run_id for ctx in contexts], workspace=workspace)
    assert ranked["rank"].tolist() == [1, 2, 3, 4, 5]
    assert ranked["val_macro_f1"].tolist() == pytest.approx([0.75, 0.70, 0.70, 0.70, 0.65])
    # Among 0.70 runs: Monilia F1 0.60 sorts above 0.50 despite higher loss; the two 0.60 runs sort by loss ascending.
    assert ranked["val_monilia_f1"].tolist() == pytest.approx([0.75, 0.60, 0.60, 0.50, 0.80])
    assert ranked["val_loss"].tolist() == pytest.approx([0.9, 0.80, 0.85, 0.8, 0.5])
    assert ranked["run_id"].tolist()[0] == contexts[0].run_id
    assert ranked["run_id"].tolist()[1] == contexts[3].run_id
    assert ranked["run_id"].tolist()[2] == contexts[2].run_id
    assert ranked["alpha"].tolist() == pytest.approx([0.5] * 5)
    assert "lambda" in ranked.columns and "delta_min" in ranked.columns

    selected = runner.materialize_selected_config(ranked["run_id"].iloc[0], workspace=workspace)
    assert selected == workspace / "configs" / "e3_selected.json"
    assert read_json(selected) == read_json(contexts[0].config_path)
    custom = runner.materialize_selected_config(
        ranked["run_id"].iloc[1], output_path=tmp_path / "chosen.json", workspace=workspace
    )
    assert read_json(custom)["loss"]["mcsdr"]["lambda"] == pytest.approx(0.3)

    # A run without validation metrics produces a clear error.
    missing_config = set_dotted(base, "loss.mcsdr.lambda", 0.99)
    missing = registry.create_or_load("E3", missing_config, 1, checksums, final=False)
    missing.mark_running()
    missing.mark_completed()
    with pytest.raises(FileNotFoundError, match="Validation metrics"):
        runner.rank_tuning_runs([missing.run_id], workspace=workspace)

    with pytest.raises(FileNotFoundError, match="No completed run found"):
        runner.run_bounds_sweep(
            {
                "mode": "bounds_from_validation_distribution",
                "final": False,
                "base_config": base,
                "seeds": [999],
                "default_bounds": [0.05, 0.25],
                "quantile_pairs": [[0.25, 0.75]],
            },
            alpha=0.5,
            lambda_=0.05,
            workspace=workspace,
            repo_root=repo_root,
            verbose=False,
        )


def test_run_final_seeds_collects_records_and_continues_after_failure(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(
        "e1_mobilenetv2", image_size=32, batch_size=4, epochs=1, pretrained=False, repo_root=repo_root
    )
    calls: list[tuple[int, bool]] = []

    class FakeContext:
        def __init__(self, seed: int, final: bool) -> None:
            self.run_id = f"e1-s{seed}-fake"
            self.experiment = "E1"
            self.seed = seed
            self._final = final
            self._dir = tmp_path / self.run_id

        def read_status(self):
            return {
                "status": "completed",
                "final": self._final,
                "test_evaluated": False,
                "error": None,
            }

        @property
        def metrics_val_path(self):
            return self._dir / "metrics_val.json"

        @property
        def metrics_test_path(self):
            return self._dir / "metrics_test.json"

    def fake_run_single(config, seed, final=False, **kwargs):
        calls.append((int(seed), bool(final)))
        if int(seed) == 123:
            raise RuntimeError("seed boom")
        return FakeContext(int(seed), bool(final))

    monkeypatch.setattr(runner, "run_single", fake_run_single)
    frame = runner.run_final_seeds(
        [config],
        seeds=[42, 123, 2024],
        final=False,
        workspace=tmp_path,
        verbose=False,
    )
    assert calls == [(42, False), (123, False), (2024, False)]
    assert frame["seed"].tolist() == [42, 123, 2024]
    assert frame["status"].tolist() == ["completed", "failed", "completed"]
    assert frame["error"].iloc[1] == "RuntimeError: seed boom"
    assert frame["run_id"].iloc[0] == "e1-s42-fake"
    assert pd.isna(frame["val_macro_f1"].iloc[0]) or frame["val_macro_f1"].iloc[0] is None

    # Loading a final config uses its resolved configs/seeds/final flag.
    (tmp_path / "cfg_dir").mkdir(exist_ok=True)
    final_calls: list[tuple[int, bool]] = []

    def fake_final_run(config, seed, final=False, **kwargs):
        final_calls.append((int(seed), bool(final)))
        return FakeContext(int(seed), bool(final))

    monkeypatch.setattr(runner, "run_single", fake_final_run)
    from helpers import make_config as _make_config  # noqa: F401

    final_cfg_path = repo_root / "configs" / "final" / "final_seeds.yaml"
    loaded = runner.load_final_config(final_cfg_path, repo_root=repo_root)
    assert loaded["seeds"] == [42, 123, 2024]
    # Use a subset config mapping to avoid running 9 fake experiments in this unit test.
    frame2 = runner.run_final_seeds(
        [config], seeds=[42], final=True, workspace=tmp_path, verbose=False
    )
    assert frame2["final"].tolist() == [True]
    assert final_calls == [(42, True)]

    with pytest.raises(ValueError, match="seeds are required"):
        runner.run_final_seeds([config], seeds=None, final=False, workspace=tmp_path, verbose=False)


def test_run_single_helper_skips_preexisting_completed_run_without_training(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed runs are skipped before any training setup is attempted."""
    raw, workspace = make_raw_manifests(tmp_path, per_class_train=1, per_class_val=1, per_class_test=1, size=(32, 32))
    config = make_config(
        "e1_mobilenetv2", image_size=32, batch_size=2, epochs=1, pretrained=False, repo_root=repo_root
    )
    registry = RunRegistry(workspace, code_root=repo_root)
    checksums = runner.require_manifests(workspace / "manifests")
    context = registry.create_or_load("E1", config, 42, checksums, final=False)
    context.mark_running()
    context.mark_completed()
    context.update_status(best_val_macro_f1=0.77)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("training path should not be reached for completed runs")

    monkeypatch.setattr(runner, "build_dataloaders", fail_if_called)
    monkeypatch.setattr(runner, "fit", fail_if_called)
    skipped = runner.run_single(
        config,
        seed=42,
        final=False,
        workspace=workspace,
        raw_root=raw,
        repo_root=repo_root,
        device="cpu",
        verbose=False,
    )
    assert skipped.run_id == context.run_id
    assert skipped.read_status()["status"] == "completed"
    assert skipped.status.get("best_val_macro_f1") == pytest.approx(0.77)
    assert not skipped.metrics_test_path.exists()
    assert "Skip completed run" in skipped.log_path.read_text(encoding="utf-8")

    # A failed run is skipped (status preserved) unless retry=True is requested.
    failed_config = set_dotted(config, "training.lr", 0.0005)
    failed = registry.create_or_load("E1", failed_config, 42, checksums, final=False)
    failed.mark_running()
    failed.mark_failed("earlier failure")
    still_failed = runner.run_single(
        failed_config,
        seed=42,
        final=False,
        workspace=workspace,
        raw_root=raw,
        repo_root=repo_root,
        device="cpu",
        verbose=False,
    )
    assert still_failed.read_status()["status"] == "failed"
    assert still_failed.read_status()["error"] == "earlier failure"
    assert "Skip failed run" in still_failed.log_path.read_text(encoding="utf-8")

    # retry=True actually enters training; with monkeypatched fit raising immediately it is marked failed again.
    def raise_nan(*args, **kwargs):
        raise NonFiniteLossError("forced non-finite")

    monkeypatch.setattr(runner, "build_dataloaders", _noop_dataloaders)
    monkeypatch.setattr(runner, "fit", raise_nan)
    with pytest.raises(NonFiniteLossError, match="forced non-finite"):
        runner.run_single(
            failed_config,
            seed=42,
            final=False,
            workspace=workspace,
            raw_root=raw,
            repo_root=repo_root,
            retry=True,
            device="cpu",
            verbose=False,
        )
    reloaded = RunRegistry(workspace, code_root=repo_root).load(failed.run_id)
    status = reloaded.read_status()
    assert status["status"] == "failed"
    assert "forced non-finite" in status["error"]
    assert not reloaded.metrics_test_path.exists()


def _noop_dataloaders(*args, **kwargs):
    train_frame = pd.DataFrame({"class_idx": [0, 0, 1, 1, 2, 2]})
    train_loader = SimpleNamespace(dataset=SimpleNamespace(frame=train_frame), generator=None)
    val_loader = SimpleNamespace(dataset=SimpleNamespace(frame=train_frame), generator=None)
    return train_loader, val_loader
