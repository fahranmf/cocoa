from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from helpers import make_synthetic_raw

from cocoa_mcsdr import cli
from cocoa_mcsdr.config import (
    ConfigError,
    canonical_json,
    config_hash,
    expand_grid,
    load_config,
    load_experiment_config,
    load_final_config,
    load_sweep_config,
    set_dotted,
    validate_config,
)
from cocoa_mcsdr.utils.io import read_json, write_csv_atomic, write_json_atomic
from cocoa_mcsdr.utils.workspace import (
    environment_info,
    resolve_artifact_path,
    resolve_code_root,
    resolve_data_root,
    resolve_workspace,
    setup_session,
)


def test_load_base_and_experiment_overrides(repo_root: Path) -> None:
    config = load_experiment_config(repo_root / "configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml", repo_root=repo_root)
    assert config["experiment"] == {"id": "E3", "name": "mobilenetv2_cbam_mcsdr"}
    assert config["project"]["class_names"] == ["healthy", "black_pod_rot", "monilia"]
    assert config["model"]["variant"] == "cbam"
    assert config["model"]["pretrained"] is True
    assert config["training"]["epochs"] == 50
    assert config["training"]["optimizer"] == "adam"
    assert config["training"]["lr"] == pytest.approx(1e-4)
    assert config["training"]["early_stopping"]["patience"] == 8
    assert config["loss"]["ce_weighting"] == "none"
    assert config["loss"]["mcsdr"] == {
        "enabled": True,
        "weighting": "minority",
        "lambda": 0.05,
        "alpha": 0.5,
        "delta_min": 0.05,
        "delta_max": 0.25,
    }
    data_config = load_config(repo_root / "configs/data.yaml", repo_root=repo_root, require_experiment=False)
    assert "experiment" not in data_config
    assert data_config["data"]["phash_threshold"] == 4
    assert data_config["data"]["split_ratio"] == [0.70, 0.15, 0.15]


def test_all_experiment_configs_have_expected_switches(repo_root: Path) -> None:
    expected = {
        "e1_mobilenetv2": ("E1", "baseline", "none", False, "minority"),
        "e2_mobilenetv2_cbam": ("E2", "cbam", "none", False, "minority"),
        "e3_mobilenetv2_cbam_mcsdr": ("E3", "cbam", "none", True, "minority"),
        "a2_weighted_ce": ("A2", "cbam", "minority", False, "minority"),
        "a3_uniform_disagreement": ("A3", "cbam", "none", True, "uniform"),
    }
    for stem, (exp_id, variant, ce_weighting, mcsdr_enabled, weighting) in expected.items():
        config = load_experiment_config(repo_root / f"configs/experiments/{stem}.yaml", repo_root=repo_root)
        assert config["experiment"]["id"] == exp_id
        assert config["model"]["variant"] == variant
        assert config["loss"]["ce_weighting"] == ce_weighting
        assert config["loss"]["mcsdr"]["enabled"] is mcsdr_enabled
        assert config["loss"]["mcsdr"]["weighting"] == weighting
        assert config["training"]["epochs"] == 50


def test_sweep_and_final_config_loaders(repo_root: Path) -> None:
    sweep = load_sweep_config(repo_root / "configs/sweeps/tuning_alpha_lambda.yaml", repo_root=repo_root)
    assert sweep["mode"] == "grid"
    assert sweep["seeds"] == [42]
    assert sweep["final"] is False
    assert sweep["grid"]["loss.mcsdr.alpha"] == [0.25, 0.5, 0.75]
    assert sweep["grid"]["loss.mcsdr.lambda"] == [0.01, 0.05, 0.1, 0.5]
    combos = expand_grid(sweep["base_config"], sweep["grid"])
    assert len(combos) == 12
    assert len({config_hash(cfg) for cfg, _ in combos}) == 12
    for cfg, overrides in combos:
        assert cfg["loss"]["mcsdr"]["alpha"] == overrides["loss.mcsdr.alpha"]
        assert cfg["loss"]["mcsdr"]["lambda"] == overrides["loss.mcsdr.lambda"]

    bounds = load_sweep_config(repo_root / "configs/sweeps/tuning_bounds.yaml", repo_root=repo_root)
    assert bounds["mode"] == "bounds_from_validation_distribution"
    assert bounds["default_bounds"] == [0.05, 0.25]
    assert bounds["quantile_pairs"] == [[0.25, 0.75], [0.10, 0.90]]

    final = load_final_config(repo_root / "configs/final/final_seeds.yaml", repo_root=repo_root)
    assert final["seeds"] == [42, 123, 2024]
    assert final["final"] is True
    assert [cfg["experiment"]["id"] for cfg in final["configs"]] == ["E1", "E2", "E3"]


@pytest.mark.parametrize(
    ("dotted", "value", "expected_fragment"),
    [
        ("data.split_ratio", [0.5, 0.25, 0.1], "data.split_ratio"),
        ("data.phash_threshold", -1, "data.phash_threshold"),
        ("model.variant", "resnet", "model.variant"),
        ("model.dropout", 1.0, "model.dropout"),
        ("training.lr", 0.0, "training.lr"),
        ("training.epochs", 0, "training.epochs"),
        ("loss.ce_weighting", "balanced", "loss.ce_weighting"),
        ("loss.mcsdr.weighting", "inverse", "loss.mcsdr.weighting"),
        ("loss.mcsdr.alpha", 0.0, "loss.mcsdr.alpha"),
        ("loss.mcsdr.lambda", -0.1, "loss.mcsdr.lambda"),
        ("loss.mcsdr.delta_min", 0.3, "delta_min"),
        ("loss.mcsdr.delta_max", 1.5, "delta_max"),
        ("project.class_names", ["healthy", "monilia"], "project.class_names"),
    ],
)
def test_invalid_values_are_rejected_with_field_name(
    repo_root: Path, dotted: str, value, expected_fragment: str
) -> None:
    base = load_experiment_config(repo_root / "configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml", repo_root=repo_root)
    broken = set_dotted(base, dotted, value)
    with pytest.raises(ConfigError) as excinfo:
        validate_config(broken)
    assert expected_fragment in str(excinfo.value)


def test_unknown_keys_rejected(repo_root: Path) -> None:
    base = load_experiment_config(repo_root / "configs/experiments/e1_mobilenetv2.yaml", repo_root=repo_root)
    unknown_top = copy.deepcopy(base)
    unknown_top["mystery"] = 1
    with pytest.raises(ConfigError, match="mystery"):
        validate_config(unknown_top)
    unknown_nested = copy.deepcopy(base)
    unknown_nested["loss"]["mcsdr"]["gamma"] = 2.0
    with pytest.raises(ConfigError, match=r"loss\.mcsdr\.gamma"):
        validate_config(unknown_nested)
    unknown_training = copy.deepcopy(base)
    unknown_training["training"]["early_stopping"]["mode"] = "max"
    with pytest.raises(ConfigError, match=r"training\.early_stopping\.mode"):
        validate_config(unknown_training)


def test_sweep_rejects_unknown_grid_keys_and_final_flag(repo_root: Path, tmp_path: Path) -> None:
    raw = {
        "base_config": str(repo_root / "configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml"),
        "seeds": [42],
        "final": True,
        "grid": {"loss.mcsdr.alpha": [0.5]},
    }
    path = tmp_path / "bad_final.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="final"):
        load_sweep_config(path, repo_root=repo_root)

    raw["final"] = False
    raw["grid"] = {"loss.mcsdr.unknown": [1.0]}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown"):
        load_sweep_config(path, repo_root=repo_root)

    raw["grid"] = {"loss.mcsdr.alpha": [5.0], "loss.mcsdr.delta_min": [0.5]}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="delta_min"):
        load_sweep_config(path, repo_root=repo_root)


def test_canonical_hash_is_stable_to_key_order(repo_root: Path) -> None:
    config = load_experiment_config(repo_root / "configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml", repo_root=repo_root)
    reordered = {key: config[key] for key in reversed(list(config.keys()))}
    reordered["loss"] = {key: config["loss"][key] for key in reversed(list(config["loss"].keys()))}
    assert config_hash(config) == config_hash(reordered)
    assert canonical_json(config) == canonical_json(reordered)
    modified = set_dotted(config, "loss.mcsdr.alpha", 0.6)
    assert config_hash(config) != config_hash(modified)


def test_workspace_and_path_resolution(repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_ws = tmp_path / "my-workspace"
    monkeypatch.setenv("COCOA_WORKSPACE", str(custom_ws))
    assert resolve_workspace() == custom_ws.resolve()
    assert resolve_workspace(tmp_path / "override") == (tmp_path / "override").resolve()
    monkeypatch.delenv("COCOA_WORKSPACE")

    data_root = tmp_path / "cocoa_dataset"
    (data_root / "healthy").mkdir(parents=True)
    monkeypatch.setenv("COCOA_DATA_ROOT", str(data_root))
    assert resolve_data_root() == data_root.resolve()
    assert resolve_data_root(data_root) == data_root.resolve()
    monkeypatch.delenv("COCOA_DATA_ROOT")

    config = load_config(repo_root / "configs/data.yaml", repo_root=repo_root, require_experiment=False)
    config["data"]["raw_root"] = str(data_root)
    from cocoa_mcsdr.utils.workspace import resolve_raw_root

    assert resolve_raw_root(config) == data_root.resolve()

    missing = tmp_path / "definitely-missing"
    with pytest.raises(FileNotFoundError) as excinfo:
        resolve_data_root(missing)
    assert "not found" in str(excinfo.value).lower() or "does not exist" in str(excinfo.value).lower()

    code_root = tmp_path / "code-root"
    (code_root / "src" / "cocoa_mcsdr").mkdir(parents=True)
    monkeypatch.setenv("COCOA_CODE_ROOT", str(code_root))
    assert resolve_code_root() == code_root.resolve()
    monkeypatch.delenv("COCOA_CODE_ROOT")

    workspace = tmp_path / "ws"
    assert resolve_artifact_path(workspace, "artifacts/manifests") == workspace / "manifests"
    assert resolve_artifact_path(workspace, "runs/abc") == workspace / "runs" / "abc"
    absolute = tmp_path / "abs" / "path"
    assert resolve_artifact_path(workspace, absolute) == absolute


def test_atomic_writes_leave_no_temp_files(tmp_path: Path) -> None:
    json_path = tmp_path / "nested" / "payload.json"
    write_json_atomic(json_path, {"b": 2, "a": 1})
    assert read_json(json_path) == {"b": 2, "a": 1}
    csv_path = tmp_path / "nested" / "frame.csv"
    write_csv_atomic(csv_path, pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}))
    assert pd.read_csv(csv_path).to_dict("list") == {"x": [1, 2], "y": ["a", "b"]}
    leftovers = [p.name for p in json_path.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
    assert sorted(p.name for p in json_path.parent.iterdir()) == ["frame.csv", "payload.json"]


def test_setup_session_and_environment_info(tmp_path: Path) -> None:
    info = setup_session(seed=42, workspace=tmp_path / "ws", verbose=False)
    assert info["seed"] == 42
    assert info["torch"] == environment_info()["torch"]
    assert info["workspace"] == str((tmp_path / "ws").resolve())
    for key in ("python", "platform", "cuda_available", "device", "kaggle"):
        assert key in info


def test_cli_config_check_and_smoke_guards(repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    e1 = repo_root / "configs/experiments/e1_mobilenetv2.yaml"
    assert cli.main(["config-check", "--config", str(e1)]) == 0
    out = capsys.readouterr().out
    assert "OK experiment config: E1" in out
    assert cli.main(["config-check", "--config", str(repo_root / "configs/sweeps/tuning_alpha_lambda.yaml")]) == 0
    assert "runs=12" in capsys.readouterr().out
    assert cli.main(["config-check", "--config", str(repo_root / "configs/final/final_seeds.yaml")]) == 0
    assert "seeds=[42, 123, 2024]" in capsys.readouterr().out

    bad = tmp_path / "bad.yaml"
    bad.write_text("experiment:\n  id: E9\n", encoding="utf-8")
    payload = yaml.safe_load((repo_root / "configs/base.yaml").read_text(encoding="utf-8"))
    payload["model"]["variant"] = "bogus"
    bad_config = tmp_path / "bad_experiment.yaml"
    bad_config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    assert cli.main(["config-check", "--config", str(bad_config)]) == 1
    assert "model.variant" in capsys.readouterr().err

    assert cli.main(["train", "--config", str(e1), "--final", "--max-epochs", "1"]) == 1
    assert "cannot be combined with --final" in capsys.readouterr().err


def test_cli_audit_dry_run(repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = make_synthetic_raw(tmp_path / "raw", per_class=3, size=(32, 32), with_groups=False)
    workspace = tmp_path / "ws"
    assert (
        cli.main(
            [
                "audit",
                "--config",
                str(repo_root / "configs/data.yaml"),
                "--workspace",
                str(workspace),
                "--data-root",
                str(raw),
                "--dry-run",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "DRY RUN audit" in out
    assert "total_files: 9" in out
    assert not workspace.exists()
