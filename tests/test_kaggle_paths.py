"""Regression tests for nested Kaggle dataset mounts.

Kaggle mounts attached datasets either directly under ``/kaggle/input`` or
under ``/kaggle/input/datasets/<user>/<dataset>``. Path discovery must
support both layouts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cocoa_mcsdr.utils import workspace


def _make_nested_layout(root: Path) -> tuple[Path, Path]:
    code_root = root / "datasets" / "user" / "cocoa-code"
    (code_root / "src" / "cocoa_mcsdr").mkdir(parents=True)
    (code_root / "notebooks").mkdir(parents=True)
    (code_root / "notebooks" / "_bootstrap.py").write_text("", encoding="utf-8")

    data_root = root / "datasets" / "user" / "cocoa-raw" / "cocoa_dataset"
    for name in ("healthy", "black_pod_rot", "monilia"):
        (data_root / name).mkdir(parents=True)
    return code_root.resolve(), data_root.resolve()


def test_kaggle_dataset_candidates_find_nested_mount(tmp_path: Path) -> None:
    code_root, data_root = _make_nested_layout(tmp_path)

    data_candidates = workspace._kaggle_dataset_candidates("cocoa_dataset", root=tmp_path)
    assert [path.resolve() for path in data_candidates] == [data_root]

    src_candidates = workspace._kaggle_dataset_candidates("src", root=tmp_path)
    assert [path.resolve() for path in src_candidates] == [code_root / "src"]

    package_candidates = workspace._kaggle_dataset_candidates("cocoa_mcsdr", root=tmp_path)
    assert [path.resolve() for path in package_candidates] == [code_root / "src" / "cocoa_mcsdr"]


def test_resolve_data_root_uses_nested_kaggle_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data_root = _make_nested_layout(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COCOA_DATA_ROOT", raising=False)
    monkeypatch.setattr(
        workspace,
        "_kaggle_dataset_candidates",
        lambda folder_name, root=None, max_depth=4: [data_root] if folder_name == "cocoa_dataset" else [],
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    assert workspace.resolve_data_root(repo_root=repo) == data_root


def test_resolve_code_root_uses_nested_kaggle_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code_root, _ = _make_nested_layout(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COCOA_CODE_ROOT", raising=False)
    monkeypatch.setattr(workspace, "default_repo_root", lambda: tmp_path / "no-repo")
    monkeypatch.setattr(
        workspace,
        "_kaggle_dataset_candidates",
        lambda folder_name, root=None, max_depth=4: [code_root / "src"] if folder_name == "src" else [],
    )

    assert workspace.resolve_code_root() == code_root


def test_notebook_bootstrap_finds_nested_layout(repo_root: Path, tmp_path: Path) -> None:
    code_root, data_root = _make_nested_layout(tmp_path)
    bootstrap_path = repo_root / "notebooks" / "_bootstrap.py"
    script = f"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("cocoa_bootstrap_test", {json.dumps(str(bootstrap_path))})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

root = Path({json.dumps(str(tmp_path))})
assert module.find_code_root(kaggle_root=root) == Path({json.dumps(str(code_root))})
assert module.find_data_root(kaggle_root=root) == Path({json.dumps(str(data_root))})
print("bootstrap nested layout OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "bootstrap nested layout OK" in result.stdout
