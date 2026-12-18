"""Workspace, path, session, and environment helpers for local and Kaggle runs."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

from cocoa_mcsdr.config import default_repo_root
from cocoa_mcsdr.utils.seed import configure_determinism, set_seed


def is_kaggle() -> bool:
    return Path("/kaggle").exists()


def _resolve_relative(path: str | Path, base: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else (base / path).resolve()


def resolve_workspace(override: str | Path | None = None) -> Path:
    """Resolve the artifact workspace root."""
    if override is not None:
        return _resolve_relative(override, Path.cwd())
    env_value = os.environ.get("COCOA_WORKSPACE")
    if env_value:
        return _resolve_relative(env_value, Path.cwd())
    if is_kaggle():
        return Path("/kaggle/working/cocoa-artifacts")
    return (default_repo_root() / "artifacts").resolve()


def _kaggle_dataset_candidates(
    folder_name: str,
    root: str | Path | None = None,
    max_depth: int = 4,
) -> list[Path]:
    base = Path("/kaggle/input") if root is None else Path(root)
    candidates: list[Path] = []
    if not base.exists():
        return candidates
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * depth + [folder_name])
        for path in sorted(base.glob(pattern)):
            if path.is_dir() and path not in candidates:
                candidates.append(path)
    return candidates


def resolve_data_root(
    override: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> Path:
    """Find the raw ``cocoa_dataset`` directory."""
    repo = Path(repo_root).resolve() if repo_root is not None else default_repo_root()
    if override is not None:
        candidate = _resolve_relative(override, Path.cwd())
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Data root not found: {candidate}")
    env_value = os.environ.get("COCOA_DATA_ROOT")
    if env_value:
        candidate = _resolve_relative(env_value, Path.cwd())
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"COCOA_DATA_ROOT does not exist: {candidate}")
    for candidate in (repo / "cocoa_dataset", Path.cwd() / "cocoa_dataset", repo):
        if (candidate / "cocoa_dataset").is_dir():
            return (candidate / "cocoa_dataset").resolve()
        if candidate.name == "cocoa_dataset" and candidate.is_dir():
            return candidate.resolve()
    for candidate in _kaggle_dataset_candidates("cocoa_dataset"):
        return candidate.resolve()
    searched = [
        str(repo / "cocoa_dataset"),
        str(Path.cwd() / "cocoa_dataset"),
        "/kaggle/input/**/cocoa_dataset (up to 4 levels)",
    ]
    raise FileNotFoundError(
        "Raw dataset directory 'cocoa_dataset' not found. Searched: " + ", ".join(searched)
    )


def resolve_code_root(override: str | Path | None = None) -> Path:
    """Resolve the root that contains ``src/cocoa_mcsdr``."""
    if override is not None:
        return _resolve_relative(override, Path.cwd())
    env_value = os.environ.get("COCOA_CODE_ROOT")
    if env_value:
        return _resolve_relative(env_value, Path.cwd())
    repo = default_repo_root()
    if (repo / "src" / "cocoa_mcsdr").is_dir():
        return repo
    for base in _kaggle_dataset_candidates("src"):
        if (base / "cocoa_mcsdr").is_dir():
            return base.parent
    for base in _kaggle_dataset_candidates("cocoa_mcsdr"):
        if base.is_dir():
            return base.parent
    return repo


def resolve_artifact_path(workspace: str | Path, path: str | Path) -> Path:
    """Map an ``artifacts/...`` path into the active workspace."""
    workspace = Path(workspace)
    path = Path(path)
    if path.is_absolute():
        return path
    parts = path.parts
    if parts and parts[0] == "artifacts":
        parts = parts[1:]
    return workspace.joinpath(*parts) if parts else workspace


def resolve_manifest_dir(config: Mapping[str, Any], workspace: str | Path) -> Path:
    return resolve_artifact_path(workspace, config["data"]["manifest_dir"])


def resolve_raw_root(
    config: Mapping[str, Any],
    repo_root: str | Path | None = None,
) -> Path:
    configured = config.get("data", {}).get("raw_root")
    if configured:
        return resolve_data_root(configured, repo_root=repo_root)
    return resolve_data_root(repo_root=repo_root)


def copy_snapshot(
    snapshot_dir: str | Path,
    workspace: str | Path,
    overwrite: bool = False,
) -> int:
    """Copy an attached Kaggle artifact snapshot into the writable workspace.

    Returns the number of files copied.
    """
    source = Path(snapshot_dir)
    target = Path(workspace)
    if not source.exists():
        raise FileNotFoundError(f"Snapshot directory not found: {source}")
    copied = 0
    for item in source.rglob("*"):
        if not item.is_file():
            continue
        relative = item.relative_to(source)
        destination = target / relative
        if destination.exists() and not overwrite:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, destination)
        copied += 1
    return copied


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device": str(get_device()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except Exception:  # pragma: no cover - optional environment detail
        info["torchvision"] = None
    try:
        import numpy
        import pandas
        import sklearn

        info["numpy"] = numpy.__version__
        info["pandas"] = pandas.__version__
        info["scikit_learn"] = sklearn.__version__
    except Exception:  # pragma: no cover
        pass
    return info


def setup_session(
    seed: int = 42,
    workspace: str | Path | None = None,
    data_root: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Prepare a reproducible local/Kaggle session and return environment info."""
    set_seed(seed)
    configure_determinism()
    info = environment_info()
    info["workspace"] = str(resolve_workspace(workspace))
    try:
        info["data_root"] = str(resolve_data_root(data_root))
    except FileNotFoundError:
        info["data_root"] = None
    info["kaggle"] = is_kaggle()
    info["seed"] = seed
    if verbose:
        print("Cocoa MCSDR session")
        for key, value in info.items():
            print(f"  {key}: {value}")
    return info
