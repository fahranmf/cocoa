"""Bootstrap notebook untuk lingkungan lokal maupun Kaggle.

Tugas:
- Menemukan ``src/cocoa_mcsdr`` (cwd, parent, atau ``/kaggle/input``).
- Menambahkan parent package ke ``sys.path`` agar ``import cocoa_mcsdr`` jalan.
- Mengisi default env ``COCOA_WORKSPACE`` (Kaggle) dan ``COCOA_DATA_ROOT``.
- Menyediakan ``restore_snapshot()`` untuk menyalin snapshot artefak dari
  sesi sebelumnya (Kaggle Input) ke workspace yang writable.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _is_kaggle() -> bool:
    return Path("/kaggle").exists()


def _kaggle_input() -> Path:
    return Path("/kaggle/input")


def _kaggle_search(
    relative: str,
    root: str | Path | None = None,
    max_depth: int = 4,
) -> list[Path]:
    """Find ``relative`` under ``/kaggle/input`` at depths 1..``max_depth``.

    Kaggle mounts datasets either directly (``/kaggle/input/<dataset>``) or
    nested (``/kaggle/input/datasets/<user>/<dataset>``), so a fixed-depth
    glob is not enough.
    """
    base = _kaggle_input() if root is None else Path(root)
    if not base.is_dir():
        return []
    matches: list[Path] = []
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * depth + [relative])
        for path in sorted(base.glob(pattern)):
            if path not in matches:
                matches.append(path)
    return matches


def _kaggle_dirs(
    root: str | Path | None = None,
    max_depth: int = 4,
) -> list[Path]:
    """Return all directories under the Kaggle input root up to ``max_depth``."""
    base = _kaggle_input() if root is None else Path(root)
    if not base.is_dir():
        return []
    dirs: list[Path] = []
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * depth)
        for path in sorted(base.glob(pattern)):
            if path.is_dir() and path not in dirs:
                dirs.append(path)
    return dirs


def _candidate_base_dirs() -> list[Path]:
    here = Path(__file__).resolve()
    cwd = Path.cwd().resolve()
    dirs: list[Path] = []
    for base in (cwd, *cwd.parents, *here.parents):
        if base not in dirs:
            dirs.append(base)
    return dirs


def find_code_root(kaggle_root: str | Path | None = None) -> Path | None:
    if kaggle_root is None:
        env_root = os.environ.get("COCOA_CODE_ROOT")
        if env_root:
            candidate = Path(env_root).expanduser()
            for package_parent in (candidate / "src", candidate):
                if (package_parent / "cocoa_mcsdr").is_dir():
                    return candidate.resolve()
        for base in _candidate_base_dirs():
            if (base / "src" / "cocoa_mcsdr").is_dir():
                return base
    package_dirs = _kaggle_search("src/cocoa_mcsdr", root=kaggle_root)
    package_dirs += _kaggle_search("cocoa_mcsdr", root=kaggle_root)
    for package_dir in package_dirs:
        if package_dir.is_dir():
            if package_dir.parent.name == "src":
                return package_dir.parent.parent.resolve()
            return package_dir.parent.resolve()
    return None


def _package_parent_for(code_root: Path) -> Path | None:
    for candidate in (code_root / "src", code_root):
        if (candidate / "cocoa_mcsdr").is_dir():
            return candidate
    return None


CLASS_DIRS = ("healthy", "black_pod_rot", "monilia")


def _looks_like_raw_dataset(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_dir() for name in CLASS_DIRS)


def find_data_root(kaggle_root: str | Path | None = None) -> Path | None:
    if kaggle_root is None:
        env_value = os.environ.get("COCOA_DATA_ROOT")
        if env_value:
            candidate = Path(env_value).expanduser()
            if candidate.is_dir():
                return candidate.resolve()
        for base in _candidate_base_dirs():
            candidate = base / "cocoa_dataset"
            if candidate.is_dir():
                return candidate.resolve()
    for candidate in _kaggle_search("cocoa_dataset", root=kaggle_root):
        if candidate.is_dir():
            return candidate.resolve()
    # Dataset Kaggle yang di-upload langsung berisi folder kelas di root-nya.
    for candidate in _kaggle_dirs(root=kaggle_root):
        if _looks_like_raw_dataset(candidate):
            return candidate.resolve()
    return None


CODE_ROOT = find_code_root()
PACKAGE_PARENT = _package_parent_for(CODE_ROOT) if CODE_ROOT is not None else None
if PACKAGE_PARENT is not None:
    if str(PACKAGE_PARENT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_PARENT))
    os.environ.setdefault("COCOA_CODE_ROOT", str(CODE_ROOT))

if _is_kaggle():
    os.environ.setdefault("COCOA_WORKSPACE", "/kaggle/working/cocoa-artifacts")

DATA_ROOT = find_data_root()
if DATA_ROOT is not None:
    os.environ.setdefault("COCOA_DATA_ROOT", str(DATA_ROOT))


def _snapshot_dirs() -> list[Path]:
    candidates: list[Path] = []
    env_dir = os.environ.get("COCOA_SNAPSHOT_DIR")
    if env_dir and Path(env_dir).expanduser().is_dir():
        candidates.append(Path(env_dir).expanduser().resolve())
    for marker in ("manifests", "runs"):
        for directory in _kaggle_search(marker):
            if directory.is_dir():
                parent = directory.parent.resolve()
                if parent not in candidates:
                    candidates.append(parent)
    return candidates


def restore_snapshot(workspace: str | Path | None = None, verbose: bool = True) -> int:
    """Salin snapshot artefak yang di-attach ke workspace (tidak menimpa file baru)."""
    if workspace is None:
        workspace = os.environ.get("COCOA_WORKSPACE")
        if not workspace:
            if not _is_kaggle():
                return 0
            workspace = "/kaggle/working/cocoa-artifacts"
    target = Path(workspace).resolve()
    copied = 0
    snapshots = _snapshot_dirs()
    for snapshot in snapshots:
        if snapshot == target or snapshot == target.parent:
            continue
        for item in snapshot.rglob("*"):
            if not item.is_file():
                continue
            relative = item.relative_to(snapshot)
            destination = target / relative
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
            copied += 1
    if verbose:
        if snapshots:
            names = ", ".join(str(path) for path in snapshots)
            print(f"Snapshot restore: {copied} file baru dari [{names}] ke {target}")
        else:
            print("Snapshot restore: tidak ada snapshot terpasang (no-op)")
    return copied


print(f"Bootstrap package_parent: {PACKAGE_PARENT}")
print(f"Bootstrap code_root: {CODE_ROOT}")
print(f"Bootstrap data_root: {DATA_ROOT}")
print(f"Bootstrap workspace: {os.environ.get('COCOA_WORKSPACE')}")
