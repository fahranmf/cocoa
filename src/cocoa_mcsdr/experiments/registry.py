"""Resumable experiment registry with deterministic run fingerprints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from cocoa_mcsdr.config import canonical_json, default_repo_root
from cocoa_mcsdr.utils.io import read_json, sha256_file, sha256_text, write_json_atomic


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "run"


def make_run_id(experiment: str, seed: int, fingerprint: str) -> str:
    return f"{slugify(str(experiment))}-s{int(seed)}-{fingerprint[:8]}"


def _package_source_root(code_root: str | Path) -> Path:
    root = Path(code_root)
    if (root / "src" / "cocoa_mcsdr").is_dir():
        return root / "src" / "cocoa_mcsdr"
    if (root / "cocoa_mcsdr").is_dir():
        return root / "cocoa_mcsdr"
    return root


def compute_code_hash(code_root: str | Path | None = None) -> str:
    """Hash every Python source file under the package."""
    root = Path(code_root) if code_root is not None else default_repo_root()
    package_root = _package_source_root(root)
    if not package_root.exists():
        return sha256_text("missing-package")
    files = sorted(
        (path for path in package_root.rglob("*.py") if "__pycache__" not in path.parts),
        key=lambda p: p.relative_to(package_root).as_posix(),
    )
    parts: list[str] = []
    for path in files:
        relative = path.relative_to(package_root).as_posix()
        parts.append(f"{relative}:{sha256_file(path)}")
    return sha256_text("\n".join(parts))


def compute_run_fingerprint(
    config: Mapping[str, Any],
    manifest_checksums: Mapping[str, str],
    code_hash: str,
    seed: int,
) -> str:
    payload = {
        "config": canonical_json(config),
        "manifests": dict(sorted(manifest_checksums.items())),
        "code_hash": code_hash,
        "seed": int(seed),
    }
    return sha256_text(canonical_json(payload))


@dataclass
class RunContext:
    registry: "RunRegistry"
    run_id: str
    experiment: str
    seed: int
    fingerprint: str
    code_hash: str
    manifest_checksums: dict[str, str]
    config: dict[str, Any]
    run_dir: Path
    status: dict[str, Any]

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.json"

    @property
    def status_path(self) -> Path:
        return self.run_dir / "status.json"

    @property
    def history_path(self) -> Path:
        return self.run_dir / "history.csv"

    @property
    def best_checkpoint_path(self) -> Path:
        return self.run_dir / "best.pt"

    @property
    def last_checkpoint_path(self) -> Path:
        return self.run_dir / "last.pt"

    @property
    def metrics_val_path(self) -> Path:
        return self.run_dir / "metrics_val.json"

    @property
    def metrics_test_path(self) -> Path:
        return self.run_dir / "metrics_test.json"

    @property
    def predictions_val_path(self) -> Path:
        return self.run_dir / "predictions_val.csv"

    @property
    def predictions_test_path(self) -> Path:
        return self.run_dir / "predictions_test.csv"

    @property
    def disagreement_val_path(self) -> Path:
        return self.run_dir / "disagreement_val.json"

    @property
    def disagreement_train_path(self) -> Path:
        return self.run_dir / "disagreement_train.json"

    @property
    def efficiency_path(self) -> Path:
        return self.run_dir / "efficiency.json"

    @property
    def log_path(self) -> Path:
        return self.run_dir / "log.txt"

    def read_status(self) -> dict[str, Any]:
        self.status = read_json(self.status_path)
        return self.status

    def _write_status(self) -> None:
        write_json_atomic(self.status_path, self.status)

    def mark_running(self) -> None:
        self.status["status"] = "running"
        self.status["started_at"] = self.status.get("started_at") or utc_now()
        self.status["finished_at"] = None
        self.status["error"] = None
        self._write_status()

    def update_status(self, **fields: Any) -> None:
        """Update arbitrary metadata fields in status.json atomically."""
        self.status.update(fields)
        self._write_status()

    def mark_completed(self) -> None:
        self.status["status"] = "completed"
        self.status["finished_at"] = utc_now()
        self.status["error"] = None
        self._write_status()

    def mark_failed(self, error: str) -> None:
        self.status["status"] = "failed"
        self.status["finished_at"] = utc_now()
        self.status["error"] = str(error)
        self._write_status()

    def mark_final(self) -> None:
        if self.read_status().get("status") != "completed":
            raise RuntimeError("Only completed runs can be marked as final")
        self.status["final"] = True
        self._write_status()

    def mark_test_evaluated(self) -> None:
        if not self.read_status().get("final", False):
            raise PermissionError("Test evaluation is only allowed for final runs")
        self.status["test_evaluated"] = True
        self.status["test_evaluated_at"] = utc_now()
        self._write_status()

    @property
    def is_completed(self) -> bool:
        return self.read_status().get("status") == "completed"

    @property
    def is_final(self) -> bool:
        return bool(self.read_status().get("final", False))

    @property
    def was_test_evaluated(self) -> bool:
        return bool(self.read_status().get("test_evaluated", False))


class RunRegistry:
    def __init__(
        self,
        workspace: str | Path,
        code_root: str | Path | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.runs_dir = self.workspace / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.code_root = Path(code_root) if code_root is not None else default_repo_root()
        self.code_hash = compute_code_hash(self.code_root)

    def create_or_load(
        self,
        experiment: str,
        config: Mapping[str, Any],
        seed: int,
        manifest_checksums: Mapping[str, str],
        final: bool = False,
    ) -> RunContext:
        manifest_map = {str(k): str(v) for k, v in sorted(manifest_checksums.items())}
        fingerprint = compute_run_fingerprint(config, manifest_map, self.code_hash, seed)
        run_id = make_run_id(experiment, seed, fingerprint)
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        status_path = run_dir / "status.json"
        config_path = run_dir / "config.json"
        if status_path.exists():
            status = read_json(status_path)
            run_config = read_json(config_path) if config_path.exists() else dict(config)
            context = RunContext(
                registry=self,
                run_id=run_id,
                experiment=str(status.get("experiment", experiment)),
                seed=int(status.get("seed", seed)),
                fingerprint=str(status.get("fingerprint", fingerprint)),
                code_hash=str(status.get("code_hash", self.code_hash)),
                manifest_checksums=dict(status.get("manifest_checksums", manifest_map)),
                config=run_config,
                run_dir=run_dir,
                status=status,
            )
            if context.fingerprint != fingerprint:
                raise RuntimeError(
                    f"Run fingerprint mismatch for {run_id}: existing={context.fingerprint}, computed={fingerprint}"
                )
            if final and not context.is_final and context.is_completed:
                context.mark_final()
            elif final and not context.is_completed:
                context.status["final"] = True
                context._write_status()
            context.read_status()
            return context

        now = utc_now()
        status = {
            "run_id": run_id,
            "experiment": str(experiment),
            "seed": int(seed),
            "status": "pending",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "error": None,
            "fingerprint": fingerprint,
            "code_hash": self.code_hash,
            "manifest_checksums": manifest_map,
            "final": bool(final),
            "test_evaluated": False,
            "test_evaluated_at": None,
        }
        write_json_atomic(status_path, status)
        write_json_atomic(config_path, dict(config))
        return RunContext(
            registry=self,
            run_id=run_id,
            experiment=str(experiment),
            seed=int(seed),
            fingerprint=fingerprint,
            code_hash=self.code_hash,
            manifest_checksums=manifest_map,
            config=dict(config),
            run_dir=run_dir,
            status=status,
        )

    def load(self, run_id: str) -> RunContext:
        run_dir = self.runs_dir / run_id
        status_path = run_dir / "status.json"
        config_path = run_dir / "config.json"
        if not status_path.exists():
            raise FileNotFoundError(f"Run not found: {run_id}")
        status = read_json(status_path)
        config = read_json(config_path) if config_path.exists() else {}
        return RunContext(
            registry=self,
            run_id=run_id,
            experiment=str(status.get("experiment", "")),
            seed=int(status.get("seed", 0)),
            fingerprint=str(status.get("fingerprint", "")),
            code_hash=str(status.get("code_hash", "")),
            manifest_checksums=dict(status.get("manifest_checksums", {})),
            config=config,
            run_dir=run_dir,
            status=status,
        )

    def list_runs(self) -> list[RunContext]:
        contexts: list[RunContext] = []
        if not self.runs_dir.exists():
            return contexts
        for run_dir in sorted(self.runs_dir.iterdir()):
            if (run_dir / "status.json").exists():
                contexts.append(self.load(run_dir.name))
        return contexts
