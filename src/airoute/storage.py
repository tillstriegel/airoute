"""Small, atomic project-local records. Credentials never belong in this store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError
from airoute.models import Recipe, RunRecord, ScanResult

T = TypeVar("T", bound=BaseModel)


def safe_name(value: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip(".-")[:100] or "record"
    if clean != value:
        clean += "-" + hashlib.sha256(value.encode()).hexdigest()[:8]
    return clean


class ProjectStore:
    def __init__(self, root: str | Path, state_dir: str | Path | None = None):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"Project directory does not exist: {self.root}")
        self.external = state_dir is not None
        self.path = (
            Path(state_dir).expanduser().absolute()
            if state_dir is not None
            else self.root / ".airoute"
        )
        self._directory()

    def _check_root(self, root: str) -> None:
        if root and Path(root).resolve() != self.root:
            raise ValueError(
                "State belongs to a different project root; use a separate state directory."
            )

    def _check_record(self, record: BaseModel) -> None:
        if isinstance(record, Recipe):
            self._check_root(record.project_root)
        elif isinstance(record, RunRecord) and record.recipe_snapshot:
            self._check_root(record.recipe_snapshot.project_root)

    def _directory(self, kind: str = "", *, create: bool = False) -> Path:
        if self.external:
            for parent in [*self.path.parents, self.path]:
                if parent.is_symlink():
                    raise ValueError(f"Refusing a symlinked state directory: {parent}")
        for directory in [self.path]:
            if directory.is_symlink():
                raise ValueError(f"Refusing a symlinked state directory: {directory}")
            if directory.exists() and not directory.is_dir():
                raise ValueError(f"State path is not a directory: {directory}")
            if create:
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.external:
            owner = self.path / "project.json"
            if owner.is_symlink():
                raise ValueError("Refusing a symlinked state ownership record.")
            if owner.exists():
                if owner.stat().st_size > 8192:
                    raise ValueError("Invalid state ownership record.")
                data = json.loads(owner.read_text())
                if data.get("project_root") != str(self.root):
                    raise ValueError(
                        "State belongs to a different project root; use a separate state directory."
                    )
            elif self.path.exists():
                if any(self.path.iterdir()):
                    raise ValueError(
                        "External state directory is unbound and not empty; choose a new directory."
                    )
                if create:
                    with owner.open("x", encoding="utf-8") as out:
                        json.dump({"project_root": str(self.root)}, out)
        if kind:
            directory = self.path / kind
            if directory.is_symlink():
                raise ValueError(f"Refusing a symlinked state directory: {directory}")
            if directory.exists() and not directory.is_dir():
                raise ValueError(f"State path is not a directory: {directory}")
            if create:
                directory.mkdir(mode=0o700, exist_ok=True)
        return self.path / kind if kind else self.path

    def _write(self, path: Path, record: BaseModel, *, compact: bool = False) -> Path:
        if path.is_symlink():
            raise ValueError(f"Refusing a symlinked state file: {path}")
        payload = record.model_dump_json(indent=None if compact else 2)
        fd, tmp = tempfile.mkstemp(prefix=".airoute-", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(payload + "\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return path

    @staticmethod
    def _read(path: Path, cls: type[T]) -> T:
        if path.is_symlink():
            raise ValueError(f"Refusing a symlinked record: {path}")
        limit = 256 if cls is ScanResult else 50
        if path.stat().st_size > limit * 1024 * 1024:
            raise ValueError(f"Record exceeds the {limit} MiB read limit: {path.name}")
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save_scan(self, scan: ScanResult) -> Path:
        self._check_root(scan.project_root)
        return self._write(self._directory(create=True) / "scan.json", scan, compact=True)

    def load_scan(self) -> ScanResult | None:
        path = self._directory() / "scan.json"
        scan = self._read(path, ScanResult) if path.exists() else None
        if scan:
            self._check_root(scan.project_root)
        return scan

    def save_recipe(self, recipe: Recipe) -> Path:
        self._check_root(recipe.project_root)
        return self._write(
            self._directory("recipes", create=True) / (safe_name(recipe.route_id) + ".json"), recipe
        )

    def load_recipe(self, id_or_path: str | Path) -> Recipe:
        direct = Path(id_or_path).expanduser()
        if direct.is_file():
            recipe = self._read(direct, Recipe)
            self._check_root(recipe.project_root)
            return recipe
        local = self._directory("recipes") / (safe_name(str(id_or_path)) + ".json")
        if local.is_file():
            recipe = self._read(local, Recipe)
            self._check_root(recipe.project_root)
            return recipe
        candidates = [r for r in self.list_recipes() if str(id_or_path) in (r.route_id, r.name)]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(f"Recipe not found: {id_or_path}. Run 'airoute plan ROUTE' first.")

    def list_recipes(self) -> list[Recipe]:
        return self._list("recipes", Recipe)

    def save_run(self, run: RunRecord) -> Path:
        if run.recipe_snapshot:
            self._check_root(run.recipe_snapshot.project_root)
        return self._write(
            self._directory("runs", create=True) / (safe_name(run.id) + ".json"), run
        )

    def list_runs(self) -> list[RunRecord]:
        return sorted(self._list("runs", RunRecord), key=lambda r: r.started_at, reverse=True)

    def _list(self, kind: str, cls: type[T]) -> list[T]:
        directory = self._directory(kind)
        if not directory.exists():
            return []
        records = []
        for path in sorted(directory.glob("*.json")):
            try:
                record = self._read(path, cls)
                self._check_record(record)
                records.append(record)
            except (OSError, ValueError, ValidationError, json.JSONDecodeError) as error:
                warnings.warn(
                    f"Skipped unreadable {kind} record {path.name}: {type(error).__name__}",
                    stacklevel=2,
                )
        return records
