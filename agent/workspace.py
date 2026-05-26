from __future__ import annotations

import json
import shutil
import re
import struct
import threading
import uuid
from pathlib import Path
from typing import Any

from agent.models import ArtifactRecord, EventRecord, TaskRecord, utc_now_iso
from agent.utils import build_digest, clip_text, ensure_parent


class WorkspaceStore:
    def __init__(self, root: Path, artifact_excerpt_chars: int = 320) -> None:
        self.root = root
        self.artifacts_dir = self.root / "artifacts"
        self.runs_dir = self.root / "runs"
        self.artifacts_index_path = self.root / "artifacts.json"
        self.tasks_index_path = self.root / "tasks.json"
        self.events_path = self.root / "events.jsonl"
        self.artifact_excerpt_chars = artifact_excerpt_chars
        self._lock = threading.RLock()
        self._bootstrap()

    def _bootstrap(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        for path, default in ((self.artifacts_index_path, []), (self.tasks_index_path, [])):
            ensure_parent(path)
            if not path.exists():
                path.write_text(json.dumps(default, ensure_ascii=False, indent=2), encoding="utf-8")
        if not self.events_path.exists():
            ensure_parent(self.events_path)
            self.events_path.write_text("", encoding="utf-8")

    def _read_json(self, path: Path, default: Any) -> Any:
        with self._lock:
            if not path.exists():
                return default
            raw = path.read_text(encoding="utf-8").strip()
            if not raw:
                return default
            return json.loads(raw)

    def _write_json(self, path: Path, payload: Any) -> None:
        with self._lock:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def new_artifact_path(self, extension: str) -> Path:
        return self.artifacts_dir / f"{uuid.uuid4().hex}.{extension.lstrip('.')}"

    def prepare_package_run(self, *, task_id: str, package_id: str, source_root: Path) -> Path:
        target = self.runs_dir / task_id / package_id
        with self._lock:
            if target.exists():
                return target
            if target.parent.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source_root, target, dirs_exist_ok=True)
        return target

    def list_artifacts(self, task_id: str | None = None) -> list[ArtifactRecord]:
        artifacts = [ArtifactRecord.from_dict(item) for item in self._read_json(self.artifacts_index_path, [])]
        if task_id:
            artifacts = [artifact for artifact in artifacts if artifact.task_id == task_id]
        return artifacts

    def get_artifact_metadata(self, artifact_id: str) -> ArtifactRecord | None:
        for artifact in self.list_artifacts():
            if artifact.id == artifact_id:
                return artifact
        return None

    def find_cached_artifact(self, cache_key: str) -> ArtifactRecord | None:
        for artifact in self.list_artifacts():
            if artifact.cache_key == cache_key:
                return artifact
        return None

    def register_artifact(
        self,
        *,
        task_id: str,
        skill_name: str,
        skill_version: str,
        artifact_type: str,
        mime: str,
        path: Path,
        cache_key: str,
        meta: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        file_bytes = path.read_bytes()
        derived_meta = self._extract_artifact_meta(path, artifact_type)
        record = ArtifactRecord(
            id=uuid.uuid4().hex,
            task_id=task_id,
            skill_name=skill_name,
            skill_version=skill_version,
            type=artifact_type,
            mime=mime,
            path=str(path.resolve()),
            size=len(file_bytes),
            hash=build_digest(file_bytes.decode("latin-1", errors="ignore")),
            cache_key=cache_key,
            meta={**derived_meta, **(meta or {})},
            created_at=utc_now_iso(),
        )
        with self._lock:
            artifacts = self._read_json(self.artifacts_index_path, [])
            artifacts.append(record.to_dict())
            self._write_json(self.artifacts_index_path, artifacts)
        return record

    def clone_artifact_for_task(self, task_id: str, source: ArtifactRecord) -> ArtifactRecord:
        record = ArtifactRecord(
            id=uuid.uuid4().hex,
            task_id=task_id,
            skill_name=source.skill_name,
            skill_version=source.skill_version,
            type=source.type,
            mime=source.mime,
            path=source.path,
            size=source.size,
            hash=source.hash,
            cache_key=source.cache_key,
            meta=dict(source.meta),
            created_at=utc_now_iso(),
        )
        with self._lock:
            artifacts = self._read_json(self.artifacts_index_path, [])
            artifacts.append(record.to_dict())
            self._write_json(self.artifacts_index_path, artifacts)
        return record

    def _extract_artifact_meta(self, path: Path, artifact_type: str) -> dict[str, Any]:
        if artifact_type == "pdf":
            raw = path.read_bytes().decode("latin-1", errors="ignore")
            pages = max(1, raw.count("/Type /Page"))
            matches = re.findall(r"\(([^)]{1,200})\)\s*Tj", raw)
            excerpt = " ".join(matches).strip()
            return {"pages": pages, "text_excerpt": clip_text(excerpt, self.artifact_excerpt_chars)}
        if artifact_type == "image":
            raw = path.read_bytes()
            if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24:
                width, height = struct.unpack(">II", raw[16:24])
                return {"width": width, "height": height, "format": "PNG"}
        return {}

    def read_artifact(self, artifact_id: str, mode: str = "metadata", char_range: dict[str, int] | None = None) -> dict[str, Any]:
        artifact = self.get_artifact_metadata(artifact_id)
        if not artifact:
            raise FileNotFoundError(f"Artifact not found: {artifact_id}")
        if mode == "metadata":
            return artifact.to_dict()
        if mode == "excerpt":
            excerpt = str(artifact.meta.get("text_excerpt", ""))
            if char_range:
                start = max(char_range.get("start", 0), 0)
                end = max(char_range.get("end", len(excerpt)), start + 1)
                excerpt = excerpt[start:end]
            return {"id": artifact.id, "type": artifact.type, "path": artifact.path, "excerpt": clip_text(excerpt, self.artifact_excerpt_chars)}
        raise ValueError(f"Unsupported read mode: {mode}")

    def log_event(self, event: EventRecord) -> None:
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    def list_events(self, task_id: str | None = None) -> list[EventRecord]:
        with self._lock:
            lines = self.events_path.read_text(encoding="utf-8").splitlines()
        events = [EventRecord.from_dict(json.loads(line)) for line in lines if line.strip()]
        if task_id:
            events = [event for event in events if event.task_id == task_id]
        return events

    def upsert_task(self, task: TaskRecord) -> None:
        with self._lock:
            tasks = [TaskRecord.from_dict(item) for item in self._read_json(self.tasks_index_path, [])]
            replaced = False
            for index, current in enumerate(tasks):
                if current.id == task.id:
                    tasks[index] = task
                    replaced = True
                    break
            if not replaced:
                tasks.append(task)
            self._write_json(self.tasks_index_path, [item.to_dict() for item in tasks])

    def get_task(self, task_id: str) -> TaskRecord | None:
        tasks = [TaskRecord.from_dict(item) for item in self._read_json(self.tasks_index_path, [])]
        for task in tasks:
            if task.id == task_id:
                return task
        return None

    def list_tasks(self) -> list[TaskRecord]:
        tasks = [TaskRecord.from_dict(item) for item in self._read_json(self.tasks_index_path, [])]
        tasks.sort(key=lambda item: item.updated_at, reverse=True)
        return tasks
