from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class ArtifactRecord:
    id: str
    task_id: str | None
    skill_name: str
    skill_version: str
    type: str
    mime: str
    path: str
    size: int
    hash: str
    cache_key: str
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ArtifactRecord":
        return cls(**payload)


@dataclass(slots=True)
class EventRecord:
    timestamp: str
    task_id: str
    type: str
    step_id: str | None
    message: str
    tool_name: str | None
    input_digest: str | None
    output_digest: str | None
    latency_ms: int | None
    error: dict[str, Any] | None
    cache_hit: bool = False
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EventRecord":
        return cls(**payload)


@dataclass(slots=True)
class TaskResult:
    summary: str | None = None
    artifact_ids: list[str] = field(default_factory=list)
    artifact_paths: list[str] = field(default_factory=list)
    raw_final: dict[str, Any] | None = None
    package_outputs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskResult":
        return cls(**payload)


@dataclass(slots=True)
class TaskRecord:
    id: str
    text: str
    constraints: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"
    created_at: str = ""
    updated_at: str = ""
    error: str | None = None
    result: TaskResult | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.result:
            payload["result"] = self.result.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskRecord":
        result_payload = payload.get("result")
        result = TaskResult.from_dict(result_payload) if result_payload else None
        task = cls(
            id=payload["id"],
            text=payload["text"],
            constraints=payload.get("constraints", {}),
            status=payload.get("status", "queued"),
            created_at=payload.get("created_at", ""),
            updated_at=payload.get("updated_at", ""),
            error=payload.get("error"),
            result=result,
        )
        return task


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
