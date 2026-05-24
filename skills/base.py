from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SkillError:
    code: str
    message: str
    retryable: bool = False
    field_errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DryRunResult:
    success: bool
    normalized_args: dict[str, Any] | None = None
    estimated_cost: dict[str, Any] = field(default_factory=dict)
    error: SkillError | None = None


@dataclass(slots=True)
class SkillExecutionResult:
    success: bool
    artifact_path: str | None = None
    artifact_type: str | None = None
    mime: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: SkillError | None = None


class BaseSkillHandler(ABC):
    def __init__(self) -> None:
        self.execution_count = 0

    @abstractmethod
    def dry_run(self, args: dict[str, Any], manifest: dict[str, Any]) -> DryRunResult:
        raise NotImplementedError

    @abstractmethod
    def execute(self, args: dict[str, Any], manifest: dict[str, Any], output_path: Path) -> SkillExecutionResult:
        raise NotImplementedError
