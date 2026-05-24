from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class CriticIssue:
    severity: str
    message: str
    repair_suggestion: str
    retryable: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class CriticResult:
    passed: bool
    issues: list[CriticIssue] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"pass": self.passed, "issues": [issue.to_dict() for issue in self.issues]}

    @classmethod
    def from_dict(cls, payload: dict) -> "CriticResult":
        return cls(
            passed=payload.get("pass", False),
            issues=[CriticIssue(**issue) for issue in payload.get("issues", [])],
        )
