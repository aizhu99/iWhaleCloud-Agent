from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from agent.utils import extract_json_block


@dataclass(slots=True)
class PlanStep:
    id: str
    description: str
    acceptance_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PlanAction:
    action: str
    steps: list[PlanStep]

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "steps": [step.to_dict() for step in self.steps]}


@dataclass(slots=True)
class DryRunAction:
    action: str
    step_id: str
    skill_name: str
    args: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CallSkillAction:
    action: str
    step_id: str
    skill_name: str
    args: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class InspectArtifactsAction:
    action: str
    step_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReadArtifactAction:
    action: str
    step_id: str
    artifact_id: str
    mode: str = "metadata"
    range: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CriticReviewAction:
    action: str
    step_id: str
    artifact_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FinalAction:
    action: str
    summary: str
    artifact_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Action = PlanAction | DryRunAction | CallSkillAction | InspectArtifactsAction | ReadArtifactAction | CriticReviewAction | FinalAction


def parse_action_payload(payload: dict[str, Any]) -> Action:
    action = payload.get("action")
    if action == "plan":
        return PlanAction(action="plan", steps=[PlanStep(**step) for step in payload["steps"]])
    if action == "dry_run":
        return DryRunAction(action="dry_run", step_id=payload["step_id"], skill_name=payload["skill_name"], args=payload["args"])
    if action == "call_skill":
        return CallSkillAction(action="call_skill", step_id=payload["step_id"], skill_name=payload["skill_name"], args=payload["args"])
    if action == "inspect_artifacts":
        return InspectArtifactsAction(action="inspect_artifacts", step_id=payload["step_id"])
    if action == "read_artifact":
        return ReadArtifactAction(
            action="read_artifact",
            step_id=payload["step_id"],
            artifact_id=payload["artifact_id"],
            mode=payload.get("mode", "metadata"),
            range=payload.get("range"),
        )
    if action == "critic_review":
        return CriticReviewAction(
            action="critic_review",
            step_id=payload["step_id"],
            artifact_ids=payload.get("artifact_ids", []),
        )
    if action == "final":
        return FinalAction(action="final", summary=payload["summary"], artifact_ids=payload.get("artifact_ids", []))
    raise ValueError(f"Unsupported action payload: {payload}")


def parse_json_action(text: str) -> Action:
    return parse_action_payload(json.loads(extract_json_block(text)))


def action_to_dict(action: Action) -> dict[str, Any]:
    return action.to_dict()


def protocol_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "plan",
            "description": "Create or refine an execution plan.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "description": {"type": "string"},
                                "acceptance_hint": {"type": "string"}
                            },
                            "required": ["id", "description"]
                        }
                    }
                },
                "required": ["steps"]
            }
        },
        {
            "name": "dry_run",
            "description": "Validate skill arguments and estimate cost without creating artifacts.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "skill_name": {"type": "string"},
                    "args": {"type": "object"}
                },
                "required": ["step_id", "skill_name", "args"]
            }
        },
        {
            "name": "call_skill",
            "description": "Execute a skill with validated arguments.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "skill_name": {"type": "string"},
                    "args": {"type": "object"}
                },
                "required": ["step_id", "skill_name", "args"]
            }
        },
        {
            "name": "inspect_artifacts",
            "description": "List workspace artifact metadata only.",
            "input_schema": {
                "type": "object",
                "properties": {"step_id": {"type": "string"}},
                "required": ["step_id"]
            }
        },
        {
            "name": "read_artifact",
            "description": "Read limited artifact metadata or a short excerpt.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "artifact_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["metadata", "excerpt"]},
                    "range": {
                        "type": "object",
                        "properties": {
                            "start": {"type": "integer", "minimum": 0},
                            "end": {"type": "integer", "minimum": 1}
                        }
                    }
                },
                "required": ["step_id", "artifact_id"]
            }
        },
        {
            "name": "critic_review",
            "description": "Run an independent critic review for the produced artifacts.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "artifact_ids": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["step_id"]
            }
        },
        {
            "name": "final",
            "description": "Finish the task with a summary and the selected artifacts.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "artifact_ids": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["summary", "artifact_ids"]
            }
        }
    ]
