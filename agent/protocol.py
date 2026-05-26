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
class DiscoverSkillsAction:
    action: str
    step_id: str
    query: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class InspectSkillFileAction:
    action: str
    step_id: str
    package_id: str
    relative_path: str
    start_line: int = 1
    end_line: int = 200

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProposeCommandAction:
    action: str
    step_id: str
    package_id: str
    command: str
    purpose: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DryRunCommandAction:
    action: str
    step_id: str
    package_id: str
    command: str
    purpose: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExecuteCommandAction:
    action: str
    step_id: str
    package_id: str
    command: str
    purpose: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ObserveWorkspaceAction:
    action: str
    step_id: str
    package_id: str
    focus_paths: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReadWorkspaceFileAction:
    action: str
    step_id: str
    package_id: str
    relative_path: str
    start_line: int = 1
    end_line: int = 120

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WriteWorkspaceFileAction:
    action: str
    step_id: str
    package_id: str
    relative_path: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RegisterArtifactAction:
    action: str
    step_id: str
    package_id: str
    relative_path: str
    artifact_type: str | None = None
    mime: str | None = None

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


Action = (
    PlanAction
    | DiscoverSkillsAction
    | InspectSkillFileAction
    | ProposeCommandAction
    | DryRunCommandAction
    | ExecuteCommandAction
    | ObserveWorkspaceAction
    | ReadWorkspaceFileAction
    | WriteWorkspaceFileAction
    | RegisterArtifactAction
    | InspectArtifactsAction
    | ReadArtifactAction
    | CriticReviewAction
    | FinalAction
)


def parse_action_payload(payload: dict[str, Any]) -> Action:
    action = payload.get("action")
    if action == "plan":
        return PlanAction(action="plan", steps=[PlanStep(**step) for step in payload["steps"]])
    if action == "discover_skills":
        return DiscoverSkillsAction(action="discover_skills", step_id=payload["step_id"], query=payload.get("query"))
    if action == "inspect_skill_file":
        return InspectSkillFileAction(
            action="inspect_skill_file",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            relative_path=payload["relative_path"],
            start_line=payload.get("start_line", 1),
            end_line=payload.get("end_line", 200),
        )
    if action == "propose_command":
        return ProposeCommandAction(
            action="propose_command",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            command=payload["command"],
            purpose=payload["purpose"],
        )
    if action == "dry_run_command":
        return DryRunCommandAction(
            action="dry_run_command",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            command=payload["command"],
            purpose=payload["purpose"],
        )
    if action == "execute_command":
        return ExecuteCommandAction(
            action="execute_command",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            command=payload["command"],
            purpose=payload["purpose"],
        )
    if action == "observe_workspace":
        return ObserveWorkspaceAction(
            action="observe_workspace",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            focus_paths=payload.get("focus_paths"),
        )
    if action == "read_workspace_file":
        return ReadWorkspaceFileAction(
            action="read_workspace_file",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            relative_path=payload["relative_path"],
            start_line=payload.get("start_line", 1),
            end_line=payload.get("end_line", 120),
        )
    if action == "write_workspace_file":
        return WriteWorkspaceFileAction(
            action="write_workspace_file",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            relative_path=payload["relative_path"],
            content=payload["content"],
        )
    if action == "register_artifact":
        return RegisterArtifactAction(
            action="register_artifact",
            step_id=payload["step_id"],
            package_id=payload["package_id"],
            relative_path=payload["relative_path"],
            artifact_type=payload.get("artifact_type"),
            mime=payload.get("mime"),
        )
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
            "description": "Create or refine a step-by-step execution plan for the current skill package task.",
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
                                "acceptance_hint": {"type": "string"},
                            },
                            "required": ["id", "description"],
                        },
                    }
                },
                "required": ["steps"],
            },
        },
        {
            "name": "discover_skills",
            "description": "List available skill packages and decide which one fits the current task.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "query": {"type": "string"},
                },
                "required": ["step_id"],
            },
        },
        {
            "name": "inspect_skill_file",
            "description": "Read a specific package file in a limited line range before editing or executing commands.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "relative_path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["step_id", "package_id", "relative_path"],
            },
        },
        {
            "name": "propose_command",
            "description": "Record a proposed local command before dry-running or executing it.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "command": {"type": "string"},
                    "purpose": {"type": "string"},
                },
                "required": ["step_id", "package_id", "command", "purpose"],
            },
        },
        {
            "name": "dry_run_command",
            "description": "Validate a local command shape and likely outputs without executing it.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "command": {"type": "string"},
                    "purpose": {"type": "string"},
                },
                "required": ["step_id", "package_id", "command", "purpose"],
            },
        },
        {
            "name": "execute_command",
            "description": "Execute a local command inside the selected skill package run workspace.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "command": {"type": "string"},
                    "purpose": {"type": "string"},
                },
                "required": ["step_id", "package_id", "command", "purpose"],
            },
        },
        {
            "name": "observe_workspace",
            "description": "Inspect package workspace files and candidate outputs after execution.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "focus_paths": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["step_id", "package_id"],
            },
        },
        {
            "name": "read_workspace_file",
            "description": "Read part of a workspace file such as generated HTML, logs, or config files.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "relative_path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["step_id", "package_id", "relative_path"],
            },
        },
        {
            "name": "write_workspace_file",
            "description": "Write or overwrite a file inside the selected package run workspace.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "relative_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["step_id", "package_id", "relative_path", "content"],
            },
        },
        {
            "name": "register_artifact",
            "description": "Register a generated workspace file as a final artifact for delivery, cache reuse, and critic review.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "package_id": {"type": "string"},
                    "relative_path": {"type": "string"},
                    "artifact_type": {"type": "string"},
                    "mime": {"type": "string"},
                },
                "required": ["step_id", "package_id", "relative_path"],
            },
        },
        {
            "name": "inspect_artifacts",
            "description": "List workspace artifact metadata only.",
            "input_schema": {
                "type": "object",
                "properties": {"step_id": {"type": "string"}},
                "required": ["step_id"],
            },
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
                            "end": {"type": "integer", "minimum": 1},
                        },
                    },
                },
                "required": ["step_id", "artifact_id"],
            },
        },
        {
            "name": "critic_review",
            "description": "Run an independent critic review against the current artifact set.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "artifact_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["step_id"],
            },
        },
        {
            "name": "final",
            "description": "Finish the task with a short summary and the selected artifact ids.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "artifact_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["summary", "artifact_ids"],
            },
        },
    ]
