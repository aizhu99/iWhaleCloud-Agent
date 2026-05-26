from __future__ import annotations

from typing import Any

from agent.models import ArtifactRecord, EventRecord, TaskRecord
from agent.protocol import PlanStep
from agent.utils import clip_text


class ContextManager:
    def __init__(self, max_context_chars: int, recent_event_limit: int) -> None:
        self.max_context_chars = max_context_chars
        self.recent_event_limit = recent_event_limit

    def build_snapshot(
        self,
        *,
        task: TaskRecord,
        packages: list[dict[str, Any]],
        plan: list[PlanStep],
        completed_steps: list[str],
        recent_events: list[EventRecord],
        artifacts: list[ArtifactRecord],
        last_observation: dict[str, Any] | None,
        package_runs: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        package_summaries = [
            {
                "package_id": package["package_id"],
                "name": package["name"],
                "description": package["description"],
                "root": package["root"],
                "key_files": package.get("key_files", [])[:6],
                "script_files": package.get("script_files", [])[:10],
                "output_hints": package.get("output_hints", []),
                "command_examples": package.get("command_examples", [])[:6],
                "notes": package.get("notes", []),
            }
            for package in packages
        ]
        event_summaries = [
            {
                "type": event.type,
                "message": event.message,
                "step_id": event.step_id,
                "cache_hit": event.cache_hit,
                "error": event.error,
            }
            for event in recent_events[-self.recent_event_limit :]
        ]
        artifact_summaries = [
            {
                "id": artifact.id,
                "type": artifact.type,
                "mime": artifact.mime,
                "path": artifact.path,
                "size": artifact.size,
                "meta": artifact.meta,
                "skill_name": artifact.skill_name,
            }
            for artifact in artifacts
        ]
        snapshot = {
            "task": {
                "id": task.id,
                "text": task.text,
                "constraints": task.constraints,
            },
            "available_skill_packages": package_summaries,
            "state": {
                "plan": [step.to_dict() for step in plan],
                "completed_steps": completed_steps,
                "last_observation": last_observation,
                "package_runs": package_runs or {},
            },
            "recent_events": event_summaries,
            "artifacts": artifact_summaries,
            "instructions": {
                "context_limit_note": "Use metadata by default. Read only the specific file ranges or artifact excerpts you need.",
                "package_execution_note": "For skill packages, inspect docs first, then propose and dry-run commands before executing them.",
                "repair_note": "If any retryable error appears, revise parameters, file content, or commands and try again.",
            },
        }
        raw = str(snapshot)
        if len(raw) > self.max_context_chars:
            snapshot["recent_events"] = event_summaries[-max(4, self.recent_event_limit // 2) :]
            snapshot["artifacts"] = artifact_summaries[-4:]
            snapshot["available_skill_packages"] = package_summaries[:4]
            if snapshot["state"]["last_observation"]:
                snapshot["state"]["last_observation"] = {
                    "summary": clip_text(str(snapshot["state"]["last_observation"]), self.max_context_chars // 4)
                }
        return snapshot
