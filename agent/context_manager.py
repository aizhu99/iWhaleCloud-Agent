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
        manifests: list[dict[str, Any]],
        plan: list[PlanStep],
        completed_steps: list[str],
        recent_events: list[EventRecord],
        artifacts: list[ArtifactRecord],
        last_observation: dict[str, Any] | None,
    ) -> dict[str, Any]:
        skill_summaries = []
        for manifest in manifests:
            skill_summaries.append(
                {
                    "name": manifest["name"],
                    "description": manifest["description"],
                    "input_schema": manifest["input_schema"],
                    "side_effects": manifest["side_effects"],
                    "verify_hints": manifest["verify_hints"],
                    "cost_model": manifest["cost_model"],
                }
            )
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
            }
            for artifact in artifacts
        ]
        snapshot = {
            "task": {
                "id": task.id,
                "text": task.text,
                "constraints": task.constraints,
            },
            "available_skills": skill_summaries,
            "state": {
                "plan": [step.to_dict() for step in plan],
                "completed_steps": completed_steps,
                "last_observation": last_observation,
            },
            "recent_events": event_summaries,
            "artifacts": artifact_summaries,
            "instructions": {
                "context_limit_note": "Use artifact metadata by default and request read_artifact only when necessary.",
                "repair_note": "If dry-run, call_skill, or critic feedback reports retryable issues, repair arguments and retry.",
            },
        }
        raw = str(snapshot)
        if len(raw) > self.max_context_chars:
            snapshot["recent_events"] = event_summaries[-max(3, self.recent_event_limit // 2) :]
            snapshot["artifacts"] = artifact_summaries[-4:]
            if snapshot["state"]["last_observation"]:
                snapshot["state"]["last_observation"] = {
                    "summary": clip_text(str(snapshot["state"]["last_observation"]), self.max_context_chars // 4)
                }
        return snapshot
