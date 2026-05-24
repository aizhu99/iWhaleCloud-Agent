from __future__ import annotations

import time
from typing import Any

from agent.config import Settings
from agent.context_manager import ContextManager
from agent.llm import CriticBackend, CriticContext, PlannerBackend, PlannerContext
from agent.models import EventRecord, TaskRecord, TaskResult, utc_now_iso
from agent.protocol import (
    Action,
    CallSkillAction,
    CriticReviewAction,
    DryRunAction,
    FinalAction,
    InspectArtifactsAction,
    PlanAction,
    PlanStep,
    ReadArtifactAction,
    action_to_dict,
)
from agent.utils import build_digest
from agent.workspace import WorkspaceStore
from skills.registry import SkillRegistry


class ExecutionController:
    def __init__(
        self,
        *,
        settings: Settings,
        workspace: WorkspaceStore,
        registry: SkillRegistry,
        planner: PlannerBackend,
        critic: CriticBackend,
        context_manager: ContextManager,
        system_prompt: str,
        critic_prompt: str,
    ) -> None:
        self.settings = settings
        self.workspace = workspace
        self.registry = registry
        self.planner = planner
        self.critic = critic
        self.context_manager = context_manager
        self.system_prompt = system_prompt
        self.critic_prompt = critic_prompt

    def run_task(self, task: TaskRecord) -> TaskRecord:
        task.status = "running"
        task.updated_at = utc_now_iso()
        self.workspace.upsert_task(task)

        plan: list[PlanStep] = []
        completed_steps: list[str] = []
        retries: dict[str, int] = {}
        last_observation: dict[str, Any] | None = None
        selected_artifact_ids: list[str] = []

        try:
            for _ in range(self.settings.max_iterations):
                snapshot = self.context_manager.build_snapshot(
                    task=task,
                    manifests=self.registry.summarize_manifests(),
                    plan=plan,
                    completed_steps=completed_steps,
                    recent_events=self.workspace.list_events(task.id),
                    artifacts=self.workspace.list_artifacts(task.id),
                    last_observation=last_observation,
                )
                action = self.planner.next_action(PlannerContext(system_prompt=self.system_prompt, snapshot=snapshot))
                observation, cache_hit = self._handle_action(task, action)
                last_observation = observation
                step_id = getattr(action, "step_id", None)
                success = bool(observation.get("success", observation.get("pass", action.action in {"plan", "final"})))

                if step_id and success and step_id not in completed_steps:
                    completed_steps.append(step_id)
                if action.action == "call_skill" and observation.get("artifact_id"):
                    artifact_id = observation["artifact_id"]
                    if artifact_id not in selected_artifact_ids:
                        selected_artifact_ids.append(artifact_id)
                if action.action in {"dry_run", "call_skill", "critic_review"} and not success:
                    key = step_id or action.action
                    retries[key] = retries.get(key, 0) + 1
                    if retries[key] > self.settings.max_step_retries:
                        raise RuntimeError(f"Step {key} exceeded retry limit {self.settings.max_step_retries}")
                if isinstance(action, PlanAction):
                    plan = action.steps
                if isinstance(action, FinalAction):
                    final_artifact_ids = action.artifact_ids or selected_artifact_ids
                    artifact_paths = []
                    for artifact_id in final_artifact_ids:
                        artifact = self.workspace.get_artifact_metadata(artifact_id)
                        if artifact:
                            artifact_paths.append(artifact.path)
                    task.result = TaskResult(
                        summary=action.summary,
                        artifact_ids=final_artifact_ids,
                        artifact_paths=artifact_paths,
                        raw_final=observation,
                    )
                    task.status = "succeeded"
                    task.updated_at = utc_now_iso()
                    self.workspace.upsert_task(task)
                    return task
            raise RuntimeError("Executor reached max iterations without finalizing.")
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
            task.updated_at = utc_now_iso()
            self.workspace.upsert_task(task)
            self._log_event(
                task_id=task.id,
                event_type="task_failed",
                step_id=None,
                message=str(exc),
                tool_name=None,
                input_payload={"task_id": task.id},
                output_payload={"error": str(exc)},
                latency_ms=0,
                error={"message": str(exc)},
                cache_hit=False,
            )
            return task

    def _handle_action(self, task: TaskRecord, action: Action) -> tuple[dict[str, Any], bool]:
        started = time.perf_counter()
        cache_hit = False
        if isinstance(action, PlanAction):
            observation = {"action": "plan", "success": True, "steps": [step.to_dict() for step in action.steps]}
        elif isinstance(action, DryRunAction):
            result = self.registry.dry_run(action.skill_name, action.args)
            observation = {
                "action": "dry_run",
                "success": result.success,
                "skill_name": action.skill_name,
                "normalized_args": result.normalized_args,
                "estimated_cost": result.estimated_cost,
                "error": result.error.to_dict() if result.error else None,
            }
        elif isinstance(action, CallSkillAction):
            result, cache_hit = self.registry.execute(task.id, action.skill_name, action.args)
            observation = {
                "action": "call_skill",
                "success": result.success,
                "skill_name": action.skill_name,
                "artifact_id": result.metrics.get("artifact_id"),
                "artifact_path": result.artifact_path,
                "metrics": result.metrics,
                "meta": result.meta,
                "error": result.error.to_dict() if result.error else None,
            }
        elif isinstance(action, InspectArtifactsAction):
            observation = {
                "action": "inspect_artifacts",
                "success": True,
                "artifacts": [artifact.to_dict() for artifact in self.workspace.list_artifacts(task.id)],
            }
        elif isinstance(action, ReadArtifactAction):
            observation = {
                "action": "read_artifact",
                "success": True,
                "artifact": self.workspace.read_artifact(action.artifact_id, action.mode, action.range),
            }
        elif isinstance(action, CriticReviewAction):
            artifact_payloads = []
            artifact_ids = action.artifact_ids or [artifact.id for artifact in self.workspace.list_artifacts(task.id)]
            for artifact_id in artifact_ids:
                artifact = self.workspace.get_artifact_metadata(artifact_id)
                if artifact:
                    artifact_payloads.append(artifact.to_dict())
            critic_result = self.critic.review(
                CriticContext(
                    system_prompt=self.critic_prompt,
                    goal=task.text,
                    constraints=task.constraints,
                    artifacts=artifact_payloads,
                    observations={"recent_events": [event.to_dict() for event in self.workspace.list_events(task.id)[-6:]]},
                )
            )
            observation = {
                "action": "critic_review",
                "pass": critic_result.passed,
                "issues": [issue.to_dict() for issue in critic_result.issues],
            }
        elif isinstance(action, FinalAction):
            observation = {"action": "final", "success": True, "summary": action.summary, "artifact_ids": action.artifact_ids}
        else:
            raise ValueError(f"Unsupported action: {action.action}")

        latency_ms = int((time.perf_counter() - started) * 1000)
        self._log_event(
            task_id=task.id,
            event_type=action.action,
            step_id=getattr(action, "step_id", None),
            message=self._event_message(action, observation, cache_hit),
            tool_name=getattr(action, "skill_name", action.action),
            input_payload=action_to_dict(action),
            output_payload=observation,
            latency_ms=latency_ms,
            error=observation.get("error"),
            cache_hit=cache_hit,
        )
        return observation, cache_hit

    def _event_message(self, action: Action, observation: dict[str, Any], cache_hit: bool) -> str:
        if action.action == "plan":
            return f"Generated plan with {len(observation.get('steps', []))} steps."
        if action.action == "dry_run":
            return f"Dry-run {'passed' if observation.get('success') else 'failed'} for {observation.get('skill_name')}."
        if action.action == "call_skill":
            return f"Skill {'reused cache' if cache_hit else 'executed'} for {observation.get('skill_name')}."
        if action.action == "critic_review":
            return "Critic review passed." if observation.get("pass") else "Critic review found issues."
        if action.action == "final":
            return "Task finalized."
        return f"Executed {action.action}."

    def _log_event(
        self,
        *,
        task_id: str,
        event_type: str,
        step_id: str | None,
        message: str,
        tool_name: str | None,
        input_payload: dict[str, Any],
        output_payload: dict[str, Any],
        latency_ms: int,
        error: dict[str, Any] | None,
        cache_hit: bool,
    ) -> None:
        self.workspace.log_event(
            EventRecord(
                timestamp=utc_now_iso(),
                task_id=task_id,
                type=event_type,
                step_id=step_id,
                message=message,
                tool_name=tool_name,
                input_digest=build_digest(input_payload),
                output_digest=build_digest(output_payload),
                latency_ms=latency_ms,
                error=error,
                cache_hit=cache_hit,
            )
        )
