from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agent.config import Settings
from agent.context_manager import ContextManager
from agent.llm import CriticBackend, CriticContext, PlannerBackend, PlannerContext
from agent.local_runtime import LocalRuntime
from agent.models import EventRecord, TaskRecord, TaskResult, utc_now_iso
from agent.protocol import (
    Action,
    CriticReviewAction,
    DiscoverSkillsAction,
    DryRunCommandAction,
    ExecuteCommandAction,
    FinalAction,
    InspectArtifactsAction,
    InspectSkillFileAction,
    ObserveWorkspaceAction,
    PlanAction,
    PlanStep,
    ProposeCommandAction,
    ReadArtifactAction,
    ReadWorkspaceFileAction,
    RegisterArtifactAction,
    WriteWorkspaceFileAction,
    action_to_dict,
)
from agent.skill_packages import SkillPackageRegistry
from agent.utils import build_digest, normalize_value, stable_json_dumps
from agent.workspace import WorkspaceStore


class ExecutionController:
    def __init__(
        self,
        *,
        settings: Settings,
        workspace: WorkspaceStore,
        package_registry: SkillPackageRegistry,
        planner: PlannerBackend,
        critic: CriticBackend,
        context_manager: ContextManager,
        local_runtime: LocalRuntime,
        system_prompt: str,
        critic_prompt: str,
    ) -> None:
        self.settings = settings
        self.workspace = workspace
        self.package_registry = package_registry
        self.planner = planner
        self.critic = critic
        self.context_manager = context_manager
        self.local_runtime = local_runtime
        self.system_prompt = system_prompt
        self.critic_prompt = critic_prompt
        for backend in (self.planner, self.critic):
            backend.set_trace_callback(self._log_llm_trace)

    def run_task(self, task: TaskRecord) -> TaskRecord:
        task.status = "running"
        task.updated_at = utc_now_iso()
        self.workspace.upsert_task(task)

        plan: list[PlanStep] = []
        completed_steps: list[str] = []
        retries: dict[str, int] = {}
        last_observation: dict[str, Any] | None = None
        selected_artifact_ids: list[str] = []
        package_runs: dict[str, str] = {}
        package_outputs: list[dict[str, Any]] = []

        try:
            for _ in range(self.settings.max_iterations):
                snapshot = self.context_manager.build_snapshot(
                    task=task,
                    packages=self.package_registry.summarize_packages(),
                    plan=plan,
                    completed_steps=completed_steps,
                    recent_events=self.workspace.list_events(task.id),
                    artifacts=self.workspace.list_artifacts(task.id),
                    last_observation=last_observation,
                    package_runs=package_runs,
                )
                action = self.planner.next_action(PlannerContext(system_prompt=self.system_prompt, snapshot=snapshot))
                observation, cache_hit = self._handle_action(task, action, package_runs)
                last_observation = observation
                step_id = getattr(action, "step_id", None)
                success = bool(observation.get("success", observation.get("pass", action.action in {"plan", "final"})))

                if isinstance(action, PlanAction):
                    plan = action.steps
                if step_id and success and step_id not in completed_steps:
                    completed_steps.append(step_id)
                if observation.get("artifact_id"):
                    artifact_id = observation["artifact_id"]
                    if artifact_id not in selected_artifact_ids:
                        selected_artifact_ids.append(artifact_id)
                if action.action == "execute_command" and observation.get("candidate_outputs"):
                    package_outputs = observation["candidate_outputs"]
                if action.action in {"dry_run_command", "execute_command", "critic_review"} and not success:
                    key = step_id or action.action
                    retries[key] = retries.get(key, 0) + 1
                    if retries[key] > self.settings.max_step_retries:
                        raise RuntimeError(f"Step {key} exceeded retry limit {self.settings.max_step_retries}")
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
                        package_outputs=package_outputs,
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

    def _handle_action(
        self,
        task: TaskRecord,
        action: Action,
        package_runs: dict[str, str],
    ) -> tuple[dict[str, Any], bool]:
        started = time.perf_counter()
        cache_hit = False
        if isinstance(action, PlanAction):
            observation = {"action": "plan", "success": True, "steps": [step.to_dict() for step in action.steps]}
        elif isinstance(action, DiscoverSkillsAction):
            observation = {
                "action": "discover_skills",
                "success": True,
                "packages": self.package_registry.summarize_packages(),
            }
        elif isinstance(action, InspectSkillFileAction):
            package = self.package_registry.get_package(action.package_id)
            run_root = self._ensure_package_run(task.id, package.package_id, Path(package.root), package_runs)
            observation = {
                "action": "inspect_skill_file",
                "success": True,
                "package_id": package.package_id,
                "file": self.local_runtime.read_workspace_file(
                    workdir=run_root,
                    relative_path=action.relative_path,
                    start_line=action.start_line,
                    end_line=action.end_line,
                ),
            }
        elif isinstance(action, ProposeCommandAction):
            package = self.package_registry.get_package(action.package_id)
            observation = {
                "action": "propose_command",
                "success": True,
                "package_id": package.package_id,
                "command": action.command,
                "purpose": action.purpose,
                "notes": [
                    "The executor recorded the proposed command. Dry-run it before execution.",
                ],
            }
        elif isinstance(action, DryRunCommandAction):
            package = self.package_registry.get_package(action.package_id)
            run_root = self._ensure_package_run(task.id, package.package_id, Path(package.root), package_runs)
            observation = {
                "action": "dry_run_command",
                **self.local_runtime.dry_run_command(
                    workdir=run_root,
                    command=action.command,
                    purpose=action.purpose,
                    package_summary=package.to_dict(),
                ),
            }
            if not observation.get("success"):
                observation["error"] = {
                    "code": "command_dry_run_failed",
                    "message": "Command dry-run found issues or risks.",
                    "retryable": True,
                    "details": {
                        "issues": observation.get("issues", []),
                        "risk_flags": observation.get("risk_flags", []),
                    },
                }
        elif isinstance(action, ExecuteCommandAction):
            package = self.package_registry.get_package(action.package_id)
            run_root = self._ensure_package_run(task.id, package.package_id, Path(package.root), package_runs)
            result = self.local_runtime.execute_command(workdir=run_root, command=action.command)
            observation = {
                "action": "execute_command",
                "success": result.success,
                "package_id": package.package_id,
                "command": action.command,
                "purpose": action.purpose,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "changed_files": result.changed_files,
                "candidate_outputs": self._candidate_outputs(run_root, result.changed_files),
                "error": result.error,
            }
        elif isinstance(action, ObserveWorkspaceAction):
            package = self.package_registry.get_package(action.package_id)
            run_root = self._ensure_package_run(task.id, package.package_id, Path(package.root), package_runs)
            observation = {
                "action": "observe_workspace",
                "success": True,
                "package_id": package.package_id,
                "workspace": self.local_runtime.observe_workspace(
                    workdir=run_root,
                    focus_paths=action.focus_paths,
                ),
            }
        elif isinstance(action, ReadWorkspaceFileAction):
            package = self.package_registry.get_package(action.package_id)
            run_root = self._ensure_package_run(task.id, package.package_id, Path(package.root), package_runs)
            observation = {
                "action": "read_workspace_file",
                "success": True,
                "package_id": package.package_id,
                "file": self.local_runtime.read_workspace_file(
                    workdir=run_root,
                    relative_path=action.relative_path,
                    start_line=action.start_line,
                    end_line=action.end_line,
                ),
            }
        elif isinstance(action, WriteWorkspaceFileAction):
            package = self.package_registry.get_package(action.package_id)
            run_root = self._ensure_package_run(task.id, package.package_id, Path(package.root), package_runs)
            observation = {
                "action": "write_workspace_file",
                "success": True,
                "package_id": package.package_id,
                "file": self.local_runtime.write_workspace_file(
                    workdir=run_root,
                    relative_path=action.relative_path,
                    content=action.content,
                ),
            }
        elif isinstance(action, RegisterArtifactAction):
            package = self.package_registry.get_package(action.package_id)
            run_root = self._ensure_package_run(task.id, package.package_id, Path(package.root), package_runs)
            artifact_path = (run_root / action.relative_path).resolve()
            normalized_cache_key = self._artifact_cache_key(
                package.package_id,
                package.version,
                action.relative_path,
                task.text,
                task.constraints,
            )
            cached_artifact = self.workspace.find_cached_artifact(normalized_cache_key)
            if cached_artifact:
                artifact = self.workspace.clone_artifact_for_task(task.id, cached_artifact)
                cache_hit = True
            else:
                artifact_type = action.artifact_type or self._infer_artifact_type(artifact_path)
                mime = action.mime or self._infer_mime(artifact_path)
                artifact = self.workspace.register_artifact(
                    task_id=task.id,
                    skill_name=f"package:{package.package_id}",
                    skill_version=package.version,
                    artifact_type=artifact_type,
                    mime=mime,
                    path=artifact_path,
                    cache_key=normalized_cache_key,
                    meta={"package_id": package.package_id, "relative_path": action.relative_path},
                )
            observation = {
                "action": "register_artifact",
                "success": True,
                "package_id": package.package_id,
                "artifact_id": artifact.id,
                "artifact_path": artifact.path,
                "meta": artifact.meta,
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
                    task_id=task.id,
                    system_prompt=self.critic_prompt,
                    goal=task.text,
                    constraints=task.constraints,
                    artifacts=artifact_payloads,
                    observations={"recent_events": [event.to_dict() for event in self.workspace.list_events(task.id)[-8:]]},
                )
            )
            observation = {
                "action": "critic_review",
                "pass": critic_result.passed,
                "success": critic_result.passed,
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
            tool_name=getattr(action, "package_id", action.action),
            input_payload=action_to_dict(action),
            output_payload=observation,
            latency_ms=latency_ms,
            error=observation.get("error"),
            cache_hit=cache_hit,
        )
        return observation, cache_hit

    def _ensure_package_run(self, task_id: str, package_id: str, source_root: Path, package_runs: dict[str, str]) -> Path:
        if package_id in package_runs:
            return Path(package_runs[package_id])
        run_root = self.workspace.prepare_package_run(task_id=task_id, package_id=package_id, source_root=source_root)
        package_runs[package_id] = str(run_root.resolve())
        return run_root

    def _candidate_outputs(self, run_root: Path, changed_files: list[dict[str, Any]]) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        preferred_suffixes = {".pdf", ".png", ".jpg", ".jpeg", ".html", ".pptx"}
        for item in changed_files:
            relative_path = item["relative_path"]
            path = run_root / relative_path
            if path.suffix.lower() not in preferred_suffixes or not path.exists():
                continue
            candidates.append(
                {
                    "relative_path": relative_path,
                    "absolute_path": str(path.resolve()),
                    "size": path.stat().st_size,
                    "suffix": path.suffix.lower(),
                }
            )
        return candidates[:12]

    def _artifact_cache_key(
        self,
        package_id: str,
        package_version: str,
        relative_path: str,
        task_text: str,
        constraints: dict[str, Any],
    ) -> str:
        normalized = normalize_value(
            {
                "package_id": package_id,
                "package_version": package_version,
                "relative_path": relative_path,
                "task_text": task_text,
                "constraints": constraints,
            }
        )
        return f"package-output:{stable_json_dumps(normalized)}"

    def _infer_artifact_type(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return "pdf"
        if suffix in {".png", ".jpg", ".jpeg"}:
            return "image"
        if suffix == ".html":
            return "html"
        if suffix == ".pptx":
            return "pptx"
        return "file"

    def _infer_mime(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return "application/pdf"
        if suffix == ".png":
            return "image/png"
        if suffix in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if suffix == ".html":
            return "text/html; charset=utf-8"
        if suffix == ".pptx":
            return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        return "application/octet-stream"

    def _event_message(self, action: Action, observation: dict[str, Any], cache_hit: bool) -> str:
        if action.action == "plan":
            return f"Generated plan with {len(observation.get('steps', []))} steps."
        if action.action == "discover_skills":
            return "Listed available skill packages."
        if action.action == "inspect_skill_file":
            file_info = observation.get("file", {})
            return f"Read skill file {file_info.get('relative_path', '')}."
        if action.action == "propose_command":
            return "Recorded a proposed local command."
        if action.action == "dry_run_command":
            return f"Command dry-run {'passed' if observation.get('success') else 'failed'}."
        if action.action == "execute_command":
            return f"Command {'executed successfully' if observation.get('success') else 'failed'}."
        if action.action == "observe_workspace":
            return "Observed package workspace files."
        if action.action == "read_workspace_file":
            return "Read a workspace file excerpt."
        if action.action == "write_workspace_file":
            return "Wrote a workspace file."
        if action.action == "register_artifact":
            return "Reused cached artifact." if cache_hit else "Registered a package output as an artifact."
        if action.action == "inspect_artifacts":
            return "Listed current artifact metadata."
        if action.action == "read_artifact":
            return "Read an artifact excerpt or metadata."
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
                details=clip_payload(output_payload, self.settings.max_context_chars // 3),
            )
        )

    def _log_llm_trace(
        self,
        *,
        task_id: str,
        phase: str,
        step_id: str,
        message: str,
        payload: dict[str, Any],
    ) -> None:
        clipped = clip_payload(payload, self.settings.max_context_chars // 2)
        self.workspace.log_event(
            EventRecord(
                timestamp=utc_now_iso(),
                task_id=task_id,
                type=phase,
                step_id=step_id,
                message=message,
                tool_name="llm",
                input_digest=build_digest({"phase": phase, "step_id": step_id}),
                output_digest=build_digest(clipped),
                latency_ms=None,
                error=None,
                cache_hit=False,
                details=clipped,
            )
        )


def clip_payload(payload: dict[str, Any], max_chars: int) -> dict[str, Any]:
    serialized = json.dumps(payload, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return payload
    return {"summary": serialized[:max_chars] + f"...(truncated {len(serialized) - max_chars} chars)"}
