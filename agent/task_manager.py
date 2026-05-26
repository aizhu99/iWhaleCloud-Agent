from __future__ import annotations

import concurrent.futures
import uuid
from pathlib import Path
from typing import Any

from agent.config import Settings
from agent.context_manager import ContextManager
from agent.controller import ExecutionController
from agent.llm import create_backends, load_text_prompt
from agent.local_runtime import LocalRuntime
from agent.models import TaskRecord, utc_now_iso
from agent.skill_packages import SkillPackageRegistry
from agent.workspace import WorkspaceStore


class TaskManager:
    def __init__(
        self,
        *,
        settings: Settings,
        induce_schema_error_once: bool = False,
    ) -> None:
        self.settings = settings
        project_root = Path(__file__).resolve().parent.parent
        self.workspace = WorkspaceStore(settings.workspace_root, settings.artifact_excerpt_chars)
        self.package_registry = SkillPackageRegistry([project_root / "Kami", project_root / "skill_packages"])
        planner, critic, active_backend = create_backends(
            backend_name=settings.llm_backend,
            base_url=settings.api_base_url,
            api_key=settings.api_key,
            model=settings.model,
            max_context_chars=settings.max_context_chars,
            max_retries=settings.llm_max_retries,
            retry_backoff_seconds=settings.llm_retry_backoff_seconds,
            induce_schema_error_once=induce_schema_error_once,
        )
        self.active_backend = active_backend
        self.controller = ExecutionController(
            settings=settings,
            workspace=self.workspace,
            package_registry=self.package_registry,
            planner=planner,
            critic=critic,
            context_manager=ContextManager(settings.max_context_chars, settings.recent_event_limit),
            local_runtime=LocalRuntime(max_output_chars=settings.command_output_chars),
            system_prompt=load_text_prompt(project_root / "agent/prompts/system_prompt.txt"),
            critic_prompt=load_text_prompt(project_root / "agent/prompts/critic_prompt.txt"),
        )
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=settings.background_workers)
        self.futures: dict[str, concurrent.futures.Future[TaskRecord]] = {}

    def submit(self, text: str, constraints: dict | None = None) -> TaskRecord:
        now = utc_now_iso()
        task = TaskRecord(
            id=uuid.uuid4().hex,
            text=text,
            constraints=constraints or {},
            status="queued",
            created_at=now,
            updated_at=now,
        )
        self.workspace.upsert_task(task)
        self.futures[task.id] = self.executor.submit(self.controller.run_task, task)
        return task

    def run_sync(self, text: str, constraints: dict | None = None) -> TaskRecord:
        task = self.submit(text, constraints)
        self.futures[task.id].result(timeout=120)
        loaded = self.get_task(task.id)
        if not loaded:
            raise RuntimeError(f"Task disappeared: {task.id}")
        return loaded

    def get_task(self, task_id: str) -> TaskRecord | None:
        return self.workspace.get_task(task_id)

    def list_tasks(self) -> list[dict[str, Any]]:
        return [task.to_dict() for task in self.workspace.list_tasks()]

    def get_events(self, task_id: str) -> list[dict]:
        return [event.to_dict() for event in self.workspace.list_events(task_id)]

    def list_artifacts(self) -> list[dict]:
        return [artifact.to_dict() for artifact in self.workspace.list_artifacts()]

    def artifact_path(self, artifact_id: str) -> str | None:
        artifact = self.workspace.get_artifact_metadata(artifact_id)
        return artifact.path if artifact else None

    def runtime_info(self) -> dict[str, Any]:
        return {
            "active_backend": self.active_backend,
            "configured_backend": self.settings.llm_backend,
            "api_key_present": bool(self.settings.api_key),
            "api_base_url": self.settings.api_base_url,
            "model": self.settings.model,
            "workspace_root": str(self.settings.workspace_root),
            "skill_packages": [package["package_id"] for package in self.package_registry.summarize_packages()],
        }
