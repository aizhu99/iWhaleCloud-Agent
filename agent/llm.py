from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent.protocol import Action, parse_action_payload, parse_json_action, protocol_tool_definitions
from agent.review import CriticIssue, CriticResult
from agent.utils import clip_text


@dataclass(slots=True)
class PlannerContext:
    system_prompt: str
    snapshot: dict[str, Any]


@dataclass(slots=True)
class CriticContext:
    task_id: str
    system_prompt: str
    goal: str
    constraints: dict[str, Any]
    artifacts: list[dict[str, Any]]
    observations: dict[str, Any] | None = None


class TraceableBackend:
    def __init__(self) -> None:
        self._trace_callback: Callable[..., None] | None = None

    def set_trace_callback(self, callback: Callable[..., None]) -> None:
        self._trace_callback = callback

    def _emit_trace(
        self,
        *,
        task_id: str,
        phase: str,
        step_id: str,
        message: str,
        payload: dict[str, Any],
    ) -> None:
        if self._trace_callback:
            self._trace_callback(
                task_id=task_id,
                phase=phase,
                step_id=step_id,
                message=message,
                payload=payload,
            )


class PlannerBackend(TraceableBackend, ABC):
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def next_action(self, context: PlannerContext) -> Action:
        raise NotImplementedError


class CriticBackend(TraceableBackend, ABC):
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def review(self, context: CriticContext) -> CriticResult:
        raise NotImplementedError


class AnthropicHTTPMixin:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_context_chars: int,
        max_retries: int,
        retry_backoff_seconds: float,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_context_chars = max_context_chars
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def _post_messages_with_retry(
        self,
        *,
        payload: dict[str, Any],
        task_id: str,
        step_id: str,
        emit_trace: Callable[..., None],
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._post_messages(payload)
            except RuntimeError as exc:
                last_error = exc
                message = str(exc)
                retryable = "429" in message or "too many requests" in message.lower() or "5" in message[:2]
                emit_trace(
                    task_id=task_id,
                    phase="llm_retry",
                    step_id=step_id,
                    message=f"LLM request attempt {attempt} failed.",
                    payload={"attempt": attempt, "retryable": retryable, "error": message},
                )
                if not retryable or attempt >= self.max_retries:
                    break
                time.sleep(self.retry_backoff_seconds * attempt)
        raise RuntimeError(
            f"LLM request failed after {self.max_retries} attempts. Last error: {last_error}"
        ) from last_error

    def _post_messages(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self.base_url}/v1/messages",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Anthropic request failed: {exc.code} {detail}") from exc


class AnthropicPlannerBackend(AnthropicHTTPMixin, PlannerBackend):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_context_chars: int,
        max_retries: int,
        retry_backoff_seconds: float,
    ) -> None:
        PlannerBackend.__init__(self)
        AnthropicHTTPMixin.__init__(
            self,
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_context_chars=max_context_chars,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )
        self._native_tool_supported: bool | None = None

    def next_action(self, context: PlannerContext) -> Action:
        task_id = str(context.snapshot["task"]["id"])
        snapshot = clip_text(json.dumps(context.snapshot, ensure_ascii=False), self.max_context_chars)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1400,
            "system": context.system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return exactly one next action for the executor.\n"
                        "Prefer tool calling when available. Otherwise return strict JSON only.\n"
                        f"Context:\n{snapshot}"
                    ),
                }
            ],
        }
        if self._native_tool_supported is not False:
            payload["tools"] = protocol_tool_definitions()
        self._emit_trace(
            task_id=task_id,
            phase="llm_request",
            step_id="planner",
            message="Sent planner request to Anthropic.",
            payload={"backend": "anthropic", "request": payload},
        )
        response = self._post_messages_with_retry(
            payload=payload,
            task_id=task_id,
            step_id="planner",
            emit_trace=self._emit_trace,
        )
        content = response.get("content", [])
        tool_blocks = [block for block in content if block.get("type") == "tool_use"]
        if tool_blocks:
            self._native_tool_supported = True
            tool = tool_blocks[0]
            self._emit_trace(
                task_id=task_id,
                phase="llm_response",
                step_id="planner",
                message="Received planner tool-call response.",
                payload={"backend": "anthropic", "mode": "native_tool_call", "response": response},
            )
            return parse_action_payload({"action": tool["name"], **tool.get("input", {})})
        self._native_tool_supported = False
        self._emit_trace(
            task_id=task_id,
            phase="llm_response",
            step_id="planner",
            message="Received planner JSON response.",
            payload={"backend": "anthropic", "mode": "json_protocol", "response": response},
        )
        text = "\n".join(block.get("text", "") for block in content if block.get("type") == "text")
        return parse_json_action(text)


class AnthropicCriticBackend(AnthropicHTTPMixin, CriticBackend):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_context_chars: int,
        max_retries: int,
        retry_backoff_seconds: float,
    ) -> None:
        CriticBackend.__init__(self)
        AnthropicHTTPMixin.__init__(
            self,
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_context_chars=max_context_chars,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )

    def review(self, context: CriticContext) -> CriticResult:
        payload = {
            "model": self.model,
            "max_tokens": 1000,
            "system": context.system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Review the current result against the user goal and return strict JSON only.\n"
                        f"goal={context.goal}\n"
                        f"constraints={json.dumps(context.constraints, ensure_ascii=False)}\n"
                        f"artifacts={clip_text(json.dumps(context.artifacts, ensure_ascii=False), self.max_context_chars)}\n"
                        f"observations={clip_text(json.dumps(context.observations or {}, ensure_ascii=False), self.max_context_chars // 2)}"
                    ),
                }
            ],
        }
        self._emit_trace(
            task_id=context.task_id,
            phase="llm_request",
            step_id="critic",
            message="Sent critic request to Anthropic.",
            payload={"backend": "anthropic", "request": payload},
        )
        raw = self._post_messages_with_retry(
            payload=payload,
            task_id=context.task_id,
            step_id="critic",
            emit_trace=self._emit_trace,
        )
        self._emit_trace(
            task_id=context.task_id,
            phase="llm_response",
            step_id="critic",
            message="Received critic response from Anthropic.",
            payload={"backend": "anthropic", "response": raw},
        )
        text = "\n".join(block.get("text", "") for block in raw.get("content", []) if block.get("type") == "text")
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return CriticResult.from_dict(json.loads(match.group(0) if match else text))


class MockPlannerBackend(PlannerBackend):
    def __init__(self, induce_schema_error_once: bool = False) -> None:
        super().__init__()
        self.induce_schema_error_once = induce_schema_error_once
        self._errored_tasks: set[str] = set()

    def next_action(self, context: PlannerContext) -> Action:
        snapshot = context.snapshot
        task_id = str(snapshot["task"]["id"])
        self._emit_trace(
            task_id=task_id,
            phase="llm_request",
            step_id="planner",
            message="Mock planner received snapshot.",
            payload={"backend": "mock", "snapshot": snapshot},
        )
        action = self._plan_package_flow(task_id, snapshot, snapshot["state"].get("last_observation") or {})
        self._emit_trace(
            task_id=task_id,
            phase="llm_response",
            step_id="planner",
            message="Mock planner produced the next action.",
            payload={"backend": "mock", "action": action.to_dict()},
        )
        return action

    def _plan_package_flow(self, task_id: str, snapshot: dict[str, Any], last_observation: dict[str, Any]) -> Action:
        packages = snapshot.get("available_skill_packages", [])
        package_id = self._pick_package_id(snapshot, packages)
        completed_steps = set(snapshot.get("state", {}).get("completed_steps", []))
        task_text = str(snapshot["task"]["text"])
        constraints = snapshot["task"].get("constraints", {})
        package = next((item for item in packages if item["package_id"] == package_id), packages[0] if packages else None)
        output_path = self._output_relative_path(task_text)
        command = self._pick_package_command(task_text, constraints)

        if not snapshot["state"]["plan"]:
            return parse_action_payload(
                {
                    "action": "plan",
                    "steps": [
                        {"id": "step-discover", "description": "Discover the available skill packages and choose the right one."},
                        {"id": "step-inspect", "description": "Inspect the skill package documentation before acting."},
                        {"id": "step-prepare", "description": "Prepare a task-specific file in the package run workspace."},
                        {"id": "step-dry-run", "description": "Dry-run the local command before execution."},
                        {"id": "step-execute", "description": "Execute a dependency-light local command and observe outputs."},
                        {"id": "step-review", "description": "Register artifacts, run critic review, and finalize."}
                    ],
                }
            )
        if "step-discover" not in completed_steps:
            return parse_action_payload({"action": "discover_skills", "step_id": "step-discover", "query": snapshot["task"]["text"]})
        if "step-inspect" not in completed_steps:
            return parse_action_payload(
                {
                    "action": "inspect_skill_file",
                    "step_id": "step-inspect",
                    "package_id": package_id,
                    "relative_path": "SKILL.md",
                    "start_line": 1,
                    "end_line": 220,
                }
            )
        if "step-prepare" not in completed_steps:
            if not self._has_event(snapshot, "write_workspace_file"):
                return parse_action_payload(
                    {
                        "action": "write_workspace_file",
                        "step_id": "step-prepare",
                        "package_id": package_id,
                        "relative_path": output_path,
                        "content": self._build_mock_document(snapshot, package),
                    }
                )
            return parse_action_payload(
                {
                    "action": "read_workspace_file",
                    "step_id": "step-prepare",
                    "package_id": package_id,
                    "relative_path": output_path,
                    "start_line": 1,
                    "end_line": 160,
                }
            )
        if "step-dry-run" not in completed_steps:
            dry_run_command = command
            if self.induce_schema_error_once and task_id not in self._errored_tasks:
                self._errored_tasks.add(task_id)
                dry_run_command = " "
            return parse_action_payload(
                {
                    "action": "dry_run_command",
                    "step_id": "step-dry-run",
                    "package_id": package_id,
                    "command": dry_run_command,
                    "purpose": "Validate the selected local command before execution.",
                }
            )
        if last_observation.get("action") == "dry_run_command" and not last_observation.get("success"):
            return parse_action_payload(
                {
                    "action": "dry_run_command",
                    "step_id": "step-dry-run",
                    "package_id": package_id,
                    "command": command,
                    "purpose": "Retry with a known-safe local command.",
                }
            )
        if "step-execute" not in completed_steps:
            return parse_action_payload(
                {
                    "action": "execute_command",
                    "step_id": "step-execute",
                    "package_id": package_id,
                    "command": command,
                    "purpose": "Run a lightweight command that validates the executor flow without external render dependencies.",
                }
            )
        if not self._has_event(snapshot, "observe_workspace"):
            return parse_action_payload(
                {
                    "action": "observe_workspace",
                    "step_id": "step-review",
                    "package_id": package_id,
                    "focus_paths": ["outputs", "assets/templates", "scripts", "README.md"],
                }
            )
        if not self._has_event(snapshot, "register_artifact"):
            return parse_action_payload(
                {
                    "action": "register_artifact",
                    "step_id": "step-review",
                    "package_id": package_id,
                    "relative_path": output_path,
                }
            )
        if snapshot.get("artifacts") and not self._has_event(snapshot, "critic_review"):
            return parse_action_payload(
                {
                    "action": "critic_review",
                    "step_id": "step-review",
                    "artifact_ids": [artifact["id"] for artifact in snapshot.get("artifacts", [])],
                }
            )
        return parse_action_payload(
            {
                "action": "final",
                "summary": "The generic skill package flow completed successfully and produced a reviewable artifact.",
                "artifact_ids": [artifact["id"] for artifact in snapshot.get("artifacts", [])],
            }
        )

    def _pick_package_id(self, snapshot: dict[str, Any], packages: list[dict[str, Any]]) -> str:
        requested = str(snapshot["task"].get("constraints", {}).get("package_id", "")).strip().lower()
        if requested and any(item["package_id"] == requested for item in packages):
            return requested
        task_text = str(snapshot["task"]["text"]).lower()
        for item in packages:
            if item["package_id"] in task_text:
                return item["package_id"]
        return packages[0]["package_id"] if packages else "kami"

    def _pick_package_command(self, task_text: str, constraints: dict[str, Any]) -> str:
        explicit = constraints.get("command")
        if explicit:
            return str(explicit)
        return 'python -c "print(\'skill package mock execute ok\')"'

    def _output_relative_path(self, task_text: str) -> str:
        lowered = task_text.lower()
        if "landing" in lowered or "落地页" in task_text or "网页" in task_text:
            return "outputs/landing-page.html"
        if "image" in lowered or "封面图" in task_text:
            return "outputs/cover.html"
        return "outputs/brief.html"

    def _build_mock_document(
        self,
        snapshot: dict[str, Any],
        package: dict[str, Any] | None,
        repaired: bool = False,
    ) -> str:
        task_text = str(snapshot["task"]["text"])
        constraints = snapshot["task"].get("constraints", {})
        title = str(constraints.get("title") or "Digital Worker Skill Package Demo")
        subtitle = str(constraints.get("subtitle") or "Generic agent skill executor validation")
        goal = clip_text(task_text, 140)
        status = "Repaired revision" if repaired else "Draft revision"
        date_text = "2026.05.26"
        description = clip_text(f"{title}. {subtitle}. {goal}", 96)
        keywords = "agent,kami,skill executor,workspace"
        author = str(constraints.get("author") or "Digital Worker Agent")
        package_name = package["name"] if package else "skill package"
        return "\n".join(
            [
                "<!doctype html>",
                '<html lang="zh-CN">',
                "<head>",
                '  <meta charset="utf-8">',
                f"  <title>{title}</title>",
                f'  <meta name="author" content="{author}">',
                f'  <meta name="description" content="{description}">',
                f'  <meta name="keywords" content="{keywords}">',
                "  <style>",
                "    body { font-family: 'Microsoft YaHei', 'PingFang SC', sans-serif; margin: 40px; color: #20303a; }",
                "    h1 { margin-bottom: 8px; }",
                "    .subtitle { color: #1f6b75; margin-bottom: 20px; }",
                "    .meta { color: #60707b; font-size: 14px; margin-bottom: 20px; }",
                "    .card { border: 1px solid #d7c6b5; border-radius: 16px; padding: 18px; background: #fffdf9; }",
                "    ul { line-height: 1.6; }",
                "  </style>",
                "</head>",
                "<body>",
                f"  <h1>{title}</h1>",
                f'  <div class="subtitle">{subtitle}</div>',
                f'  <div class="meta">{date_text} | {status} | package={package_name}</div>',
                '  <div class="card">',
                f"    <p><strong>任务目标：</strong>{goal}</p>",
                "    <ul>",
                "      <li>执行器通过通用协议发现并读取 skill package 文档。</li>",
                "      <li>执行器在本地工作区写入交付文件，再执行本地命令。</li>",
                "      <li>执行器记录完整事件流，并在产物注册后触发审稿验收。</li>",
                "    </ul>",
                "  </div>",
                "</body>",
                "</html>",
            ]
        )

    def _has_event(self, snapshot: dict[str, Any], event_type: str) -> bool:
        return any(event["type"] == event_type for event in snapshot["recent_events"])


class MockCriticBackend(CriticBackend):
    def __init__(self) -> None:
        super().__init__()

    def review(self, context: CriticContext) -> CriticResult:
        self._emit_trace(
            task_id=context.task_id,
            phase="llm_request",
            step_id="critic",
            message="Mock critic received review context.",
            payload={"backend": "mock", "artifacts": context.artifacts, "observations": context.observations or {}},
        )
        issues: list[CriticIssue] = []
        if not context.artifacts:
            issues.append(
                CriticIssue(
                    severity="high",
                    message="No registered artifact was produced in the workspace yet.",
                    repair_suggestion="Inspect workspace outputs or register the intended deliverable file.",
                    retryable=True,
                )
            )
        result = CriticResult(passed=len(issues) == 0, issues=issues)
        self._emit_trace(
            task_id=context.task_id,
            phase="llm_response",
            step_id="critic",
            message="Mock critic produced review result.",
            payload={"backend": "mock", "result": result.to_dict()},
        )
        return result


def load_text_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def create_backends(
    *,
    backend_name: str,
    base_url: str,
    api_key: str | None,
    model: str,
    max_context_chars: int,
    max_retries: int,
    retry_backoff_seconds: float,
    induce_schema_error_once: bool = False,
) -> tuple[PlannerBackend, CriticBackend, str]:
    if backend_name == "mock":
        return MockPlannerBackend(induce_schema_error_once=induce_schema_error_once), MockCriticBackend(), "mock"
    if backend_name == "anthropic":
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when backend=anthropic")
        return (
            AnthropicPlannerBackend(
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_context_chars=max_context_chars,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
            ),
            AnthropicCriticBackend(
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_context_chars=max_context_chars,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
            ),
            "anthropic",
        )
    if backend_name == "auto":
        if api_key and os.getenv("EXECUTOR_FORCE_MOCK") != "1":
            return create_backends(
                backend_name="anthropic",
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_context_chars=max_context_chars,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
                induce_schema_error_once=induce_schema_error_once,
            )
        return create_backends(
            backend_name="mock",
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_context_chars=max_context_chars,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            induce_schema_error_once=induce_schema_error_once,
        )
    raise ValueError(f"Unsupported LLM backend: {backend_name}")
