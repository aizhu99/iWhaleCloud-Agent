from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.protocol import Action, parse_action_payload, parse_json_action, protocol_tool_definitions
from agent.review import CriticIssue, CriticResult
from agent.utils import clip_text


@dataclass(slots=True)
class PlannerContext:
    system_prompt: str
    snapshot: dict[str, Any]


@dataclass(slots=True)
class CriticContext:
    system_prompt: str
    goal: str
    constraints: dict[str, Any]
    artifacts: list[dict[str, Any]]
    observations: dict[str, Any] | None = None


class PlannerBackend(ABC):
    @abstractmethod
    def next_action(self, context: PlannerContext) -> Action:
        raise NotImplementedError


class CriticBackend(ABC):
    @abstractmethod
    def review(self, context: CriticContext) -> CriticResult:
        raise NotImplementedError


class AnthropicPlannerBackend(PlannerBackend):
    def __init__(self, *, base_url: str, api_key: str, model: str, max_context_chars: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_context_chars = max_context_chars
        self._native_tool_supported: bool | None = None

    def next_action(self, context: PlannerContext) -> Action:
        snapshot = clip_text(json.dumps(context.snapshot, ensure_ascii=False), self.max_context_chars)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1200,
            "system": context.system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return exactly one next action for the executor.\n"
                        "If tool calling works, emit a tool call. Otherwise emit strict JSON only.\n"
                        f"Context:\n{snapshot}"
                    ),
                }
            ],
        }
        if self._native_tool_supported is not False:
            payload["tools"] = protocol_tool_definitions()
        response = self._post_messages(payload)
        content = response.get("content", [])
        tool_blocks = [block for block in content if block.get("type") == "tool_use"]
        if tool_blocks:
            self._native_tool_supported = True
            tool = tool_blocks[0]
            return parse_action_payload({"action": tool["name"], **tool.get("input", {})})
        self._native_tool_supported = False
        text = "\n".join(block.get("text", "") for block in content if block.get("type") == "text")
        return parse_json_action(text)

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
            raise RuntimeError(f"Anthropic planner request failed: {exc.code} {detail}") from exc


class AnthropicCriticBackend(CriticBackend):
    def __init__(self, *, base_url: str, api_key: str, model: str, max_context_chars: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_context_chars = max_context_chars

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
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = json.loads(response.read().decode("utf-8"))
        text = "\n".join(block.get("text", "") for block in raw.get("content", []) if block.get("type") == "text")
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return CriticResult.from_dict(json.loads(match.group(0) if match else text))


class MockPlannerBackend(PlannerBackend):
    def __init__(self, induce_schema_error_once: bool = False) -> None:
        self.induce_schema_error_once = induce_schema_error_once
        self._errored_tasks: set[str] = set()

    def next_action(self, context: PlannerContext) -> Action:
        snapshot = context.snapshot
        plan = snapshot["state"]["plan"]
        task_id = snapshot["task"]["id"]
        if not plan:
            skill_name = self._select_skill(snapshot)
            return parse_action_payload(
                {
                    "action": "plan",
                    "steps": [
                        {"id": "step-plan", "description": "Understand the task and pick a skill."},
                        {"id": "step-dry-run", "description": f"Dry-run the {skill_name} skill."},
                        {"id": "step-act", "description": f"Execute the {skill_name} skill."},
                        {"id": "step-review", "description": "Run critic review and verify outputs."},
                    ],
                }
            )

        last_observation = snapshot["state"].get("last_observation") or {}
        if not self._has_event(snapshot, "dry_run"):
            skill_name = self._select_skill(snapshot)
            return parse_action_payload(
                {
                    "action": "dry_run",
                    "step_id": "step-dry-run",
                    "skill_name": skill_name,
                    "args": self._build_args(snapshot, skill_name, allow_error=True),
                }
            )
        if last_observation.get("action") == "dry_run" and not last_observation.get("success"):
            skill_name = last_observation["skill_name"]
            return parse_action_payload(
                {
                    "action": "dry_run",
                    "step_id": "step-dry-run",
                    "skill_name": skill_name,
                    "args": self._build_args(snapshot, skill_name, allow_error=False),
                }
            )
        if not self._has_event(snapshot, "call_skill"):
            skill_name = self._select_skill(snapshot)
            return parse_action_payload(
                {
                    "action": "call_skill",
                    "step_id": "step-act",
                    "skill_name": skill_name,
                    "args": self._build_args(snapshot, skill_name, allow_error=False),
                }
            )
        if not self._has_event(snapshot, "critic_review"):
            return parse_action_payload(
                {
                    "action": "critic_review",
                    "step_id": "step-review",
                    "artifact_ids": [artifact["id"] for artifact in snapshot["artifacts"]],
                }
            )
        if last_observation.get("action") == "critic_review" and not last_observation.get("pass", True):
            skill_name = self._select_skill(snapshot)
            return parse_action_payload(
                {
                    "action": "call_skill",
                    "step_id": "step-act",
                    "skill_name": skill_name,
                    "args": self._build_args(snapshot, skill_name, allow_error=False),
                }
            )
        return parse_action_payload(
            {
                "action": "final",
                "summary": "Artifacts satisfy the acceptance checks.",
                "artifact_ids": [artifact["id"] for artifact in snapshot["artifacts"]],
            }
        )

    def _has_event(self, snapshot: dict[str, Any], event_type: str) -> bool:
        return any(event["type"] == event_type for event in snapshot["recent_events"])

    def _select_skill(self, snapshot: dict[str, Any]) -> str:
        text = snapshot["task"]["text"].lower()
        if "pdf" in text or "简报" in text:
            return "render_pdf"
        return "render_image"

    def _build_args(self, snapshot: dict[str, Any], skill_name: str, allow_error: bool) -> dict[str, Any]:
        text = snapshot["task"]["text"]
        constraints = snapshot["task"].get("constraints", {})
        if skill_name == "render_pdf":
            title = constraints.get("title") or self._extract_keyword(text, r"标题[为是:\s]+([^，。\n]+)") or "Digital Worker Brief"
            content = constraints.get("content") or self._extract_keyword(text, r"内容[为是:\s]+(.+)") or text
            theme = constraints.get("theme") or ("business" if "商务" in text else "minimal")
            return {"title": title, "content": content, "theme": theme}
        width = int(constraints.get("width") or self._extract_int(text, r"(\d+)\s*[xX]\s*(\d+)", group=1) or 1200)
        height = int(constraints.get("height") or self._extract_int(text, r"(\d+)\s*[xX]\s*(\d+)", group=2) or 628)
        if allow_error and self.induce_schema_error_once and snapshot["task"]["id"] not in self._errored_tasks:
            width = -1
            self._errored_tasks.add(snapshot["task"]["id"])
        title = constraints.get("title") or self._extract_keyword(text, r"主标题[为是:\s]+([^，。\n]+)") or "Digital Worker"
        subtitle = constraints.get("subtitle") or self._extract_keyword(text, r"副标题[为是:\s]+([^，。\n]+)") or "Agent Skill Executor Demo"
        style = constraints.get("style") or ("tech_blueprint" if "科技" in text else "business_minimal")
        return {"title": title, "subtitle": subtitle, "style": style, "width": width, "height": height}

    def _extract_keyword(self, text: str, pattern: str) -> str | None:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        return match.group(1).strip() if match else None

    def _extract_int(self, text: str, pattern: str, group: int) -> int | None:
        match = re.search(pattern, text)
        return int(match.group(group)) if match else None


class MockCriticBackend(CriticBackend):
    def review(self, context: CriticContext) -> CriticResult:
        issues: list[CriticIssue] = []
        if not context.artifacts:
            issues.append(
                CriticIssue(
                    severity="high",
                    message="No artifact produced.",
                    repair_suggestion="Execute the selected skill to generate an artifact.",
                    retryable=True,
                )
            )
        else:
            artifact = context.artifacts[-1]
            meta = artifact.get("meta", {})
            if artifact.get("type") == "pdf":
                if meta.get("pages", 0) < 1:
                    issues.append(
                        CriticIssue(
                            severity="high",
                            message="PDF page count is invalid.",
                            repair_suggestion="Re-render the PDF and ensure at least one page is created.",
                            retryable=True,
                        )
                    )
                title = meta.get("title", "")
                excerpt = meta.get("text_excerpt", "")
                if title and title not in excerpt:
                    issues.append(
                        CriticIssue(
                            severity="medium",
                            message="PDF excerpt does not contain the requested title.",
                            repair_suggestion="Ensure the title is placed into the document body before re-rendering.",
                            retryable=True,
                        )
                    )
            if artifact.get("type") == "image":
                if meta.get("width", 0) < 1 or meta.get("height", 0) < 1:
                    issues.append(
                        CriticIssue(
                            severity="high",
                            message="Image dimensions are invalid.",
                            repair_suggestion="Regenerate the image with positive width and height.",
                            retryable=True,
                        )
                    )
        return CriticResult(passed=len(issues) == 0, issues=issues)


def load_text_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def create_backends(
    *,
    backend_name: str,
    base_url: str,
    api_key: str | None,
    model: str,
    max_context_chars: int,
    induce_schema_error_once: bool = False,
) -> tuple[PlannerBackend, CriticBackend]:
    if backend_name == "mock":
        return MockPlannerBackend(induce_schema_error_once=induce_schema_error_once), MockCriticBackend()
    if backend_name == "anthropic":
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when backend=anthropic")
        return (
            AnthropicPlannerBackend(base_url=base_url, api_key=api_key, model=model, max_context_chars=max_context_chars),
            AnthropicCriticBackend(base_url=base_url, api_key=api_key, model=model, max_context_chars=max_context_chars),
        )
    if backend_name == "auto":
        if api_key and os.getenv("EXECUTOR_FORCE_MOCK") != "1":
            return create_backends(
                backend_name="anthropic",
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_context_chars=max_context_chars,
                induce_schema_error_once=induce_schema_error_once,
            )
        return create_backends(
            backend_name="mock",
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_context_chars=max_context_chars,
            induce_schema_error_once=induce_schema_error_once,
        )
    raise ValueError(f"Unsupported LLM backend: {backend_name}")
