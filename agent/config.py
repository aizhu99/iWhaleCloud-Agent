from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    api_base_url: str = os.getenv(
        "ANTHROPIC_BASE_URL", "https://lab.iwhalecloud.com/gpt-proxy/anthropic"
    )
    api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    llm_backend: str = os.getenv("EXECUTOR_LLM_BACKEND", "auto")
    workspace_root: Path = Path(os.getenv("EXECUTOR_WORKSPACE", "workspace"))
    max_iterations: int = int(os.getenv("EXECUTOR_MAX_ITERATIONS", "10"))
    max_step_retries: int = int(os.getenv("EXECUTOR_MAX_STEP_RETRIES", "3"))
    max_context_tokens: int = int(os.getenv("EXECUTOR_MAX_CONTEXT_TOKENS", "12000"))
    max_context_chars: int = int(os.getenv("EXECUTOR_MAX_CONTEXT_CHARS", "48000"))
    recent_event_limit: int = int(os.getenv("EXECUTOR_RECENT_EVENT_LIMIT", "12"))
    artifact_excerpt_chars: int = int(os.getenv("EXECUTOR_ARTIFACT_EXCERPT_CHARS", "320"))
    background_workers: int = int(os.getenv("EXECUTOR_BACKGROUND_WORKERS", "4"))


def get_settings() -> Settings:
    return Settings()
