from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    api_base_url: str = "https://lab.iwhalecloud.com/gpt-proxy/anthropic"
    api_key: str | None = None
    model: str = "claude-sonnet-4-6"
    llm_backend: str = "auto"
    workspace_root: Path = Path("workspace")
    max_iterations: int = 12
    max_step_retries: int = 3
    max_context_tokens: int = 12000
    max_context_chars: int = 48000
    recent_event_limit: int = 12
    artifact_excerpt_chars: int = 320
    background_workers: int = 4
    command_output_chars: int = 6000
    llm_max_retries: int = 4
    llm_retry_backoff_seconds: float = 2.0


def _load_dotenv() -> None:
    project_root = Path(__file__).resolve().parent.parent
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_settings() -> Settings:
    _load_dotenv()
    return Settings(
        api_base_url=os.getenv("ANTHROPIC_BASE_URL", "https://lab.iwhalecloud.com/gpt-proxy/anthropic"),
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        llm_backend=os.getenv("EXECUTOR_LLM_BACKEND", "auto"),
        workspace_root=Path(os.getenv("EXECUTOR_WORKSPACE", "workspace")),
        max_iterations=int(os.getenv("EXECUTOR_MAX_ITERATIONS", "12")),
        max_step_retries=int(os.getenv("EXECUTOR_MAX_STEP_RETRIES", "3")),
        max_context_tokens=int(os.getenv("EXECUTOR_MAX_CONTEXT_TOKENS", "12000")),
        max_context_chars=int(os.getenv("EXECUTOR_MAX_CONTEXT_CHARS", "48000")),
        recent_event_limit=int(os.getenv("EXECUTOR_RECENT_EVENT_LIMIT", "12")),
        artifact_excerpt_chars=int(os.getenv("EXECUTOR_ARTIFACT_EXCERPT_CHARS", "320")),
        background_workers=int(os.getenv("EXECUTOR_BACKGROUND_WORKERS", "4")),
        command_output_chars=int(os.getenv("EXECUTOR_COMMAND_OUTPUT_CHARS", "6000")),
        llm_max_retries=int(os.getenv("EXECUTOR_LLM_MAX_RETRIES", "4")),
        llm_retry_backoff_seconds=float(os.getenv("EXECUTOR_LLM_RETRY_BACKOFF_SECONDS", "2")),
    )
