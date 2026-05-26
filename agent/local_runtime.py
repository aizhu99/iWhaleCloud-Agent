from __future__ import annotations

import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent.utils import clip_text
from agent.utils import ensure_parent


@dataclass(slots=True)
class CommandRunResult:
    success: bool
    command: str
    workdir: str
    returncode: int
    stdout: str
    stderr: str
    latency_ms: int
    changed_files: list[dict[str, Any]]
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LocalRuntime:
    def __init__(self, *, max_output_chars: int = 6000) -> None:
        self.max_output_chars = max_output_chars

    def dry_run_command(
        self,
        *,
        workdir: Path,
        command: str,
        purpose: str,
        package_summary: dict[str, Any],
    ) -> dict[str, Any]:
        issues: list[str] = []
        if not workdir.exists():
            issues.append("workdir does not exist")
        if not command.strip():
            issues.append("command is empty")
        tokens = command.strip().split()
        executable = tokens[0] if tokens else ""
        risk_flags = []
        lowered = command.lower()
        if any(flag in lowered for flag in (" rm ", " del ", " rmdir ", "remove-item ", " git reset", "format c:")):
            risk_flags.append("destructive_command_detected")
        return {
            "success": len(issues) == 0 and not risk_flags,
            "purpose": purpose,
            "workdir": str(workdir.resolve()),
            "command": command,
            "executable": executable,
            "issues": issues,
            "risk_flags": risk_flags,
            "estimated_outputs": package_summary.get("output_hints", []),
            "notes": [
                "Dry-run validates the package and command shape only; it does not execute the command.",
            ],
        }

    def execute_command(self, *, workdir: Path, command: str, timeout_s: int = 180) -> CommandRunResult:
        before = self._snapshot_files(workdir)
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=str(workdir),
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            changed_files = self._diff_files(workdir, before)
            latency_ms = int((time.perf_counter() - started) * 1000)
            return CommandRunResult(
                success=completed.returncode == 0,
                command=command,
                workdir=str(workdir.resolve()),
                returncode=completed.returncode,
                stdout=clip_text(completed.stdout, self.max_output_chars),
                stderr=clip_text(completed.stderr, self.max_output_chars),
                latency_ms=latency_ms,
                changed_files=changed_files,
                error=None
                if completed.returncode == 0
                else {
                    "code": "command_failed",
                    "message": f"Command exited with code {completed.returncode}.",
                    "retryable": True,
                },
            )
        except subprocess.TimeoutExpired as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            return CommandRunResult(
                success=False,
                command=command,
                workdir=str(workdir.resolve()),
                returncode=-1,
                stdout=clip_text(exc.stdout or "", self.max_output_chars),
                stderr=clip_text(exc.stderr or "", self.max_output_chars),
                latency_ms=latency_ms,
                changed_files=self._diff_files(workdir, before),
                error={
                    "code": "command_timeout",
                    "message": f"Command timed out after {timeout_s} seconds.",
                    "retryable": True,
                },
            )

    def observe_workspace(self, *, workdir: Path, focus_paths: list[str] | None = None, limit: int = 24) -> dict[str, Any]:
        files = []
        candidates: list[Path]
        if focus_paths:
            candidates = [(workdir / item) for item in focus_paths if (workdir / item).exists()]
        else:
            candidates = [path for path in workdir.rglob("*") if path.is_file()]
        for path in sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True)[:limit]:
            files.append(
                {
                    "relative_path": str(path.relative_to(workdir)).replace("\\", "/"),
                    "size": path.stat().st_size,
                    "suffix": path.suffix.lower(),
                    "modified_ts": path.stat().st_mtime,
                }
            )
        return {"workdir": str(workdir.resolve()), "files": files}

    def read_workspace_file(self, *, workdir: Path, relative_path: str, start_line: int = 1, end_line: int = 120) -> dict[str, Any]:
        path = (workdir / relative_path).resolve()
        if workdir.resolve() not in path.parents and path != workdir.resolve():
            raise ValueError(f"Path escapes package root: {relative_path}")
        raw = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        start = max(start_line, 1)
        end = max(end_line, start)
        selected = raw[start - 1 : end]
        return {
            "relative_path": str(path.relative_to(workdir)).replace("\\", "/"),
            "start_line": start,
            "end_line": end,
            "content": "\n".join(selected),
        }

    def write_workspace_file(self, *, workdir: Path, relative_path: str, content: str) -> dict[str, Any]:
        path = (workdir / relative_path).resolve()
        if workdir.resolve() not in path.parents and path != workdir.resolve():
            raise ValueError(f"Path escapes package root: {relative_path}")
        ensure_parent(path)
        path.write_text(content, encoding="utf-8")
        return {
            "relative_path": str(path.relative_to(workdir)).replace("\\", "/"),
            "size": path.stat().st_size,
        }

    def _snapshot_files(self, workdir: Path) -> dict[str, tuple[int, int]]:
        snapshot: dict[str, tuple[int, int]] = {}
        for path in workdir.rglob("*"):
            if path.is_file():
                stat = path.stat()
                snapshot[str(path.relative_to(workdir)).replace("\\", "/")] = (stat.st_size, int(stat.st_mtime))
        return snapshot

    def _diff_files(self, workdir: Path, before: dict[str, tuple[int, int]]) -> list[dict[str, Any]]:
        after = self._snapshot_files(workdir)
        changed: list[dict[str, Any]] = []
        for relative_path, (size, mtime) in after.items():
            previous = before.get(relative_path)
            if previous != (size, mtime):
                changed.append({"relative_path": relative_path, "size": size, "modified_ts": mtime})
        return changed[:24]
