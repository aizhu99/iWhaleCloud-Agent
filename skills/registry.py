from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from agent.schema_utils import validate_schema
from agent.utils import normalize_value, stable_json_dumps
from agent.workspace import WorkspaceStore
from skills.base import BaseSkillHandler, DryRunResult, SkillError, SkillExecutionResult


class SkillRegistry:
    def __init__(self, root: Path, workspace: WorkspaceStore, manifest_schema_path: Path) -> None:
        self.root = root
        self.workspace = workspace
        self.manifest_schema = json.loads(manifest_schema_path.read_text(encoding="utf-8"))
        self.manifests: dict[str, dict[str, Any]] = {}
        self.handlers: dict[str, BaseSkillHandler] = {}
        self._load_skills()

    def _load_skills(self) -> None:
        for manifest_path in self.root.glob("*/manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_errors = validate_schema(self.manifest_schema, manifest)
            if manifest_errors:
                raise ValueError(f"Invalid manifest {manifest_path}: {manifest_errors}")
            module = importlib.import_module(f"skills.{manifest_path.parent.name}.handler")
            self.manifests[manifest["name"]] = manifest
            self.handlers[manifest["name"]] = module.Handler()

    def list_manifests(self) -> list[dict[str, Any]]:
        return list(self.manifests.values())

    def get_manifest(self, skill_name: str) -> dict[str, Any]:
        if skill_name not in self.manifests:
            raise KeyError(f"Unknown skill: {skill_name}")
        return self.manifests[skill_name]

    def get_handler(self, skill_name: str) -> BaseSkillHandler:
        if skill_name not in self.handlers:
            raise KeyError(f"Unknown skill handler: {skill_name}")
        return self.handlers[skill_name]

    def summarize_manifests(self) -> list[dict[str, Any]]:
        summaries = []
        for manifest in self.list_manifests():
            summaries.append(
                {
                    "name": manifest["name"],
                    "description": manifest["description"],
                    "input_schema": manifest["input_schema"],
                    "side_effects": manifest["side_effects"],
                    "verify_hints": manifest["verify_hints"],
                    "cost_model": manifest["cost_model"],
                    "examples": manifest["examples"][:2],
                }
            )
        return summaries

    def validate_args(self, skill_name: str, args: dict[str, Any]) -> list[dict[str, str]]:
        manifest = self.get_manifest(skill_name)
        return validate_schema(manifest["input_schema"], args)

    def normalize_args(self, args: dict[str, Any]) -> dict[str, Any]:
        return normalize_value(args)

    def build_cache_key(self, skill_name: str, args: dict[str, Any]) -> str:
        manifest = self.get_manifest(skill_name)
        normalized = self.normalize_args(args)
        return stable_json_dumps(
            {"skill_name": skill_name, "skill_version": manifest["version"], "args": normalized}
        )

    def dry_run(self, skill_name: str, args: dict[str, Any]) -> DryRunResult:
        field_errors = self.validate_args(skill_name, args)
        normalized = self.normalize_args(args)
        if field_errors:
            return DryRunResult(
                success=False,
                normalized_args=normalized,
                error=SkillError(
                    code="schema_validation_failed",
                    message="Input does not satisfy the skill schema.",
                    retryable=True,
                    field_errors=field_errors,
                ),
            )
        manifest = self.get_manifest(skill_name)
        return self.get_handler(skill_name).dry_run(normalized, manifest)

    def execute(self, task_id: str, skill_name: str, args: dict[str, Any]) -> tuple[SkillExecutionResult, bool]:
        manifest = self.get_manifest(skill_name)
        normalized = self.normalize_args(args)
        field_errors = self.validate_args(skill_name, normalized)
        if field_errors:
            return (
                SkillExecutionResult(
                    success=False,
                    error=SkillError(
                        code="schema_validation_failed",
                        message="Input does not satisfy the skill schema.",
                        retryable=True,
                        field_errors=field_errors,
                    ),
                ),
                False,
            )
        cache_key = self.build_cache_key(skill_name, normalized)
        cached = self.workspace.find_cached_artifact(cache_key)
        if cached:
            linked = self.workspace.clone_artifact_for_task(task_id, cached)
            return (
                SkillExecutionResult(
                    success=True,
                    artifact_path=linked.path,
                    artifact_type=linked.type,
                    mime=linked.mime,
                    meta=linked.meta,
                    metrics={"cache_key": cache_key, "artifact_id": linked.id, "source_artifact_id": cached.id},
                ),
                True,
            )
        output_extension = manifest["output_schema"]["properties"]["artifact"]["properties"]["extension"]["const"]
        output_path = self.workspace.new_artifact_path(output_extension)
        result = self.get_handler(skill_name).execute(normalized, manifest, output_path)
        if result.success and result.artifact_path:
            artifact = self.workspace.register_artifact(
                task_id=task_id,
                skill_name=skill_name,
                skill_version=manifest["version"],
                artifact_type=result.artifact_type or manifest["artifact_type"],
                mime=result.mime or manifest["mime"],
                path=Path(result.artifact_path),
                cache_key=cache_key,
                meta=result.meta,
            )
            result.metrics["artifact_id"] = artifact.id
            result.metrics["cache_key"] = cache_key
        return result, False
