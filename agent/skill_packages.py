from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agent.utils import clip_text


@dataclass(slots=True)
class SkillPackage:
    package_id: str
    name: str
    root: str
    description: str
    version: str
    key_files: list[str] = field(default_factory=list)
    script_files: list[str] = field(default_factory=list)
    output_hints: list[str] = field(default_factory=list)
    command_examples: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SkillPackageRegistry:
    def __init__(self, roots: list[Path]) -> None:
        self.roots = roots
        self.packages: dict[str, SkillPackage] = {}
        self._discover()

    def _discover(self) -> None:
        for root in self.roots:
            if not root.exists():
                continue
            for skill_md in root.rglob("SKILL.md"):
                package_root = skill_md.parent
                package = self._build_package(package_root)
                self.packages[package.package_id] = package

    def _build_package(self, package_root: Path) -> SkillPackage:
        skill_text = (package_root / "SKILL.md").read_text(encoding="utf-8", errors="ignore")
        readme_text = self._read_if_exists(package_root / "README.md")
        agents_text = self._read_if_exists(package_root / "AGENTS.md")

        package_id = package_root.name.lower()
        name = self._extract_frontmatter_value(skill_text, "name") or package_root.name
        description = self._extract_frontmatter_value(skill_text, "description") or self._first_heading_paragraph(
            skill_text
        )
        version = self._fingerprint(package_root)
        key_files = self._collect_key_files(package_root)
        script_files = self._collect_script_files(package_root)
        output_hints = self._collect_output_hints(package_root)
        command_examples = self._extract_command_examples(agents_text, readme_text)
        notes = self._collect_notes(skill_text, agents_text)

        return SkillPackage(
            package_id=package_id,
            name=name,
            root=str(package_root.resolve()),
            description=clip_text(description or f"Skill package at {package_root.name}", 320),
            version=version,
            key_files=key_files,
            script_files=script_files,
            output_hints=output_hints,
            command_examples=command_examples,
            notes=notes,
        )

    def _read_if_exists(self, path: Path) -> str:
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")

    def _extract_frontmatter_value(self, text: str, key: str) -> str | None:
        frontmatter = re.match(r"---\s*\n(.*?)\n---", text, re.DOTALL)
        if not frontmatter:
            return None
        pattern = rf"^{re.escape(key)}:\s*(.+)$"
        match = re.search(pattern, frontmatter.group(1), re.MULTILINE)
        if not match:
            return None
        return match.group(1).strip().strip("'").strip('"')

    def _first_heading_paragraph(self, text: str) -> str:
        body = re.sub(r"^---\s*\n.*?\n---\s*", "", text, count=1, flags=re.DOTALL)
        for chunk in re.split(r"\n\s*\n", body):
            cleaned = chunk.strip()
            if cleaned and not cleaned.startswith("#"):
                return cleaned.replace("\n", " ")
        return ""

    def _collect_key_files(self, package_root: Path) -> list[str]:
        candidates = [
            "SKILL.md",
            "AGENTS.md",
            "CLAUDE.md",
            "README.md",
            "CHEATSHEET.md",
            "scripts/build.py",
            "scripts/verify.py",
        ]
        return [item for item in candidates if (package_root / item).exists()]

    def _collect_script_files(self, package_root: Path) -> list[str]:
        scripts_dir = package_root / "scripts"
        if not scripts_dir.exists():
            return []
        files = []
        for path in scripts_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".js", ".mjs", ".sh", ".ps1"}:
                files.append(str(path.relative_to(package_root)).replace("\\", "/"))
        return files[:24]

    def _collect_output_hints(self, package_root: Path) -> list[str]:
        hints = []
        for relative in ("dist", "output", "artifacts", "build", "exports", "assets/demos"):
            if (package_root / relative).exists():
                hints.append(relative)
        return hints

    def _extract_command_examples(self, *texts: str) -> list[str]:
        examples: list[str] = []
        for text in texts:
            if not text:
                continue
            for block in re.findall(r"```(?:bash|sh|powershell)?\n(.*?)```", text, re.DOTALL):
                for raw_line in block.splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if len(line) > 180:
                        continue
                    if line not in examples:
                        examples.append(line)
                    if len(examples) >= 12:
                        return examples
        return examples

    def _collect_notes(self, skill_text: str, agents_text: str) -> list[str]:
        notes: list[str] = []
        lower_agents = agents_text.lower()
        if "verify" in lower_agents:
            notes.append("Run verification after generation when the package provides verification scripts.")
        if "dist/" in agents_text or "dist\\" in agents_text:
            notes.append("Inspect dist or export directories for final deliverables after commands run.")
        if "readme" in skill_text.lower():
            notes.append("Inspect SKILL.md, AGENTS.md, and README.md before deciding commands.")
        return notes[:6]

    def _fingerprint(self, package_root: Path) -> str:
        hasher = hashlib.sha256()
        for relative in ("SKILL.md", "AGENTS.md", "README.md", "CLAUDE.md"):
            path = package_root / relative
            if not path.exists():
                continue
            hasher.update(relative.encode("utf-8"))
            hasher.update(path.read_bytes())
        return hasher.hexdigest()[:16]

    def list_packages(self) -> list[SkillPackage]:
        return sorted(self.packages.values(), key=lambda item: item.package_id)

    def summarize_packages(self) -> list[dict[str, Any]]:
        return [
            {
                "package_id": package.package_id,
                "name": package.name,
                "root": package.root,
                "description": package.description,
                "version": package.version,
                "key_files": package.key_files[:6],
                "script_files": package.script_files[:10],
                "output_hints": package.output_hints,
                "command_examples": package.command_examples[:6],
                "notes": package.notes,
            }
            for package in self.list_packages()
        ]

    def get_package(self, package_id: str) -> SkillPackage:
        normalized = package_id.lower()
        if normalized not in self.packages:
            raise KeyError(f"Unknown skill package: {package_id}")
        return self.packages[normalized]

    def resolve_package(self, package_id: str | None = None, skill_root: str | None = None) -> SkillPackage:
        if package_id:
            return self.get_package(package_id)
        if not skill_root:
            raise KeyError("Either package_id or skill_root is required.")
        root_path = Path(skill_root).resolve()
        for package in self.packages.values():
            if Path(package.root) == root_path:
                return package
        if not (root_path / "SKILL.md").exists():
            raise KeyError(f"Skill package not found at {skill_root}")
        package = self._build_package(root_path)
        self.packages[package.package_id] = package
        return package
