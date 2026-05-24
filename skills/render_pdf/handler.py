from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from skills.base import BaseSkillHandler, DryRunResult, SkillError, SkillExecutionResult


class Handler(BaseSkillHandler):
    def dry_run(self, args: dict[str, Any], manifest: dict[str, Any]) -> DryRunResult:
        content = args["content"]
        estimated_tokens = max(64, math.ceil(len(f"{args['title']}\n{content}") / 4))
        estimated_size_kb = max(12, math.ceil(len(content.encode("utf-8")) / 40))
        return DryRunResult(
            success=True,
            normalized_args=args,
            estimated_cost={
                "estimated_tokens": estimated_tokens,
                "estimated_duration_ms": 120 + min(len(content) * 2, 480),
                "estimated_file_size_kb": estimated_size_kb,
            },
        )

    def execute(self, args: dict[str, Any], manifest: dict[str, Any], output_path: Path) -> SkillExecutionResult:
        self.execution_count += 1
        try:
            title = self._pdf_escape(args["title"])
            body_lines = self._wrap_text(args["content"])
            stream_lines = ["BT", "/F1 24 Tf", "72 770 Td", f"({title}) Tj", "0 -36 Td", "/F1 12 Tf"]
            for line in body_lines:
                stream_lines.append(f"({self._pdf_escape(line)}) Tj")
                stream_lines.append("0 -18 Td")
            stream_lines.append("ET")
            content_stream = "\n".join(stream_lines).encode("latin-1", errors="replace")
            pdf_bytes = self._build_pdf(content_stream)
            output_path.write_bytes(pdf_bytes)
            return SkillExecutionResult(
                success=True,
                artifact_path=str(output_path),
                artifact_type=manifest["artifact_type"],
                mime=manifest["mime"],
                meta={
                    "title": args["title"],
                    "theme": args.get("theme", "business"),
                    "pages": 1,
                    "text_excerpt": f"{args['title']} {' '.join(body_lines[:2])}".strip()[:320],
                },
                metrics={"pages_expected": 1},
            )
        except Exception as exc:
            return SkillExecutionResult(
                success=False,
                error=SkillError(code="pdf_render_failed", message=str(exc), retryable=True),
            )

    def _build_pdf(self, content_stream: bytes) -> bytes:
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content_stream), content_stream),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        chunks = [b"%PDF-1.4\n"]
        offsets = [0]
        for index, obj in enumerate(objects, start=1):
            offsets.append(sum(len(chunk) for chunk in chunks))
            chunks.append(f"{index} 0 obj\n".encode("ascii"))
            chunks.append(obj)
            chunks.append(b"\nendobj\n")
        xref_offset = sum(len(chunk) for chunk in chunks)
        chunks.append(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        chunks.append(b"0000000000 65535 f \n")
        for offset in offsets[1:]:
            chunks.append(f"{offset:010d} 00000 n \n".encode("ascii"))
        chunks.append(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref_offset}\n%%EOF\n"
            ).encode("ascii")
        )
        return b"".join(chunks)

    def _pdf_escape(self, text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def _wrap_text(self, content: str, width: int = 68) -> list[str]:
        normalized = content.replace("\r\n", "\n").replace("\n\n", "\n")
        words = normalized.split()
        if not words:
            return [normalized[:width]]
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines[:24]
