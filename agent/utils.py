from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def stable_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        normalized = {
            key: normalize_value(item)
            for key, item in sorted(value.items(), key=lambda item: item[0])
            if item is not None and item != ""
        }
        return normalized
    if isinstance(value, list):
        return [normalize_value(item) for item in value if item is not None and item != ""]
    return value


def build_digest(value: Any) -> str:
    payload = value if isinstance(value, str) else stable_json_dumps(value)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def extract_json_block(text: str) -> str:
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        return stripped[start : end + 1]
    return stripped


def clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...(truncated {len(text) - limit} chars)"
