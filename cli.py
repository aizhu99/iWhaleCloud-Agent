from __future__ import annotations

import argparse
import json

from agent.config import get_settings
from agent.task_manager import TaskManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Digital Worker Skill Executor CLI")
    parser.add_argument("text", help="Natural language task description")
    parser.add_argument("--constraints", default="{}", help="JSON object with optional constraints")
    parser.add_argument(
        "--induce-schema-error-once",
        action="store_true",
        help="Only for local demo/tests: force the first image dry-run to fail schema validation once.",
    )
    args = parser.parse_args()

    manager = TaskManager(
        settings=get_settings(),
        induce_schema_error_once=args.induce_schema_error_once,
    )
    task = manager.run_sync(args.text, json.loads(args.constraints))
    print(json.dumps(task.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
