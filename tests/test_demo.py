from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from agent.config import Settings
from agent.task_manager import TaskManager
from app.main import create_server


def read_png_size(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")


class SkillExecutorTests(unittest.TestCase):
    def test_pdf_task_generates_artifact_and_required_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            manager = TaskManager(settings=Settings(llm_backend="mock", workspace_root=workspace))
            task = manager.run_sync("生成一页 PDF 简报，标题为 AI 战略，内容为 本周项目进展，风格商务简约")

            self.assertEqual(task.status, "succeeded")
            self.assertTrue(task.result)
            artifact_path = Path(task.result.artifact_paths[0])
            self.assertTrue(artifact_path.exists())
            self.assertTrue(artifact_path.read_bytes().startswith(b"%PDF-1.4"))

            artifact = manager.workspace.get_artifact_metadata(task.result.artifact_ids[0])
            self.assertIsNotNone(artifact)
            self.assertGreaterEqual(artifact.meta.get("pages", 0), 1)

            event_types = [event["type"] for event in manager.get_events(task.id)]
            for expected in ("plan", "dry_run", "call_skill", "critic_review", "final"):
                self.assertIn(expected, event_types)

    def test_schema_error_can_be_repaired_and_image_dimensions_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            manager = TaskManager(
                settings=Settings(llm_backend="mock", workspace_root=workspace),
                induce_schema_error_once=True,
            )
            task = manager.run_sync("生成一张 1200x628 的封面图，科技风，包含主标题/副标题")

            self.assertEqual(task.status, "succeeded")
            artifact_path = Path(task.result.artifact_paths[0])
            self.assertTrue(artifact_path.exists())
            self.assertEqual(read_png_size(artifact_path), (1200, 628))

            events = manager.get_events(task.id)
            dry_runs = [event for event in events if event["type"] == "dry_run"]
            self.assertGreaterEqual(len(dry_runs), 2)
            self.assertTrue(any(event["error"] for event in dry_runs))

    def test_cache_hit_reuses_existing_artifact_without_rerender(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            manager = TaskManager(settings=Settings(llm_backend="mock", workspace_root=workspace))
            handler = manager.registry.get_handler("render_image")

            task_one = manager.run_sync("生成一张 1200x628 的封面图，科技风，包含主标题/副标题")
            executions_after_first = handler.execution_count
            task_two = manager.run_sync("生成一张 1200x628 的封面图，科技风，包含主标题/副标题")

            self.assertEqual(task_one.status, "succeeded")
            self.assertEqual(task_two.status, "succeeded")
            self.assertEqual(handler.execution_count, executions_after_first)
            self.assertTrue(any(event["cache_hit"] for event in manager.get_events(task_two.id) if event["type"] == "call_skill"))

    def test_http_server_submits_task_and_serves_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            settings = Settings(llm_backend="mock", workspace_root=workspace)
            server = create_server(host="127.0.0.1", port=0, settings=settings)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{server.server_port}"
                request = urllib.request.Request(
                    f"{base_url}/tasks",
                    data=json.dumps({"text": "生成一页 PDF 简报，标题为 数字员工，内容为 Demo 验证"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=10) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                task_id = payload["task_id"]

                result = self._wait_task(base_url, task_id)
                self.assertEqual(result["status"], "succeeded")
                self.assertTrue(result["artifact_urls"])

                with urllib.request.urlopen(f"{base_url}{result['artifact_urls'][0]}", timeout=10) as response:
                    artifact_bytes = response.read()
                self.assertTrue(artifact_bytes.startswith(b"%PDF-1.4"))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def _wait_task(self, base_url: str, task_id: str) -> dict:
        deadline = time.time() + 10
        while time.time() < deadline:
            with urllib.request.urlopen(f"{base_url}/tasks/{task_id}", timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload["status"] in {"succeeded", "failed"}:
                return payload
            time.sleep(0.1)
        self.fail(f"Task {task_id} did not complete in time")


if __name__ == "__main__":
    unittest.main()
