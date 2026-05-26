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


class SkillExecutorTests(unittest.TestCase):
    def test_kami_package_flow_generates_artifact_and_required_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            manager = TaskManager(settings=Settings(llm_backend="mock", workspace_root=workspace))
            task = manager.run_sync(
                "请使用 Kami skill package 生成一页中文简报，主题为数字员工 Agent Skill 执行器。",
                {"package_id": "kami", "title": "数字员工 Agent Skill 执行器", "subtitle": "Kami 通用执行测试"},
            )

            self.assertEqual(task.status, "succeeded")
            self.assertTrue(task.result)
            artifact_path = Path(task.result.artifact_paths[0])
            self.assertTrue(artifact_path.exists())
            self.assertTrue(artifact_path.suffix.lower() in {".html"})

            artifact = manager.workspace.get_artifact_metadata(task.result.artifact_ids[0])
            self.assertIsNotNone(artifact)
            self.assertEqual(artifact.type, "html")

            event_types = [event["type"] for event in manager.get_events(task.id)]
            for expected in (
                "plan",
                "discover_skills",
                "inspect_skill_file",
                "write_workspace_file",
                "dry_run_command",
                "execute_command",
                "observe_workspace",
                "register_artifact",
                "critic_review",
                "final",
                "llm_request",
                "llm_response",
            ):
                self.assertIn(expected, event_types)

    def test_dry_run_error_can_be_repaired_and_finally_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            manager = TaskManager(
                settings=Settings(llm_backend="mock", workspace_root=workspace),
                induce_schema_error_once=True,
            )
            task = manager.run_sync(
                "请使用 Kami skill package 生成一页中文简报，突出通用 Agent Skill 执行器能力。",
                {"package_id": "kami", "title": "Agent Skill 执行器", "subtitle": "自动修复测试"},
            )

            self.assertEqual(task.status, "succeeded")
            events = manager.get_events(task.id)
            dry_runs = [event for event in events if event["type"] == "dry_run_command"]
            self.assertGreaterEqual(len(dry_runs), 2)
            self.assertTrue(any(event["error"] for event in dry_runs))

    def test_cache_hit_reuses_existing_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            manager = TaskManager(settings=Settings(llm_backend="mock", workspace_root=workspace))
            constraints = {"package_id": "kami", "title": "缓存测试", "subtitle": "Cache hit verification"}

            task_one = manager.run_sync("请使用 Kami skill package 生成一页中文简报，主题为缓存验证。", constraints)
            task_two = manager.run_sync("请使用 Kami skill package 生成一页中文简报，主题为缓存验证。", constraints)

            self.assertEqual(task_one.status, "succeeded")
            self.assertEqual(task_two.status, "succeeded")
            register_events = [event for event in manager.get_events(task_two.id) if event["type"] == "register_artifact"]
            self.assertTrue(register_events)
            self.assertTrue(any(event["cache_hit"] for event in register_events))

    def test_landing_page_task_can_register_html_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            manager = TaskManager(settings=Settings(llm_backend="mock", workspace_root=workspace))
            task = manager.run_sync(
                "请使用 Kami skill package 生成一个数字员工 Agent Skill 执行器 landing page。",
                {
                    "package_id": "kami",
                    "title": "Digital Worker Skill Executor",
                    "subtitle": "Landing Page Test",
                },
            )

            self.assertEqual(task.status, "succeeded")
            artifact = manager.workspace.get_artifact_metadata(task.result.artifact_ids[0])
            self.assertIsNotNone(artifact)
            self.assertTrue(artifact.path.endswith(".html"))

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
                    data=json.dumps(
                        {
                            "text": "请使用 Kami skill package 生成一页中文简报。",
                            "constraints": {"package_id": "kami", "title": "HTTP 测试", "subtitle": "Server smoke"},
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=10) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                task_id = payload["task_id"]

                result = self._wait_task(base_url, task_id)
                self.assertEqual(result["status"], "succeeded")
                self.assertTrue(result["artifact_urls"])
                self.assertEqual(result["runtime"]["active_backend"], "mock")

                with urllib.request.urlopen(f"{base_url}{result['artifact_urls'][0]}", timeout=10) as response:
                    artifact_bytes = response.read()
                self.assertTrue(artifact_bytes.startswith(b"<!doctype html>"))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_runtime_endpoint_and_root_console_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            settings = Settings(llm_backend="mock", workspace_root=workspace)
            server = create_server(host="127.0.0.1", port=0, settings=settings)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{server.server_port}"
                with urllib.request.urlopen(f"{base_url}/runtime", timeout=10) as response:
                    runtime = json.loads(response.read().decode("utf-8"))
                self.assertEqual(runtime["active_backend"], "mock")
                self.assertFalse(runtime["api_key_present"])
                self.assertIn("kami", runtime["skill_packages"])

                with urllib.request.urlopen(base_url, timeout=10) as response:
                    html = response.read().decode("utf-8")
                self.assertIn("数字员工 Agent Skill 执行台", html)
                self.assertIn("LLM 往返过程", html)
                self.assertIn("执行时间线", html)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def _wait_task(self, base_url: str, task_id: str) -> dict:
        deadline = time.time() + 20
        while time.time() < deadline:
            with urllib.request.urlopen(f"{base_url}/tasks/{task_id}", timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload["status"] in {"succeeded", "failed"}:
                return payload
            time.sleep(0.2)
        self.fail(f"Task {task_id} did not complete in time")


if __name__ == "__main__":
    unittest.main()
