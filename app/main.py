from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from agent.config import Settings, get_settings
from agent.task_manager import TaskManager


class SkillExecutorHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], handler_class: type[BaseHTTPRequestHandler], task_manager: TaskManager) -> None:
        super().__init__(server_address, handler_class)
        self.task_manager = task_manager
        self.project_root = Path(__file__).resolve().parent.parent


class SkillExecutorHandler(BaseHTTPRequestHandler):
    server: SkillExecutorHTTPServer

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/tasks":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        payload = json.loads(body or "{}")
        text = payload.get("text")
        if not text:
            self._send_json({"error": "Field 'text' is required."}, status=HTTPStatus.BAD_REQUEST)
            return
        task = self.server.task_manager.submit(text, payload.get("constraints", {}))
        self._send_json(
            {
                "task_id": task.id,
                "status": task.status,
                "task_url": f"/tasks/{task.id}",
                "events_url": f"/tasks/{task.id}/events",
            },
            status=HTTPStatus.CREATED,
        )

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            self._send_file(self.server.project_root / "app/static/index.html", inline=True, content_type="text/html; charset=utf-8")
            return
        if path == "/health":
            self._send_json({"status": "ok"})
            return
        if path == "/runtime":
            self._send_json(self.server.task_manager.runtime_info())
            return
        if path == "/tasks":
            self._send_json(self.server.task_manager.list_tasks())
            return
        if path == "/artifacts":
            self._send_json(self.server.task_manager.list_artifacts())
            return
        if path.startswith("/tasks/") and path.endswith("/events"):
            task_id = path.split("/")[2]
            task = self.server.task_manager.get_task(task_id)
            if not task:
                self._send_json({"error": "Task not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(self.server.task_manager.get_events(task_id))
            return
        if path.startswith("/tasks/"):
            task_id = path.split("/")[2]
            task = self.server.task_manager.get_task(task_id)
            if not task:
                self._send_json({"error": "Task not found"}, status=HTTPStatus.NOT_FOUND)
                return
            payload = task.to_dict()
            payload["runtime"] = self.server.task_manager.runtime_info()
            if task.result:
                payload["artifact_urls"] = [f"/artifacts/{artifact_id}" for artifact_id in task.result.artifact_ids]
                payload["events_url"] = f"/tasks/{task.id}/events"
            self._send_json(payload)
            return
        if path.startswith("/artifacts/"):
            artifact_id = path.split("/")[2]
            file_path = self.server.task_manager.artifact_path(artifact_id)
            if not file_path:
                self._send_json({"error": "Artifact not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_file(Path(file_path))
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, inline: bool = False, content_type: str | None = None) -> None:
        content = path.read_bytes()
        mime = content_type or "application/octet-stream"
        if path.suffix.lower() == ".pdf":
            mime = "application/pdf"
        if path.suffix.lower() == ".png":
            mime = "image/png"
        if path.suffix.lower() == ".html":
            mime = "text/html; charset=utf-8"
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        disposition = "inline" if inline else "attachment"
        self.send_header("Content-Disposition", f'{disposition}; filename="{path.name}"')
        self.end_headers()
        self.wfile.write(content)


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    settings: Settings | None = None,
    induce_schema_error_once: bool = False,
) -> SkillExecutorHTTPServer:
    manager = TaskManager(settings=settings or get_settings(), induce_schema_error_once=induce_schema_error_once)
    return SkillExecutorHTTPServer((host, port), SkillExecutorHandler, manager)


def main() -> None:
    settings = get_settings()
    host = "127.0.0.1"
    port = 8000
    server = create_server(host=host, port=port, settings=settings)
    print(f"Skill Executor server listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
