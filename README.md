# Digital Worker Skill Executor Demo

一个最小可运行的“数字员工 / Agent Skill 执行器”Demo。它通过多轮 `Plan -> Dry-run -> Act -> Observe -> Verify -> Critic -> Repair -> Final` 循环来驱动 skill 执行，并提供本地 HTTP Server、CLI、workspace artifact 管理、事件流审计、缓存复用和自动修复能力。

## 默认值

- 最大迭代轮数：`10`
- 每 step 最大重试次数：`3`
- 上下文预算：`12000 tokens` 的保守近似，代码中按 `48000 chars` 做截断/摘要
- tool calling 探测：如果响应里没有原生 tool call block，自动降级到严格 JSON 协议

这些值都可以通过环境变量覆盖，见 `.env.example`。

## 技术说明

- 语言：Python
- LLM API Base URL：`https://lab.iwhalecloud.com/gpt-proxy/anthropic`
- 模型名：`claude-sonnet-4-6`
- 鉴权：环境变量 `ANTHROPIC_API_KEY`，请求头 `Authorization: Bearer <key>`
- HTTP Server：标准库 `http.server`
- 默认离线后端：`mock`
- 真实 Anthropic 模式：设置 `ANTHROPIC_API_KEY` 且 `EXECUTOR_LLM_BACKEND=anthropic` 或 `auto`

> 当前 Demo 为了保证离线可评测，运行时默认只依赖 Python 标准库。没有 API Key 时会自动使用 mock planner/critic；有 API Key 时可以切到真实 Anthropic 代理。

## 目录结构

- `app/`：HTTP server
- `agent/`：controller、protocol、prompts、context manager、workspace、LLM backend
- `skills/`：manifest + handler
- `schemas/`：协议与 manifest schema
- `tests/`：自动化评测
- `workspace/`：运行期输出目录
- `cli.py`：CLI 入口

## 启动 HTTP Demo

```bash
python -m app.main
```

服务默认监听 `http://127.0.0.1:8000`。

### 示例 1：提交 PDF 任务

```bash
curl -X POST http://127.0.0.1:8000/tasks \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"生成一页 PDF 简报，标题为 AI 战略，内容为 本周项目进展，风格商务简约\"}"
```

### 示例 2：提交图片任务

```bash
curl -X POST http://127.0.0.1:8000/tasks \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"生成一张 1200x628 的封面图，科技风，包含主标题/副标题\"}"
```

返回中会包含：

- `task_url`
- `events_url`
- 最终在 `GET /tasks/{task_id}` 中可见 `artifact_urls`

## HTTP API

- `POST /tasks`
- `GET /tasks/{task_id}`
- `GET /tasks/{task_id}/events`
- `GET /artifacts`
- `GET /artifacts/{artifact_id}`
- `GET /health`

## CLI

```bash
python cli.py "生成一张 1200x628 的封面图，科技风，包含主标题/副标题"
```

模拟一次 schema 错误并观察自动修复：

```bash
python cli.py "生成一张 1200x628 的封面图，科技风，包含主标题/副标题" --induce-schema-error-once
```

## 一键评测

```bash
python -m unittest discover -s tests -v
```

预期输出：

- PDF/PNG 产物存在
- PDF 元信息显示页数 `>= 1`
- PNG 尺寸匹配 `1200x628`
- `events.jsonl` 含 `plan / dry_run / call_skill / critic_review / final`
- 故意注入 schema 错误后，系统可修复并最终成功
- 相同输入第二次执行时出现 `cache_hit=true`

## Workspace 说明

- 产物落盘：`workspace/artifacts/`
- artifact 索引：`workspace/artifacts.json`
- 事件流：`workspace/events.jsonl`
- 任务状态：`workspace/tasks.json`

artifact 元信息最少包含：

- PDF：`pages`、`text_excerpt`
- Image：`width`、`height`、`format`

## 执行协议

Planner 每轮只能输出以下动作之一：

- `plan`
- `dry_run`
- `call_skill`
- `inspect_artifacts`
- `read_artifact`
- `critic_review`
- `final`

执行器优先尝试原生 tool calling；若响应结构不含 tool call，则退化为严格 JSON 协议解析。

## Skills

### `render_pdf`

- 输入：`title`、`content`、`theme`
- 输出：PDF artifact

### `render_image`

- 输入：`title`、`subtitle`、`style`、`width`、`height`
- 输出：PNG artifact

新增 skill 时，只需要增加：

1. `skills/<skill_name>/manifest.json`
2. `skills/<skill_name>/handler.py`

执行器主循环无需修改。
