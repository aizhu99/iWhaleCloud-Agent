# Agent Skill Executor

这是一个围绕“通用 agent skill 执行器”研究的 Python Demo。

目标不是为某个固定 skill 写死调用逻辑，而是研究如何基于 LLM API，把一个本地 skill package 的信息逐步暴露给大模型，让它像 Claude Code 一样完成：

`Plan -> Inspect -> Dry-run -> Execute -> Observe -> Critic -> Repair -> Final`

当前仓库已经统一为一条主线：

- 只保留通用 `skill package` 执行架构
- 不再围绕 `render_pdf` / `render_image` 这类 demo skill 开发
- 以 `Kami/Kami` 作为当前样例 skill package 做测试与演示

## 当前能力

- 最小 HTTP Server，支持任务提交、轮询、事件查询、产物下载
- 中文前端控制台，展示：
  - 任务总览
  - Agent 执行阶段
  - 完整事件流
  - LLM request / response 的中文过程说明
  - 最终产物预览
- LLM 双通道：
  - 优先原生 tool calling
  - 不可用时自动降级为严格 JSON 协议
- 通用 package 动作协议：
  - `plan`
  - `discover_skills`
  - `inspect_skill_file`
  - `propose_command`
  - `dry_run_command`
  - `execute_command`
  - `observe_workspace`
  - `read_workspace_file`
  - `write_workspace_file`
  - `register_artifact`
  - `inspect_artifacts`
  - `read_artifact`
  - `critic_review`
  - `final`
- 工作区隔离：
  - 每个任务都会把 skill package 复制到 `workspace/runs/<task_id>/<package_id>/`
  - 避免直接污染原始 package 目录
- artifact 注册、事件日志、缓存复用
- 自动重试：
  - 支持 dry-run 失败后修复重试
  - 支持 LLM 429 限流退避重试

## 当前样例：Kami

当前通过 `Kami/Kami` 来验证通用 skill package 执行链路。

执行器不会预先写死“如何调用 Kami”，而是通过：

1. 发现 package
2. 读取 `SKILL.md` / `AGENTS.md` / 模板文件
3. 在运行副本工作区里写入任务相关文件
4. dry-run 命令
5. 执行命令
6. 观察输出
7. 注册 artifact
8. 审稿验收
9. 必要时修复重试

来完成通用执行。

## 技术约束

- 语言：Python
- LLM Base URL：`https://lab.iwhalecloud.com/gpt-proxy/anthropic`
- 模型：`claude-sonnet-4-6`
- 鉴权：环境变量 `ANTHROPIC_API_KEY`
- Header：`Authorization: Bearer <key>`

## 默认配置

- 最大迭代轮数：`12`
- 每步最大重试次数：`3`
- 上下文上限：`12000 tokens` 的保守近似，代码中按 `48000 chars` 截断
- LLM 最大重试次数：`4`
- 重试退避基数：`2s`

## 配置 API Key

在项目根目录创建 `.env`：

```env
ANTHROPIC_API_KEY=your_key
EXECUTOR_LLM_BACKEND=auto
```

也支持 PowerShell：

```powershell
$env:ANTHROPIC_API_KEY="your_key"
$env:EXECUTOR_LLM_BACKEND="auto"
```

## 启动方式

```bash
python -m app.main
```

启动后访问：

- 前端控制台：`http://127.0.0.1:8000/`
- 运行时信息：`http://127.0.0.1:8000/runtime`

如果 `GET /runtime` 返回：

```json
{
  "active_backend": "anthropic",
  "api_key_present": true
}
```

说明当前已经连接到真实 LLM。

## HTTP API

- `POST /tasks`
- `GET /tasks`
- `GET /tasks/{task_id}`
- `GET /tasks/{task_id}/events`
- `GET /artifacts`
- `GET /artifacts/{artifact_id}`
- `GET /runtime`
- `GET /health`

## 示例任务

### 1. 用 Kami 生成一页 PDF 简报

```bash
curl -X POST http://127.0.0.1:8000/tasks ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"请使用 Kami skill package 生成一页中文 PDF 简报，主题为数字员工 Agent Skill 执行器。\",\"constraints\":{\"package_id\":\"kami\",\"title\":\"数字员工 Agent Skill 执行器\",\"subtitle\":\"Kami 通用执行测试\"}}"
```

### 2. 用 Kami 生成 landing page

```bash
curl -X POST http://127.0.0.1:8000/tasks ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"请使用 Kami skill package 生成一个数字员工 Agent Skill 执行器 landing page。\",\"constraints\":{\"package_id\":\"kami\",\"command\":\"python scripts/build.py landing-page\",\"title\":\"Digital Worker Skill Executor\",\"subtitle\":\"Landing Page Test\"}}"
```

## 工作区结构

- `workspace/artifacts/`
- `workspace/artifacts.json`
- `workspace/events.jsonl`
- `workspace/tasks.json`
- `workspace/runs/<task_id>/<package_id>/`

说明：

- `workspace/runs/...` 是 skill package 的任务级运行副本
- `events.jsonl` 记录完整事件流，适合前端展示与审计
- `artifacts.json` 记录 artifact 元信息与缓存键

## 前端页面说明

前端页面不是 API Key 检查页，而是通用 agent skill 执行器的最小客户端。

重点展示：

- 用户任务如何被 LLM 规划
- LLM 读取了哪些 package 文档
- LLM 建议了什么命令
- dry-run 和真实执行结果是什么
- 执行器如何观察 workspace
- critic 如何审稿与指出问题
- 最终产物是什么

## 429 Too Many Requests

如果代理返回 `429 Too Many Requests`，当前实现会自动：

- 记录 `llm_retry` 事件
- 按退避策略自动重试
- 超过上限后再失败

如果你想先验证执行器主链路，可以临时切到 mock：

```env
EXECUTOR_LLM_BACKEND=mock
```

## 运行测试

```bash
python -m unittest discover -s tests -v
```

当前测试覆盖：

- 通用 package 流程可以生成 PDF artifact
- `events.jsonl` 中出现关键事件
- dry-run 失败后可自动修复并最终成功
- 同一输入第二次执行时出现 cache hit
- HTML 型 landing page artifact 也可注册成功
- HTTP Server 与前端首页可正常访问

## 目录说明

- `agent/`
  - 执行控制器、LLM 后端、协议、上下文管理、workspace、local runtime、skill package 注册
- `app/`
  - HTTP Server 与前端页面
- `Kami/Kami/`
  - 当前样例 skill package
- `schemas/`
  - 执行协议 schema
- `tests/`
  - 自动化测试

## 当前边界

当前已经具备“通用 skill package 执行器”的主骨架，但仍有一些后续迭代空间：

- 让真实 LLM 更稳定地产生完整的任务文件内容，而不只是依赖 mock 路径
- 继续增强命令安全模型与沙箱策略
- 增强跨 package 的 artifact 验收规则抽象
- 补充更多不同技术栈的 skill package 样例，例如 Node 类 skill
