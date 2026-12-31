# 本地实时 AI 科研监控系统 (`research_monitor`)

基于 Python + Streamlit 构建的深色主题本地实时 AI 科研监控系统，所有代码、数据、日志与断点均保存在仓库工作目录内，仅监听 `127.0.0.1`（localhost）。

## 核心功能

1. **AI Agent 监控**：自动检测 Antigravity CLI（`agy server status`、`agy conversations list`、`ConversationService`），并支持多 Agent 结构化任务状态（当前任务、执行状态、已完成任务、下一步计划），不虚构官方未暴露的 Token 或状态。
2. **终端、tmux 与日志监控**：支持多 tmux 会话/窗格实时输出捕获、实验日志尾部实时查看、错误/警告自动提取、工作区代码修改记录与历史日志一键归档。
3. **实验指标与收敛曲线**：兼容 `examples/sphere_optimization` 历史实验与本系统启动的受控实验，实时展示进度、运行时间、随机种子、迭代次数、Loss、Fitness，自动绘制交互式收敛曲线并支持多实验叠加对比。
4. **安全任务控制与断点恢复**：支持暂停（`SIGSTOP`）、恢复（`SIGCONT`）、人工二次确认后停止（`SIGTERM`/`SIGKILL`），以及从 `checkpoint.json` 无缝恢复运行。
5. **科研轮次记录**：记录每轮科研假设、算法修改、实验结果与研究结论，支持导出 Markdown。
6. **系统与进程资源监控**：基于 `psutil` 实时监控 CPU、内存、负载、磁盘以及科研相关进程资源占用。

## 启动与重启方法

前台启动（默认端口 `8501`，仅监听 `127.0.0.1`）：

```bash
cd research_monitor
bash start_monitor.sh
```

指定其他本地端口（例如 `8502`）：

```bash
cd research_monitor
bash start_monitor.sh 8502
```

后台启动并记录服务日志：

```bash
cd research_monitor
nohup bash start_monitor.sh 8501 > data/streamlit_server.log 2>&1 &
```

停止本地服务：

```bash
pkill -f "research_monitor/app.py"
```

浏览器访问地址：`http://localhost:8501`（或 `http://127.0.0.1:8501`）。

## 外部脚本 / Agent 接入格式

任何外部 AI Agent 或 tmux 脚本可通过内置 CLI 工具实时上报状态：

```bash
.venv/bin/python research_monitor/scripts/update_agent.py \
  --id agent_02 \
  --name "算法优化 Agent" \
  --status running \
  --task "测试 Rastrigin 函数下的爬山法" \
  --done "完成基线随机搜索" \
  --next "对比不同随机种子稳定性" \
  --tmux research_1
```

也可以直接向 `research_monitor/data/agents/<agent_id>.json` 写入如下 JSON：

```json
{
  "agent_id": "agent_02",
  "name": "算法优化 Agent",
  "status": "running",
  "current_task": "测试 Rastrigin 函数下的爬山法",
  "completed_tasks": ["完成基线随机搜索"],
  "next_plan": ["对比不同随机种子稳定性"],
  "tmux_session": "research_1",
  "updated_at": "2026-12-31 03:10:00"
}
```
