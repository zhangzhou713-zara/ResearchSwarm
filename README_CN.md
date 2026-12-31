# ResearchSwarm

**混合式多 Agent 自主科研框架**  
*Antigravity 原生多 Agent + tmux 独立终端管理 + SQLite DAG Python 调度器 + 可复用科研 Skills + 本地实时网页监控*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](./pyproject.toml)

> [English README](./README.md) · [中文架构说明](./docs/ARCHITECTURE_CN.md) · [安装与多用户上手指南](./docs/GETTING_STARTED.md) · [许可证与安全合规审计](./docs/LICENSE_AND_COMPLIANCE_AUDIT.md)

---

## 项目简介

**ResearchSwarm** 允许科研人员**仅通过一个主终端（Master）或本地网页控制台输入自然语言**，即可指挥多个运行在独立 `tmux` 窗口中的 **Antigravity (`agy`)** Agent 协同开展科研工作。每个 Worker 均可实时进入终端观察，支持原生子 Agent 协作，通过 SQLite WAL 调度器实现 DAG 依赖调度、文件锁防并发修改冲突、失败重试与断点恢复，并在 `http://localhost:8501` 实时展示全链路状态、终端输出、通信记录、额度消耗与实验收敛曲线。

### 核心特性

- **单一主终端自然语言指挥**：在 Master 终端或网页输入自然语言科研需求，Master 自动拆解并行 DAG 任务并汇总各 Worker 成果。
- **独立 `tmux` Worker 窗口**：自动创建与动态关闭独立 Worker 窗口（默认上限 `2` 个），随时通过 `tmux attach -t ai_research_workers` 切入查看任意 Agent 的真实工作过程。
- **双引擎科研调度**：
  1. **混合式 Master + tmux Worker DAG 调度器**（`research_system/hybrid_cli.py`、`state_store.py`）：SQLite WAL 持久化、并行认领、文件锁防冲突（`file_locks`）、死进程孤儿任务断点恢复、人工审批、暂停/恢复/取消。
  2. **7 角色 8 阶段严谨科研闭环**（`research_system/cli.py`、`workflow.py`）：`PI 规划 -> 文献溯源 -> 数学推导 -> 隔离工作区代码实现与 Gate 2 合并 -> 受控多随机种子实验 -> 纯 Python 统计检验 -> 独立审稿 -> PI 综合`，支持零额度 `deterministic` 模式与真实 `agy-hybrid` 模式。
- **8 个可复用科研 Skills（`.agents/skills/`）**：文献检索、数学推导、算法设计、代码实现、实验验证、统计分析、独立审稿、科研调度。
- **`localhost:8501` 本地实时监控台**：保留实验对比、收敛曲线、进程资源与多 Agent 科研闭环视图，并集成混合多 Agent 指挥台（Master/Worker 状态、tmux 窗口、Agent 通信记录、实时终端输出、DAG 依赖拓扑、自然语言下发、人工审批/暂停/恢复/取消、模型调用次数与真实 `agy usage` 账户额度、科研成果历史）。
- **默认安全与预算护栏**：严禁 `--dangerously-skip-permissions`；只读角色强制 `--mode plan`；代码修改强制隔离工作区与文件锁；监控仅监听 `127.0.0.1`；初始资源上限为最多 `2` 个 Worker、最多 `1` 轮科研循环、最长 `15` 分钟、最多 `20` 次模型调用。

---

## 快速开始

### 1. 环境要求
- **Python 3.10+**
- **tmux**（macOS：`brew install tmux`；Ubuntu/Debian：`sudo apt install tmux`）
- **Google Antigravity CLI (`agy`)**：如需运行真实大模型协作，请使用**你自己的 Antigravity 账号**执行 `agy login`（离线/无账号亦可先运行 `deterministic` 模式与全量自动化测试）。

### 2. 一键安装

```bash
git clone https://github.com/zhangzhou713-zara/ResearchSwarm.git
cd ResearchSwarm
bash scripts/install.sh
```

### 3. 运行可复现优化算法多 Agent 协作示例

在 **5D Sphere** 与 **5D Rastrigin** 上自动对比 **Rechenberg 1/5 成功率自适应 `(1+1)-ES`（带停滞重启）** 与 **RandomSearch / 高斯爬山消融**（30 次受控实验、Welch t 检验、Mann-Whitney U 精确检验、SHA-256 溯源与独立审稿）：

```bash
# 零额度离线确定性复现（约 3 秒完成完整 7 角色闭环）
bash scripts/run_example.sh deterministic

# 使用你自己的 Antigravity 账号运行真实 agy-hybrid 模式
agy login
bash scripts/run_example.sh agy-hybrid
```

### 4. 一键启动（网页监控 + 2 个独立 tmux Worker）

```bash
bash scripts/start.sh
```

启动后：
- 浏览器访问 **`http://localhost:8501`**（打开 **🎛️ 混合多 Agent 指挥台**）；
- 或在主终端直接输入自然语言下发并行任务：

```bash
.venv/bin/python -m research_system.hybrid_cli dispatch \
  "请并行核查 examples/sphere_optimization/README.md 的基线协议与最新统计分析报告，验证 1/5th-rule (1+1)-ES 相对 RandomSearch 的优势，并给出下一轮可证伪假设。" \
  --wait
```

- 随时进入 Worker 终端观察实时输出：

```bash
tmux attach -t ai_research_workers
# 在 tmux 中按 Ctrl-b n / Ctrl-b p 切换 worker_1 与 worker_2；按 Ctrl-b d 退出观察
```

- 常用控制命令（审批、暂停、恢复、取消、断点恢复、动态增减 Worker）：

```bash
.venv/bin/python -m research_system.hybrid_cli status
.venv/bin/python -m research_system.hybrid_cli quota
.venv/bin/python -m research_system.hybrid_cli approve --mission-id <MISSION_ID>
.venv/bin/python -m research_system.hybrid_cli pause   --mission-id <MISSION_ID>
.venv/bin/python -m research_system.hybrid_cli resume  --mission-id <MISSION_ID>
.venv/bin/python -m research_system.hybrid_cli cancel  --mission-id <MISSION_ID>
.venv/bin/python -m research_system.hybrid_cli recover
.venv/bin/python -m research_system.hybrid_cli stop-all
```

---

## 自动化测试

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/test_monitor_smoke.py
```

---

## 开源许可证与合规说明

- 本项目采用 **[Apache License 2.0](./LICENSE)** 开源发布。
- **独立项目声明与 Antigravity 使用条款**：ResearchSwarm 为独立社区开源项目，与 Google 无隶属或背书关系。系统仅通过官方无头 CLI（`agy -p --output-format stream-json`）、`agy usage` 及官方扩展目录（`.agents/skills/`）调用未修改的 `agy` 客户端，不提取、共享或代理任何登录凭证。每位用户需使用自己的 Antigravity 账号并遵守 Google Antigravity 服务条款。详见 [许可证与安全合规审计报告](./docs/LICENSE_AND_COMPLIANCE_AUDIT.md)。
