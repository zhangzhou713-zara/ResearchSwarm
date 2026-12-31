# ResearchSwarm 系统架构说明

## 1. 总体混合多 Agent 拓扑

```mermaid
flowchart TD
    User["科研人员（主终端 Master / 网页控制台 :8501）"] --> Master["Master Agent 协调器 (hybrid_master.py)"]
    Master -->|通过 agy 拆解自然语言任务| SQLite["SQLite WAL 状态库 (missions, tasks, workers, messages, file_locks, approvals, quotas)"]
    Master -->|动态创建与关闭| Tmux["tmux 会话: ai_research_workers (默认最多 2 个 Worker)"]
    Tmux --> W1["独立窗口 worker_1 (worker_daemon.py -> 独立 agy CLI + 原生子 Agent)"]
    Tmux --> W2["独立窗口 worker_2 (worker_daemon.py -> 独立 agy CLI + 原生子 Agent)"]
    W1 <-->|原子认领 / 文件锁 / 产物写回| SQLite
    W2 <-->|原子认领 / 文件锁 / 产物写回| SQLite
    SQLite --> Monitor["Streamlit 实时网页监控台 (127.0.0.1:8501)"]
    Tmux -->|capture-pane 实时终端输出| Monitor
    AgyUsage["agy usage --json 实时额度"] --> Monitor
```

## 2. 核心子系统

### 2.1 SQLite + tmux 混合调度器（`research_system/`）
- **`state_store.py`**：基于 SQLite WAL 模式和 `BEGIN IMMEDIATE` 原子事务持久化所有任务、Worker、消息、文件锁、审批与额度快照。
  - **DAG 依赖调度**：仅当任务的所有上游 `dependencies` 均为 `completed` 时才允许认领。
  - **并发文件锁（`file_locks`）**：保证同一时刻绝不会有两个 Agent 同时修改相同文件。
  - **预算熔断**：强制执行 `max_wall_time_seconds=900s` 与 `max_model_calls=20`。
  - **断点恢复**：基于 `psutil` 自动检测异常退出 Worker 的孤儿任务，释放陈旧文件锁并重排执行。
- **`tmux_manager.py`**：动态拉起和关闭独立 Worker 窗口，维护 `max_workers <= 2` 上限，支持随时 `tmux attach` 实时观察和网页端 `capture-pane` 捕获。
- **`worker_daemon.py`**：在各自独立 tmux 窗口中运行，流式执行真实 `agy -p --output-format stream-json` 实例，输出实时可见，记录真实 `conversation_id`、`num_turns` 与 token 消耗。

### 2.2 7 角色 8 阶段严谨科研闭环（`workflow.py`、`roles/`、`reviewer/`）
内置 4 道阶段门控（Stage Gates）：
- **Gate G1（规划与理论门控）**：核查文献引用 SHA-256 溯源、假设可证伪性与实验预算上限；
- **Gate G2（代码实现门控）**：隔离工作区开发、单元冒烟测试、`base_manifest.json` 冲突检测与受控合并；
- **Gate G3（实验完整性门控）**：核查全部实验状态 `completed`、精确迭代行数、零 `NaN`/`Inf`；
- **Gate G4（独立审稿门控）**：独立复算原始 `metrics.jsonl` 均值/中位数/显著性检验（误差 `< 1e-6`）、公平预算审计与受限返工修订。

### 2.3 安全受控的 Antigravity 桥接层（`agy_bridge.py`）
- 严禁 `--dangerously-skip-permissions`；
- 只读角色强制 `--mode plan`；
- 代码修改角色强制在隔离工作区执行，严禁直接修改基线目录（`examples/sphere_optimization/`）。

### 2.4 本地实时监控台（`research_monitor/`）
严格监听 `127.0.0.1:8501`，融合原有 6 个监控标签页与全新的“混合多 Agent 指挥台”，支持自然语言下发、人工审批、暂停/恢复/取消、DAG 拓扑查看、实时 Worker 终端输出和官方额度进度展示。
