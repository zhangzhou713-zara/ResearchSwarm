"""Local Real-Time AI Research Monitoring Dashboard (Streamlit).

Runs strictly on localhost (127.0.0.1) and stores all runtime state inside the repository workspace.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import altair as alt
import pandas as pd
import streamlit as st

from monitor.agent_registry import list_agents, save_agent_state
from monitor.antigravity_client import get_antigravity_status
from monitor.code_tracker import get_code_changes, save_code_baseline
from monitor.config import LOG_ARCHIVES_DIR, VENV_PYTHON, WORKSPACE_ROOT, ensure_directories
from monitor.experiment_store import list_experiments, load_experiment_history, read_log_tail
from monitor.process_controller import (
    archive_log_snapshot,
    pause_experiment,
    resume_experiment_process,
    start_experiment,
    stop_experiment_process,
)
from monitor.research_notes import append_research_round, list_research_rounds
from monitor.research_system_bridge import (
    load_hybrid_orchestrator_state,
    load_research_system_state,
)
from monitor.resource_monitor import get_system_resources, list_research_processes
from monitor.tmux_client import capture_pane, list_tmux_targets
import subprocess

ensure_directories()

st.set_page_config(
    page_title="AI Research Monitor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
div[data-testid="stMetric"] {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 0.75rem 1rem;
}
.status-badge {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.badge-running { background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid #059669; }
.badge-paused { background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid #D97706; }
.badge-completed { background: rgba(56, 189, 248, 0.18); color: #38BDF8; border: 1px solid #0284C7; }
.badge-stopped, .badge-interrupted, .badge-failed {
    background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid #DC2626;
}
.badge-idle, .badge-unknown { background: rgba(148, 163, 184, 0.16); color: #CBD5E1; border: 1px solid #475569; }
.card-box {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.75rem;
}
.mono-log {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.80rem;
    line-height: 1.4;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def badge_html(status: str) -> str:
    norm = (status or "unknown").lower()
    if "run" in norm:
        cls = "badge-running"
    elif "pause" in norm:
        cls = "badge-paused"
    elif "comp" in norm:
        cls = "badge-completed"
    elif any(k in norm for k in ("stop", "cancel", "fail", "err", "interrupt")):
        cls = "badge-stopped"
    else:
        cls = "badge-idle"
    return f'<span class="status-badge {cls}">{status}</span>'


def fmt_num(val: Any, digits: int = 6) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🔬 AI 科研监控台")
    st.caption(f"工作目录: `{WORKSPACE_ROOT}`")

    auto_refresh = st.toggle("自动刷新监控面板", value=True)
    refresh_interval = st.selectbox(
        "刷新周期 (秒)",
        options=[2, 3, 5, 10],
        index=1,
        disabled=not auto_refresh,
    )
    if st.button("立即手动刷新", width="stretch"):
        st.rerun()

    st.divider()
    st.markdown("### 启动新受控实验")
    with st.form("launch_experiment_form", clear_on_submit=False):
        f_problem = st.selectbox("测试函数", ["Sphere", "Rastrigin", "Rosenbrock"])
        f_algo = st.selectbox("优化算法", ["RandomSearch", "GaussianHillClimb"])
        c1, c2 = st.columns(2)
        f_dim = c1.number_input("维度", min_value=2, max_value=50, value=5, step=1)
        f_seed = c2.number_input("随机种子", min_value=0, max_value=999999, value=42, step=1)
        c3, c4 = st.columns(2)
        f_iters = c3.number_input("迭代次数", min_value=50, max_value=50000, value=800, step=50)
        f_delay = c4.number_input("步间隔(s)", min_value=0.0, max_value=1.0, value=0.02, step=0.01, format="%.2f")
        f_ckpt = st.number_input("断点保存间隔(步)", min_value=10, max_value=5000, value=100, step=10)
        f_agent = st.text_input("关联 Agent ID", value="agent_opt_01")
        submitted = st.form_submit_button("启动实验", width="stretch", type="primary")
        if submitted:
            res = start_experiment(
                problem=f_problem,
                algorithm=f_algo,
                dimension=int(f_dim),
                max_iterations=int(f_iters),
                seed=int(f_seed),
                step_delay=float(f_delay),
                checkpoint_interval=int(f_ckpt),
                agent_id=f_agent.strip() or "agent_opt_01",
            )
            if res["ok"]:
                st.success(res["message"])
                st.rerun()
            else:
                st.error(res["message"])

    st.divider()
    st.caption("仅监听 `127.0.0.1` · 不虚构不可获取的 Token/状态")


run_every_val = refresh_interval if auto_refresh else None


# ---------- Header ----------
st.markdown("# 本地实时 AI 科研监控系统")
st.caption("支持多 AI Agent、多 tmux 会话、实验指标与收敛曲线、任务控制（含人工确认终止）、断点恢复与科研记录")

tab_overview, tab_hybrid, tab_exp, tab_logs, tab_notes, tab_sys, tab_collab = st.tabs(
    [
        "🤖 总览与 Agent",
        "🎛️ 混合多 Agent 指挥台",
        "📈 实验与收敛对比",
        "🖥️ 终端、tmux 与日志",
        "📝 科研记录",
        "⚙️ 系统资源与进程",
        "🧬 多 Agent 科研协同",
    ]
)


# ---------- Tab 1: Overview & Multi-Agent ----------
with tab_overview:
    @st.fragment(run_every=run_every_val)
    def render_overview_live() -> None:
        sys_res = get_system_resources()
        experiments = list_experiments()
        agents = list_agents()
        tmux_info = list_tmux_targets()
        agy_info = get_antigravity_status()

        running_exps = [e for e in experiments if e["status"] == "running"]
        paused_exps = [e for e in experiments if e["status"] == "paused"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("注册 Agent 数", len(agents))
        k2.metric("运行中/暂停实验", f"{len(running_exps)} / {len(paused_exps)}", f"总计 {len(experiments)}")
        k3.metric("tmux 会话 / 窗格", f"{len(tmux_info['sessions'])} / {len(tmux_info['panes'])}")
        k4.metric("CPU 占用", f"{sys_res['cpu_percent']}%", f"{sys_res['cpu_count_logical']} 逻辑核")
        k5.metric(
            "内存占用",
            f"{sys_res['memory_percent']}%",
            f"{sys_res['memory_used_gb']} / {sys_res['memory_total_gb']} GB",
        )
        st.caption(f"最近刷新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        st.markdown("### 1. Antigravity CLI 官方状态接口")
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.markdown(f"**CLI 检测**：{'已安装' if agy_info['cli_installed'] else '未检测到'} (`{agy_info['cli_path'] or 'N/A'}`)")
            srv = agy_info.get("server_status") or {}
            st.markdown(f"**共享 CLI Server**：{'在线' if srv.get('ok') else '未连接/不可达'}")
            if srv.get("stdout"):
                st.code(srv["stdout"], language="text")
            elif srv.get("stderr"):
                st.caption(f"状态说明：{srv['stderr']}")
            quota_info = agy_info.get("quota") or {}
            if quota_info.get("available") and quota_info.get("groups"):
                st.markdown("**账户实时剩余额度 (`agy usage`)：**")
                for grp in quota_info["groups"]:
                    st.caption(str(grp.get("name", "")))
                    for b in grp.get("buckets") or []:
                        frac = float(b.get("remaining_fraction", 0.0))
                        pct = max(0.0, min(100.0, frac * 100.0))
                        st.progress(min(1.0, max(0.0, frac)), text=f"{b.get('name', '')}: {pct:.1f}%")
            st.caption(agy_info["capabilities_note"])
            st.markdown("</div>", unsafe_allow_html=True)

        with col_b:
            svc = agy_info["service"]
            if svc["available"] and svc["conversations"]:
                st.success(f"ConversationService 已连接（{len(svc['conversations'])} 个会话）")
                st.dataframe(
                    pd.DataFrame(svc["conversations"])[
                        ["id", "title", "run_state", "update_time", "token_usage"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info(f"ConversationService：{svc['reason']}")
                if agy_info["cli_conversations_raw"]:
                    st.caption("通过 `agy conversations list` 读取到的本地会话：")
                    st.code(agy_info["cli_conversations_raw"], language="text")
                elif agy_info["cli_conversations_error"]:
                    st.caption(f"`agy conversations list` 返回：{agy_info['cli_conversations_error']}")

        st.markdown("### 2. 多 AI Agent 结构化任务状态 (`data/agents/*.json`)")
        if not agents:
            st.info("尚无结构化 Agent 状态记录。启动实验后会自动生成，也可在下方手动登记或通过脚本写入 `data/agents/<id>.json`。")
        else:
            cols = st.columns(2)
            for idx, ag in enumerate(agents):
                with cols[idx % 2]:
                    st.markdown(
                        f"""
                        <div class="card-box">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                                <strong>{ag['name']}</strong>
                                {badge_html(ag.get('status', 'unknown'))}
                            </div>
                            <div style="font-size:0.82rem;color:#9CA3AF;margin:0.35rem 0;">
                                ID: <code>{ag['agent_id']}</code> · 更新: {ag.get('updated_at', 'N/A')}
                                {(' · tmux: <code>' + ag['tmux_session'] + '</code>') if ag.get('tmux_session') else ''}
                                {(' · PID: <code>' + str(ag['pid']) + '</code>') if ag.get('pid') else ''}
                            </div>
                            <div><strong>当前任务：</strong>{ag.get('current_task') or '（未上报）'}</div>
                            {('<div style="color:#93C5FD;font-size:0.85rem;margin-top:0.25rem;">' + ag['notes'] + '</div>') if ag.get('notes') else ''}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    c_done, c_next = st.columns(2)
                    with c_done:
                        st.caption("已完成任务")
                        if ag.get("completed_tasks"):
                            for item in ag["completed_tasks"]:
                                st.markdown(f"- ✅ {item}")
                        else:
                            st.caption("暂无")
                    with c_next:
                        st.caption("下一步计划")
                        if ag.get("next_plan"):
                            for item in ag["next_plan"]:
                                st.markdown(f"- ➡️ {item}")
                        else:
                            st.caption("暂无")

    render_overview_live()

    with st.expander("➕ 登记 / 更新 AI Agent 任务状态", expanded=False):
        with st.form("agent_update_form"):
            c1, c2, c3 = st.columns(3)
            ag_id = c1.text_input("Agent ID", value="agent_research_01")
            ag_name = c2.text_input("Agent 名称", value="主科研 Agent")
            ag_status = c3.selectbox("执行状态", ["running", "idle", "paused", "completed", "blocked"])
            ag_cur = st.text_input("当前任务", placeholder="例如：对比 Sphere 函数下 RandomSearch 与 HillClimb 收敛速度")
            c4, c5 = st.columns(2)
            ag_done = c4.text_area("已完成任务（每行一条）", height=90)
            ag_next = c5.text_area("下一步计划（每行一条）", height=90)
            c6, c7 = st.columns(2)
            ag_tmux = c6.text_input("关联 tmux 会话（可选）")
            ag_notes = c7.text_input("备注（可选）")
            if st.form_submit_button("保存 Agent 状态", type="primary"):
                save_agent_state(
                    agent_id=ag_id,
                    name=ag_name,
                    status=ag_status,
                    current_task=ag_cur,
                    completed_tasks=ag_done.splitlines(),
                    next_plan=ag_next.splitlines(),
                    tmux_session=ag_tmux,
                    notes=ag_notes,
                )
                st.success(f"已更新 Agent `{ag_id}` 状态")
                st.rerun()


# ---------- Tab 2: Experiments, Control & Convergence Comparison ----------
with tab_exp:
    @st.fragment(run_every=run_every_val)
    def render_experiments_live() -> None:
        experiments = list_experiments()
        if not experiments:
            st.info("暂无实验记录。请在左侧栏点击“启动实验”，或运行 `examples/sphere_optimization/run_experiment.py`。")
            return

        table_rows = [
            {
                "实验 ID": e["experiment_id"],
                "来源": e["source"],
                "函数": e["problem"],
                "算法": e["algorithm"],
                "状态": e["status"],
                "进度(%)": round(e["progress_pct"], 1),
                "迭代": f"{e['current_iteration']}/{e['max_iterations']}",
                "随机种子": e["seed"],
                "Best Loss": fmt_num(e["best_loss"], 6),
                "Best Fitness": fmt_num(e["best_fitness"], 6),
                "耗时(s)": round(e["elapsed_seconds"], 2),
                "断点": f"iter {e['checkpoint_iteration']}" if e["has_checkpoint"] else "无",
                "PID": e["pid"] or "-",
            }
            for e in experiments
        ]
        st.markdown("### 实验总览")
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        exp_ids = [e["experiment_id"] for e in experiments]
        selected_id = st.selectbox("选择要查看与控制的实验", exp_ids, key="selected_exp_id")
        exp = next(e for e in experiments if e["experiment_id"] == selected_id)

        st.markdown(
            f"#### {exp['name']} &nbsp; {badge_html(exp['status'])}",
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, max(0.0, exp["progress_pct"] / 100.0)))

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("进度", f"{exp['progress_pct']:.1f}%", f"{exp['current_iteration']}/{exp['max_iterations']}")
        m2.metric("运行时间", f"{exp['elapsed_seconds']:.2f}s")
        m3.metric("随机种子", str(exp["seed"]))
        m4.metric("Best Loss", fmt_num(exp["best_loss"], 6), f"当前 {fmt_num(exp['current_loss'], 4)}")
        m5.metric("Best Fitness", fmt_num(exp["best_fitness"], 6))
        m6.metric("改进次数", str(exp["improvement_count"] if exp["improvement_count"] is not None else "N/A"))

        # Process control panel
        if exp["source"] == "managed":
            st.markdown("#### 任务控制（暂停 / 恢复 / 人工确认停止 / 断点恢复）")
            b1, b2, b3, b4 = st.columns(4)

            if b1.button(
                "⏸️ 暂停任务",
                disabled=not (exp["status"] == "running" and exp["pid"]),
                width="stretch",
                key=f"pause_{selected_id}",
            ):
                res = pause_experiment(exp["exp_dir"], int(exp["pid"]))
                (st.success if res["ok"] else st.error)(res["message"])
                st.rerun()

            if b2.button(
                "▶️ 恢复运行",
                disabled=not (exp["status"] == "paused" and exp["pid"]),
                width="stretch",
                key=f"resume_{selected_id}",
            ):
                res = resume_experiment_process(exp["exp_dir"], int(exp["pid"]))
                (st.success if res["ok"] else st.error)(res["message"])
                st.rerun()

            if b3.button(
                "🛑 请求停止进程",
                disabled=not (exp["status"] in ("running", "paused") and exp["pid"]),
                width="stretch",
                key=f"req_stop_{selected_id}",
            ):
                st.session_state["pending_stop_exp"] = {
                    "experiment_id": exp["experiment_id"],
                    "pid": int(exp["pid"]),
                    "exp_dir": exp["exp_dir"],
                }

            if b4.button(
                "🔄 从断点恢复运行",
                disabled=not exp["can_resume"],
                width="stretch",
                key=f"ckpt_resume_{selected_id}",
            ):
                res = start_experiment(resume_experiment_id=exp["experiment_id"])
                (st.success if res["ok"] else st.error)(res["message"])
                st.rerun()

            pending = st.session_state.get("pending_stop_exp")
            if pending and pending["experiment_id"] == exp["experiment_id"] and exp["pid"]:
                st.warning(
                    f"⚠️ 危险操作需人工确认：即将终止实验 `{pending['experiment_id']}` 的进程 `PID={pending['pid']}`（将先发送 SIGTERM 触发断点保存）。"
                )
                confirm_chk = st.checkbox(
                    f"我已确认要终止进程 PID={pending['pid']}",
                    key=f"confirm_chk_{selected_id}",
                )
                force_chk = st.checkbox(
                    "强制终止 (SIGKILL，不等待断点保存)",
                    value=False,
                    key=f"force_chk_{selected_id}",
                )
                cc1, cc2 = st.columns(2)
                if cc1.button(
                    "✅ 确认终止进程",
                    type="primary",
                    disabled=not confirm_chk,
                    key=f"confirm_stop_btn_{selected_id}",
                ):
                    res = stop_experiment_process(
                        pending["exp_dir"],
                        pending["pid"],
                        force=force_chk,
                    )
                    st.session_state.pop("pending_stop_exp", None)
                    (st.success if res["ok"] else st.error)(res["message"])
                    st.rerun()
                if cc2.button("取消操作", key=f"cancel_stop_btn_{selected_id}"):
                    st.session_state.pop("pending_stop_exp", None)
                    st.rerun()

        # Single experiment convergence chart
        st.markdown("#### 单实验实时收敛曲线")
        cc_opt1, cc_opt2 = st.columns(2)
        metric_choice = cc_opt1.radio(
            "显示指标",
            ["best_loss", "loss", "best_fitness"],
            horizontal=True,
            key="single_metric_choice",
        )
        use_log = cc_opt2.checkbox("Y 轴对数坐标（仅正值 Loss）", value=False, key="single_log_scale")

        df = load_experiment_history(exp)
        if df.empty or metric_choice not in df.columns:
            st.info("暂无可供绘制的迭代曲线数据。")
        else:
            plot_df = df[["iteration", metric_choice]].dropna().copy()
            y_scale = alt.Scale(type="log") if (use_log and (plot_df[metric_choice] > 0).all()) else alt.Scale(type="linear")
            chart = (
                alt.Chart(plot_df)
                .mark_line(color="#38BDF8", strokeWidth=2)
                .encode(
                    x=alt.X("iteration:Q", title="Iteration"),
                    y=alt.Y(f"{metric_choice}:Q", title=metric_choice, scale=y_scale),
                    tooltip=["iteration:Q", alt.Tooltip(f"{metric_choice}:Q", format=".6f")],
                )
                .properties(height=300)
                .interactive()
            )
            st.altair_chart(chart, width="stretch")

        # Multi-experiment historical comparison
        st.divider()
        st.markdown("### 历史实验结果对比")
        default_compare = exp_ids[: min(4, len(exp_ids))]
        compare_ids = st.multiselect(
            "选择多个实验进行收敛曲线叠加对比",
            options=exp_ids,
            default=default_compare,
            key="compare_exp_ids",
        )
        cmp_c1, cmp_c2 = st.columns(2)
        cmp_metric = cmp_c1.radio(
            "对比指标",
            ["best_loss", "best_fitness"],
            horizontal=True,
            key="cmp_metric_choice",
        )
        cmp_log = cmp_c2.checkbox("对比图 Y 轴对数坐标（仅正值 Loss）", value=False, key="cmp_log_scale")
        if compare_ids:
            frames: List[pd.DataFrame] = []
            cmp_summary: List[Dict[str, Any]] = []
            for cid in compare_ids:
                cexp = next(e for e in experiments if e["experiment_id"] == cid)
                cdf = load_experiment_history(cexp, max_points=600)
                if not cdf.empty and cmp_metric in cdf.columns:
                    sub = cdf[["iteration", cmp_metric]].copy()
                    sub["experiment"] = f"{cexp['experiment_id']} ({cexp['algorithm']})"
                    frames.append(sub)
                cmp_summary.append(
                    {
                        "实验 ID": cexp["experiment_id"],
                        "函数": cexp["problem"],
                        "算法": cexp["algorithm"],
                        "种子": cexp["seed"],
                        "状态": cexp["status"],
                        "迭代数": cexp["current_iteration"],
                        "Best Loss": fmt_num(cexp["best_loss"], 6),
                        "Best Fitness": fmt_num(cexp["best_fitness"], 6),
                        "耗时(s)": round(cexp["elapsed_seconds"], 3),
                    }
                )
            if frames:
                all_df = pd.concat(frames, ignore_index=True)
                cmp_y_scale = (
                    alt.Scale(type="log")
                    if (cmp_log and (all_df[cmp_metric] > 0).all())
                    else alt.Scale(type="linear")
                )
                cmp_chart = (
                    alt.Chart(all_df)
                    .mark_line(strokeWidth=2)
                    .encode(
                        x=alt.X("iteration:Q", title="Iteration"),
                        y=alt.Y(f"{cmp_metric}:Q", title=cmp_metric, scale=cmp_y_scale),
                        color=alt.Color("experiment:N", title="实验"),
                        tooltip=[
                            "experiment:N",
                            "iteration:Q",
                            alt.Tooltip(f"{cmp_metric}:Q", format=".6f"),
                        ],
                    )
                    .properties(height=320)
                    .interactive()
                )
                st.altair_chart(cmp_chart, width="stretch")
            st.dataframe(pd.DataFrame(cmp_summary), width="stretch", hide_index=True)

    render_experiments_live()


# ---------- Tab 3: Terminal, tmux, Logs & Code Changes ----------
with tab_logs:
    @st.fragment(run_every=run_every_val)
    def render_terminal_logs_live() -> None:
        st.markdown("### 1. 多 tmux 会话与窗格实时监控")
        tmux_info = list_tmux_targets()
        if not tmux_info["installed"]:
            st.warning("未检测到 tmux。")
        elif not tmux_info["panes"]:
            st.info("当前未检测到活跃的 tmux 会话。可使用 `tmux new -s research_1` 创建会话，刷新后将自动显示。")
            for err in tmux_info["errors"]:
                st.caption(f"tmux 提示：{err}")
        else:
            st.dataframe(
                pd.DataFrame(tmux_info["sessions"]),
                width="stretch",
                hide_index=True,
            )
            pane_labels = [
                f"[{p['source']}] {p['target']} ({p['current_command']} · PID {p['pane_pid']})"
                for p in tmux_info["panes"]
            ]
            selected_panes = st.multiselect(
                "选择要实时捕获的 tmux 窗格（支持多窗格并排）",
                options=pane_labels,
                default=pane_labels[: min(2, len(pane_labels))],
                key="selected_tmux_panes",
            )
            capture_lines = st.slider("捕获行数", 40, 300, 120, step=20, key="tmux_capture_lines")
            cols = st.columns(max(1, min(2, len(selected_panes))))
            for idx, lbl in enumerate(selected_panes):
                p = tmux_info["panes"][pane_labels.index(lbl)]
                cap = capture_pane(p["target"], lines=capture_lines, socket_str=p["socket"])
                with cols[idx % len(cols)]:
                    st.markdown(f"**窗格 `{p['target']}`** (`{p['current_command']}`)")
                    if cap["ok"]:
                        st.code(cap["output"] or "(当前无输出)", language="text")
                        tmux_errs = [
                            ln for ln in cap["output"].splitlines()
                            if any(k in ln for k in ("ERROR", "Traceback", "Exception", "FAILED"))
                        ]
                        if tmux_errs:
                            st.warning(f"窗格内检测到 {len(tmux_errs)} 条疑似报错行")
                            st.code("\n".join(tmux_errs[-10:]), language="text")
                        if st.button(f"保存 {p['target']} 日志快照", key=f"save_tmux_{idx}_{p['pane_id']}"):
                            saved = archive_log_snapshot(f"tmux_{p['session_name']}_{p['pane_index']}", cap["output"])
                            st.success(f"已归档至 `{saved.name}`")
                    else:
                        st.error(cap["error"])

        st.divider()
        st.markdown("### 2. 实验运行日志与报错提取")
        experiments = list_experiments()
        log_candidates = [e for e in experiments if e.get("log_path")]
        if not log_candidates:
            st.info("暂无可查看的实验日志文件。")
        else:
            log_labels = [f"{e['experiment_id']} ({e['status']})" for e in log_candidates]
            sel_log_lbl = st.selectbox("选择实验日志", log_labels, key="selected_log_exp")
            sel_exp = log_candidates[log_labels.index(sel_log_lbl)]
            tail_n = st.slider("显示尾部行数", 30, 400, 120, step=30, key="exp_log_tail")
            log_data = read_log_tail(sel_exp["log_path"], max_lines=tail_n)

            lcol1, lcol2 = st.columns([2, 1])
            with lcol1:
                st.caption(f"文件：`{sel_exp['log_path']}`（共 {log_data['total_lines']} 行）")
                st.code(log_data["content"] or "(空日志)", language="text")
                if st.button("💾 保存当前日志到历史归档", key="archive_exp_log_btn"):
                    full_text = Path(sel_exp["log_path"]).read_text(encoding="utf-8", errors="replace")
                    saved = archive_log_snapshot(sel_exp["experiment_id"], full_text)
                    st.success(f"历史日志已保存至 `{saved}`")
            with lcol2:
                st.markdown("**报错 / 警告提取**")
                if log_data["errors"]:
                    st.error(f"捕获到 {len(log_data['errors'])} 条警告/错误记录")
                    st.code("\n".join(log_data["errors"]), language="text")
                else:
                    st.success("未检测到 ERROR / Traceback / WARNING")

        # Historical log archives browser
        archives = sorted(LOG_ARCHIVES_DIR.glob("*.log"), reverse=True)
        with st.expander(f"📚 历史日志归档（共 {len(archives)} 份）", expanded=False):
            if not archives:
                st.caption("尚无历史日志归档，点击上方“保存当前日志到历史归档”即可创建。")
            else:
                arch_names = [a.name for a in archives]
                sel_arch = st.selectbox("查看归档日志", arch_names, key="sel_arch_log")
                arch_path = LOG_ARCHIVES_DIR / sel_arch
                arch_text = arch_path.read_text(encoding="utf-8", errors="replace")
                st.download_button(
                    "下载该归档日志",
                    data=arch_text,
                    file_name=sel_arch,
                    mime="text/plain",
                )
                st.code(arch_text[-8000:], language="text")

        st.divider()
        st.markdown("### 3. 工作区代码修改记录")
        changes = get_code_changes()
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("追踪代码文件", changes["total_tracked_files"])
        cc2.metric("新增文件", len(changes["added"]))
        cc3.metric("修改文件", len(changes["modified"]))
        cc4.metric("删除文件", len(changes["deleted"]))
        st.caption(f"文件哈希基线时间：{changes['baseline_captured_at']}")

        if st.button("刷新代码基线快照", key="refresh_code_baseline"):
            save_code_baseline()
            st.success("已更新工作区代码基线快照")
            st.rerun()

        if changes["added"] or changes["modified"] or changes["deleted"]:
            diff_lines = (
                [f"+ {p}" for p in changes["added"]]
                + [f"M {p}" for p in changes["modified"]]
                + [f"- {p}" for p in changes["deleted"]]
            )
            st.code("\n".join(diff_lines), language="diff")
            if changes.get("diffs"):
                with st.expander("查看修改文件行级 Diff", expanded=False):
                    for rel_path, udiff in changes["diffs"].items():
                        st.caption(f"文件：`{rel_path}`")
                        st.code(udiff, language="diff")
        else:
            st.caption("相比基线快照，当前无未记录的代码文件增删改。")

        if changes["git"]["is_git_repo"]:
            st.caption("Git 变更状态：")
            st.code(changes["git"]["status"] or "(working tree clean)", language="text")
            if changes["git"]["diff_stat"]:
                st.code(changes["git"]["diff_stat"], language="text")

        with st.expander("最近修改的工作区代码文件", expanded=False):
            st.dataframe(pd.DataFrame(changes["recent_files"]), width="stretch", hide_index=True)

    render_terminal_logs_live()


# ---------- Tab 4: Structured Research Rounds ----------
with tab_notes:
    st.markdown("### 记录本轮科研假设、算法修改、实验结果与结论")
    experiments_for_notes = list_experiments()
    exp_options = ["(无关联实验)"] + [e["experiment_id"] for e in experiments_for_notes]

    with st.form("research_note_form", clear_on_submit=True):
        r1, r2 = st.columns(2)
        n_exp = r1.selectbox("关联实验", exp_options)
        n_status = r2.selectbox("本轮结论状态", ["verified", "in_progress", "rejected", "needs_followup"])
        n_hyp = st.text_area("科研假设 (Hypothesis)", height=75, placeholder="例如：在 5D Sphere 函数上，引入自适应步长的高斯爬山法比纯均匀随机搜索收敛更快。")
        n_chg = st.text_area("算法与代码修改 (Algorithm Changes)", height=75, placeholder="例如：新增 GaussianHillClimb，步长随迭代进度从 0.12*range 线性衰减。")
        n_res = st.text_area("实验结果摘要 (Experiment Results)", height=75, placeholder="例如：seed=42, 800 步后 Best Loss 从 1.84 降至 0.0042。")
        n_con = st.text_area("研究结论与下一步 (Conclusion)", height=75, placeholder="例如：假设成立；下一步测试多峰 Rastrigin 函数以评估局部极小风险。")
        if st.form_submit_button("保存本轮科研记录", type="primary"):
            if not n_hyp.strip() and not n_con.strip():
                st.warning("请至少填写“科研假设”或“研究结论”。")
            else:
                rec = append_research_round(
                    hypothesis=n_hyp,
                    algorithm_changes=n_chg,
                    experiment_results=n_res,
                    conclusion=n_con,
                    linked_experiment="" if n_exp == "(无关联实验)" else n_exp,
                    status=n_status,
                )
                st.success(f"已记录科研轮次 `{rec['round_id']}`")
                st.rerun()

    st.divider()
    rounds = list_research_rounds()
    st.markdown(f"### 历史科研轮次记录（共 {len(rounds)} 轮）")
    if not rounds:
        st.info("暂无科研记录，请在上方表单录入第一轮假设与结论。")
    else:
        md_lines = ["# AI 科研实验记录\n"]
        for rd in rounds:
            md_lines.append(
                f"## {rd['round_id']} ({rd['timestamp']}) [{rd.get('status', '')}]\n"
                f"- **关联实验**: {rd.get('linked_experiment') or '无'}\n"
                f"- **科研假设**: {rd.get('hypothesis')}\n"
                f"- **算法修改**: {rd.get('algorithm_changes')}\n"
                f"- **实验结果**: {rd.get('experiment_results')}\n"
                f"- **研究结论**: {rd.get('conclusion')}\n"
            )
            with st.container():
                st.markdown(
                    f"""
                    <div class="card-box">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong>{rd['round_id']} · {rd['timestamp']}</strong>
                            {badge_html(rd.get('status', 'in_progress'))}
                        </div>
                        <div style="color:#9CA3AF;font-size:0.82rem;margin:0.25rem 0;">
                            关联实验：<code>{rd.get('linked_experiment') or '无'}</code>
                        </div>
                        <p style="margin:0.3rem 0;"><strong>假设：</strong>{rd.get('hypothesis') or '—'}</p>
                        <p style="margin:0.3rem 0;"><strong>算法修改：</strong>{rd.get('algorithm_changes') or '—'}</p>
                        <p style="margin:0.3rem 0;"><strong>实验结果：</strong>{rd.get('experiment_results') or '—'}</p>
                        <p style="margin:0.3rem 0;"><strong>结论：</strong>{rd.get('conclusion') or '—'}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.download_button(
            "导出全部科研记录 (Markdown)",
            data="\n".join(md_lines),
            file_name=f"research_notes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
        )


# ---------- Tab 5: System Resources & Processes ----------
with tab_sys:
    @st.fragment(run_every=run_every_val)
    def render_system_live() -> None:
        sys_res = get_system_resources()
        experiments = list_experiments()
        tracked_pids = {int(e["pid"]) for e in experiments if e.get("pid")}

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("CPU 使用率", f"{sys_res['cpu_percent']}%", f"{sys_res['cpu_count_physical']}物理/{sys_res['cpu_count_logical']}逻辑核")
        s2.metric("系统负载 (1/5/15m)", " / ".join(map(str, sys_res["load_avg"])) if sys_res["load_avg"] else "N/A")
        s3.metric(
            "内存使用",
            f"{sys_res['memory_used_gb']} / {sys_res['memory_total_gb']} GB",
            f"{sys_res['memory_percent']}% (可用 {sys_res['memory_available_gb']} GB)",
        )
        s4.metric(
            "工作区磁盘占用",
            f"{sys_res['disk_percent']}%",
            f"剩余 {sys_res['disk_free_gb']} / {sys_res['disk_total_gb']} GB",
        )

        st.markdown("### 科研相关进程资源占用（Python / Streamlit / tmux / agy / 受控实验）")
        procs = list_research_processes(tracked_pids=tracked_pids)
        if procs:
            st.dataframe(pd.DataFrame(procs), width="stretch", hide_index=True)
        else:
            st.info("未检测到相关活动进程。")

    render_system_live()


# ---------- Tab 6: Multi-Agent Research Collaboration ----------
with tab_collab:
    @st.fragment(run_every=run_every_val)
    def render_collaboration_live() -> None:
        rs_state = load_research_system_state()
        if not rs_state["active"]:
            st.info(
                "当前 `research_system/data/` 尚无多 Agent 协同科研运行记录。"
                "可通过 `python -m research_system.cli run-cycle` 启动一轮科研循环。"
            )
            return

        latest_cycle = rs_state.get("latest_cycle") or {}
        tasks = rs_state.get("tasks") or []
        messages = rs_state.get("messages") or []
        artifacts = rs_state.get("artifacts") or []
        human_reqs = rs_state.get("human_requests") or []
        pending_reqs = rs_state.get("pending_human_requests") or []
        reviewer_audit = rs_state.get("latest_reviewer_audit")
        analysis_report = rs_state.get("latest_analysis_report")
        lit_survey = rs_state.get("latest_literature_survey")

        cycle_id = str(latest_cycle.get("cycle_id") or "N/A")
        cycle_status = str(latest_cycle.get("status") or "unknown")
        current_stage = str(latest_cycle.get("current_stage") or "N/A")
        completed_stages = list(latest_cycle.get("completed_stages") or [])

        st.markdown(
            f"### 1. 科研工作流状态 (`{cycle_id}`) &nbsp; {badge_html(cycle_status)}",
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("当前阶段", current_stage, f"已完成 {len(completed_stages)}/8 阶段")
        m2.metric("调度模式", str(latest_cycle.get("mode") or "N/A"), f"agy 调用 {latest_cycle.get('agy_calls', 0)}")
        m3.metric("任务队列", f"{sum(1 for t in tasks if t.get('status') == 'completed')}/{len(tasks)}", "已完成/总任务")
        m4.metric("受控实验数", str(latest_cycle.get("exp_runs", len(rs_state.get("experiments_index") or []))), f"修订 {latest_cycle.get('revisions_used', 0)} 次")
        m5.metric("已用时长", f"{float(latest_cycle.get('elapsed_seconds', 0.0)):.2f}s", f"状态转移 {latest_cycle.get('stage_transitions', 0)}")

        stage_sequence = [
            "S1_PI_PLAN",
            "S2_LITERATURE",
            "S3_THEORY",
            "S4_IMPLEMENTATION",
            "S5_EXPERIMENT",
            "S6_ANALYSIS",
            "S7_REVIEWER",
            "S8_PI_SYNTHESIS",
        ]
        stage_cols = st.columns(len(stage_sequence))
        for idx, stg in enumerate(stage_sequence):
            with stage_cols[idx]:
                if stg in completed_stages:
                    st.success(f"✅ {stg}")
                elif stg == current_stage and cycle_status in ("running", "waiting_human"):
                    st.warning(f"⏳ {stg}")
                else:
                    st.info(f"⬜ {stg}")

        # 2. Human Intervention Status & Controls
        st.markdown("### 2. 人工干预门控状态")
        if pending_reqs:
            for req in pending_reqs:
                req_cid = str(req.get("cycle_id") or cycle_id)
                st.warning(
                    f"⚠️ 待处理人工干预请求 | Cycle: `{req_cid}` | 阶段: `{req.get('stage', 'N/A')}` | 原因: {req.get('reason', '')}"
                )
                with st.form(f"human_intervene_form_{req_cid}"):
                    options = req.get("options") or ["approve", "retry_stage", "abort"]
                    c_dec, c_note = st.columns([1, 2])
                    decision = c_dec.selectbox("干预决策", options=options, key=f"hr_dec_{req_cid}")
                    note = c_note.text_input("审批备注", value="Reviewed via research_monitor", key=f"hr_note_{req_cid}")
                    if st.form_submit_button("提交人工干预决策", type="primary"):
                        cmd = [
                            str(VENV_PYTHON),
                            "-m",
                            "research_system.cli",
                            "intervene",
                            "--cycle-id",
                            req_cid,
                            "--decision",
                            str(decision),
                            "--note",
                            note,
                        ]
                        proc = subprocess.run(
                            cmd,
                            cwd=str(WORKSPACE_ROOT),
                            capture_output=True,
                            text=True,
                            timeout=20,
                            check=False,
                        )
                        if proc.returncode == 0:
                            st.success(f"已提交干预决策 `{decision}`")
                            st.rerun()
                        else:
                            st.error(proc.stderr or proc.stdout or "干预提交失败")
        else:
            st.success(f"无待处理人工干预请求（历史记录 {len(human_reqs)} 条）")

        # 3. Task Queue & Inter-Agent Message Log
        st.markdown("### 3. 统一任务队列与 Agent 消息流")
        tq_col, msg_col = st.columns(2)
        with tq_col:
            st.caption(f"任务队列 (`task_queue.json`, 共 {len(tasks)} 条)")
            if tasks:
                task_rows = [
                    {
                        "Task ID": t.get("task_id", ""),
                        "Role": t.get("role", ""),
                        "Stage": t.get("stage", ""),
                        "Status": t.get("status", ""),
                        "Attempt": t.get("attempt", 0),
                        "Backend": t.get("dispatch_backend", ""),
                        "Conv ID": (t.get("agy_conversation_id") or "-")[:16],
                        "Updated": t.get("updated_at", ""),
                    }
                    for t in tasks
                ]
                st.dataframe(pd.DataFrame(task_rows), width="stretch", hide_index=True)
            else:
                st.info("暂无任务记录。")

        with msg_col:
            st.caption(f"Agent 间消息记录 (`messages.jsonl`, 最近 {min(len(messages), 50)} 条)")
            if messages:
                msg_rows = [
                    {
                        "Time": m.get("timestamp", ""),
                        "From -> To": f"{m.get('from_role', '')} -> {m.get('to_role', '')}",
                        "Type": m.get("msg_type", ""),
                        "Task": m.get("task_id", ""),
                        "Summary": str(m.get("summary", ""))[:100],
                    }
                    for m in reversed(messages[-50:])
                ]
                st.dataframe(pd.DataFrame(msg_rows), width="stretch", hide_index=True)
            else:
                st.info("暂无消息记录。")

        # 4. Artifact Archive, Citations & Reviewer Audit
        st.markdown("### 4. 成果档案、文献溯源与 Reviewer 独立评审")
        rev_col, art_col = st.columns(2)
        with rev_col:
            if reviewer_audit:
                verdict = str(reviewer_audit.get("verdict") or "UNKNOWN")
                passed_cnt = reviewer_audit.get("passed_count", 0)
                total_cnt = reviewer_audit.get("total_checks", 0)
                if verdict == "APPROVE":
                    st.success(f"Reviewer 审查结论: **{verdict}** ({passed_cnt}/{total_cnt} 项通过)")
                elif verdict == "REVISE":
                    st.warning(f"Reviewer 审查结论: **{verdict}** ({passed_cnt}/{total_cnt} 项通过)")
                else:
                    st.error(f"Reviewer 审查结论: **{verdict}** ({passed_cnt}/{total_cnt} 项通过)")

                checks = reviewer_audit.get("checks") or []
                if checks:
                    chk_rows = [
                        {
                            "Check": c.get("name", c.get("check_id", "")),
                            "Pass": "✅" if c.get("passed") else "❌",
                            "Detail": "; ".join(c.get("details") or [])[:120],
                        }
                        for c in checks
                    ]
                    st.dataframe(pd.DataFrame(chk_rows), width="stretch", hide_index=True)
            else:
                st.info("尚无 Reviewer 独立评审报告。")

        with art_col:
            st.caption(f"成果档案清单 (`artifacts_manifest.json`, 共 {len(artifacts)} 项)")
            if artifacts:
                art_rows = [
                    {
                        "Kind": a.get("kind", ""),
                        "Role": a.get("producer_role", ""),
                        "File": Path(str(a.get("path", ""))).name,
                        "SHA256": str(a.get("sha256", ""))[:12],
                        "Bytes": a.get("size_bytes", 0),
                    }
                    for a in artifacts
                ]
                st.dataframe(pd.DataFrame(art_rows), width="stretch", hide_index=True)
            else:
                st.info("暂无归档成果。")

        if lit_survey and isinstance(lit_survey.get("citations"), list):
            with st.expander(f"📚 文献/资料溯源清单（共 {len(lit_survey['citations'])} 条 · {lit_survey.get('web_search_status', '')}）", expanded=False):
                cit_rows = [
                    {
                        "ID": c.get("citation_id", ""),
                        "Type": c.get("source_type", ""),
                        "Title": c.get("title", ""),
                        "Location": c.get("path") or c.get("url") or "",
                        "Hash": str(c.get("sha256") or c.get("metadata_hash") or "")[:16],
                    }
                    for c in lit_survey["citations"]
                ]
                st.dataframe(pd.DataFrame(cit_rows), width="stretch", hide_index=True)

        if analysis_report and isinstance(analysis_report.get("summary_table"), list):
            with st.expander("📊 统计分析汇总与收敛对比", expanded=False):
                st.dataframe(pd.DataFrame(analysis_report["summary_table"]), width="stretch", hide_index=True)
                if analysis_report.get("pairwise_tests"):
                    pw_rows = [
                        {
                            "Problem": p.get("problem", ""),
                            "Comparison": f"{p.get('algorithm_a')} vs {p.get('algorithm_b')}",
                            "Mean A": f"{p.get('mean_a', 0):.6g}",
                            "Mean B": f"{p.get('mean_b', 0):.6g}",
                            "Welch p": f"{(p.get('welch_t') or {}).get('p_value', 1.0):.6g}",
                            "MWU p": f"{(p.get('mann_whitney_u') or {}).get('p_value', 1.0):.6g}",
                        }
                        for p in analysis_report["pairwise_tests"]
                    ]
                    st.dataframe(pd.DataFrame(pw_rows), width="stretch", hide_index=True)

    render_collaboration_live()


# ---------- Tab 7: Hybrid Master + tmux Multi-Agent Command Center ----------
with tab_hybrid:
    def _run_hybrid_cli(args: List[str], timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
        cmd = [str(VENV_PYTHON), "-m", "research_system.hybrid_cli"] + args
        return subprocess.run(
            cmd,
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    st.markdown("### 1. 自然语言科研任务下发（Master Agent 调度入口）")
    with st.form("hybrid_nl_dispatch_form", clear_on_submit=False):
        nl_prompt = st.text_area(
            "输入自然语言科研任务（由 Master 自动拆解为可并行 DAG 任务并下发至独立 tmux Antigravity Workers）",
            placeholder="例如：对比分析 5D Sphere 与 Rastrigin 上 RandomSearch、GaussianHillClimb 和 1/5th-rule (1+1)-ES 的实验结果，核查文献溯源并给出下一轮改进建议。",
            height=90,
        )
        fc1, fc2, fc3, fc4 = st.columns([1.2, 1.2, 1.2, 1.4])
        req_approval = fc1.checkbox("需要人工审批后执行", value=False)
        auto_start_w = fc2.checkbox("自动拉起 tmux Workers", value=True)
        fast_dag = fc3.checkbox("快速 3 任务并行模板（省 1 次规划调用）", value=False)
        dispatch_btn = fc4.form_submit_button("🚀 下发任务给 Master", type="primary", width="stretch")
        if dispatch_btn:
            if not nl_prompt.strip():
                st.error("请输入自然语言科研任务内容。")
            else:
                cli_args = ["dispatch", nl_prompt.strip()]
                if req_approval:
                    cli_args.append("--require-approval")
                if auto_start_w:
                    cli_args.append("--auto-start-workers")
                if fast_dag:
                    cli_args.append("--no-llm-planner")
                with st.spinner("Master 正在拆解任务并写入 SQLite 队列..."):
                    proc = _run_hybrid_cli(cli_args, timeout=110.0)
                if proc.returncode == 0:
                    st.success("已成功下发自然语言任务到 SQLite 混合调度队列！")
                    st.rerun()
                else:
                    st.error(proc.stderr or proc.stdout or "下发失败")

    st.markdown("### 2. 动态 tmux Worker 池控制（初始上限：最多 2 个 Worker）")
    wc1, wc2, wc3, wc4, wc5 = st.columns(5)
    if wc1.button("▶️ 启动 2 个独立 Worker", width="stretch"):
        proc = _run_hybrid_cli(["start-workers", "--count", "2"], timeout=25.0)
        if proc.returncode == 0:
            st.success("已启动 tmux Worker 窗口（最多 2 个）")
            st.rerun()
        else:
            st.error(proc.stderr or proc.stdout)
    if wc2.button("➕ 启动 Worker 1", width="stretch"):
        proc = _run_hybrid_cli(["spawn-worker", "--worker-id", "worker_1", "--role-affinity", "literature"], timeout=20.0)
        if proc.returncode == 0:
            st.success("Worker 1 已就绪")
            st.rerun()
        else:
            st.error(proc.stderr or proc.stdout)
    if wc3.button("➕ 启动 Worker 2", width="stretch"):
        proc = _run_hybrid_cli(["spawn-worker", "--worker-id", "worker_2", "--role-affinity", "analysis"], timeout=20.0)
        if proc.returncode == 0:
            st.success("Worker 2 已就绪")
            st.rerun()
        else:
            st.error(proc.stderr or proc.stdout)
    if wc4.button("🔄 断点恢复 / 同步状态", width="stretch"):
        proc = _run_hybrid_cli(["recover"], timeout=15.0)
        if proc.returncode == 0:
            st.success("已执行断点恢复与孤儿任务检查")
            st.rerun()
        else:
            st.error(proc.stderr or proc.stdout)
    if wc5.button("🛑 关闭全部 Workers", width="stretch"):
        proc = _run_hybrid_cli(["stop-all"], timeout=20.0)
        if proc.returncode == 0:
            st.warning("已关闭全部受管 tmux Worker 窗口")
            st.rerun()
        else:
            st.error(proc.stderr or proc.stdout)

    @st.fragment(run_every=run_every_val)
    def render_hybrid_live() -> None:
        hstate = load_hybrid_orchestrator_state()
        agy_live = get_antigravity_status()
        workers = hstate.get("workers") or []
        missions = hstate.get("missions") or []
        all_tasks = hstate.get("tasks") or []
        all_msgs = hstate.get("messages") or []
        file_locks = hstate.get("file_locks") or []
        pending_approvals = hstate.get("pending_approvals") or []
        agy_hybrid_ver = hstate.get("agy_hybrid_verification")

        active_workers = [w for w in workers if w.get("status") not in ("stopped",)]
        latest_m = hstate.get("latest_mission")

        # KPI Strip
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("在线 tmux Workers", f"{len(active_workers)} / 2", f"总登记 {len(workers)}")
        k2.metric("历史/当前 Mission", str(len(missions)), str((latest_m or {}).get("status", "idle")))
        if latest_m:
            calls_used = max(int(latest_m.get("agy_invocations", 0)), int(latest_m.get("model_turns", 0)))
            k3.metric(
                "模型调用 / 轮次",
                f"{latest_m.get('agy_invocations', 0)} 次 / {latest_m.get('model_turns', 0)} 轮",
                f"预算上限 {latest_m.get('max_model_calls', 20)}（计入 {calls_used}）",
            )
            k4.metric(
                "已报告 Tokens",
                f"{int(latest_m.get('total_tokens', 0)):,}",
                f"in {int(latest_m.get('input_tokens', 0)):,} / out {int(latest_m.get('output_tokens', 0)):,}",
            )
        else:
            k3.metric("模型调用 / 轮次", "0 / 20", "初始保守上限")
            k4.metric("已报告 Tokens", "0", "等待真实调用")
        k5.metric("活跃文件锁", str(len(file_locks)), f"待审批 {len(pending_approvals)}")

        # Section 3: Master + Workers Real-Time Status & tmux Sessions
        st.markdown("### 3. Master 与独立 Worker 实时状态 & tmux 窗口映射")
        st.code("tmux attach -t ai_research_workers", language="bash")
        if not workers:
            st.info("尚未启动任何受管 tmux Worker。点击上方“启动 2 个独立 Worker”或在主终端运行 `./scripts/start.sh`。")
        else:
            w_cols = st.columns(max(1, min(3, len(workers))))
            for idx, w in enumerate(workers):
                with w_cols[idx % len(w_cols)]:
                    wid = str(w.get("worker_id", ""))
                    wstatus = str(w.get("status", "unknown"))
                    tmux_tgt = str(w.get("tmux_target") or f"{w.get('tmux_session', '')}:{w.get('tmux_window', '')}")
                    st.markdown(
                        f"""
                        <div class="card-box">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                                <strong>{w.get('name', wid)}</strong>
                                {badge_html(wstatus)}
                            </div>
                            <div style="font-size:0.82rem;color:#9CA3AF;margin:0.35rem 0;">
                                ID: <code>{wid}</code> · 角色倾向: <code>{w.get('role_affinity', 'general')}</code><br/>
                                tmux 窗口: <code>{tmux_tgt}</code> · PID: <code>{w.get('pid') or '-'}</code><br/>
                                心跳: {w.get('heartbeat_at') or 'N/A'}
                            </div>
                            <div><strong>当前任务：</strong><code>{w.get('current_task_id') or '空闲等待中'}</code></div>
                            <div style="font-size:0.80rem;color:#93C5FD;margin-top:0.2rem;">
                                会话 ID: <code>{(w.get('agy_conversation_id') or '-')[:24]}</code>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if wstatus != "stopped":
                        if st.button(f"停止 {wid}", key=f"stop_w_{wid}", width="stretch"):
                            _run_hybrid_cli(["stop-worker", "--worker-id", wid], timeout=15.0)
                            st.rerun()

        # Section 4: Quota & Budget Panel
        st.markdown("### 4. 模型调用统计与 Antigravity 账户实时额度")
        q_col1, q_col2 = st.columns([1.2, 1.3])
        with q_col1:
            quota_src = agy_live.get("quota") or {}
            if (not quota_src.get("available")) and hstate.get("quota_snapshot"):
                quota_src = (hstate["quota_snapshot"] or {}).get("payload") or {}
            if quota_src.get("available") and quota_src.get("groups"):
                for grp in quota_src["groups"]:
                    st.markdown(f"**{grp.get('name', '')}**")
                    for b in grp.get("buckets") or []:
                        frac = float(b.get("remaining_fraction", 0.0))
                        pct = max(0.0, min(100.0, frac * 100.0))
                        reset_t = b.get("reset_time") or ""
                        st.progress(
                            min(1.0, max(0.0, frac)),
                            text=f"{b.get('name', '')}: {pct:.1f}% 剩余" + (f" (重置: {reset_t})" if reset_t else ""),
                        )
            else:
                st.info(f"实时额度暂不可用：{quota_src.get('reason', '请通过主终端运行 hybrid_cli quota 刷新')}")
        with q_col2:
            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.markdown("**预算限制与统计口径说明（透明不虚构）：**")
            st.markdown(
                "- 初始安全上限：最多 **2 个 Worker**、最多 **1 轮科研循环**、最长 **15 分钟 (900s)**、最多 **20 次模型调用**。\n"
                "- **已可靠获取**：每次 headless `agy -p --output-format stream-json` 返回真实的 `num_turns` 与 `usage`（input/output/thinking/cache_read/total tokens），且 `agy usage --json` 返回官方 5 小时与每周剩余额度百分比。\n"
                "- **替代预算约束**：若 Worker 内部触发嵌套原生子 Agent（`invoke_subagent`），子 Agent 内部轮次可能不完全汇总至父进程 `num_turns`，系统统一以 `max(agy_invocations, model_turns) <= 20` 与 900s 墙钟超时作为硬熔断阈值。"
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # Section 5: Mission Controls (Approve, Pause, Resume, Cancel)
        st.markdown("### 5. 人工审批、暂停、恢复与取消控制")
        if not missions:
            st.info("暂无混合多 Agent Mission 记录。请在上方输入自然语言任务下发。")
        else:
            m_labels = [
                f"{m['mission_id']} [{m['status']}] — {m['natural_language'][:55]}"
                for m in missions
            ]
            sel_idx = st.selectbox(
                "选择要查看/控制的 Mission",
                options=list(range(len(missions))),
                format_func=lambda i: m_labels[i],
                key="hybrid_mission_select",
            )
            sel_m = missions[sel_idx]
            sel_mid = str(sel_m["mission_id"])
            sel_status = str(sel_m["status"])

            st.markdown(
                f"**Mission:** `{sel_mid}` &nbsp; {badge_html(sel_status)} &nbsp; "
                f"Master Conv: `{(sel_m.get('master_conversation_id') or '-')[:24]}`",
                unsafe_allow_html=True,
            )
            st.caption(f"自然语言目标：{sel_m.get('natural_language', '')}")
            if sel_m.get("error"):
                st.error(f"错误信息：{sel_m['error']}")

            b1, b2, b3, b4, b5, b6 = st.columns(6)
            if b1.button("✅ 审批通过", key=f"appr_{sel_mid}", disabled=(sel_status != "pending_approval"), width="stretch"):
                _run_hybrid_cli(["approve", "--mission-id", sel_mid, "--note", "Approved via localhost:8501"], timeout=15.0)
                st.rerun()
            if b2.button("❌ 审批驳回", key=f"rej_{sel_mid}", disabled=(sel_status != "pending_approval"), width="stretch"):
                _run_hybrid_cli(["reject", "--mission-id", sel_mid, "--note", "Rejected via localhost:8501"], timeout=15.0)
                st.rerun()
            if b3.button("⏸️ 暂停", key=f"pause_{sel_mid}", disabled=(sel_status != "running"), width="stretch"):
                _run_hybrid_cli(["pause", "--mission-id", sel_mid], timeout=15.0)
                st.rerun()
            if b4.button("▶️ 恢复", key=f"resume_{sel_mid}", disabled=(sel_status != "paused"), width="stretch"):
                _run_hybrid_cli(["resume", "--mission-id", sel_mid], timeout=15.0)
                st.rerun()
            if b5.button("🛑 取消", key=f"cancel_{sel_mid}", disabled=(sel_status in ("completed", "failed", "cancelled")), width="stretch"):
                _run_hybrid_cli(["cancel", "--mission-id", sel_mid, "--note", "Cancelled via localhost:8501"], timeout=15.0)
                st.rerun()
            if b6.button("📄 生成汇总报告", key=f"synth_{sel_mid}", width="stretch"):
                _run_hybrid_cli(["synthesize", "--mission-id", sel_mid], timeout=20.0)
                st.rerun()

            # Section 6: Task Dependency Graph (DAG) & File Locks
            st.markdown("### 6. 任务依赖关系（DAG）与文件锁防冲突")
            m_tasks = [t for t in all_tasks if t.get("mission_id") == sel_mid]
            if m_tasks:
                dag_rows = []
                edge_lines = []
                for t in m_tasks:
                    deps = t.get("dependencies") or []
                    short_tid = str(t["task_id"]).replace(f"{sel_mid}__", "")
                    short_deps = [str(d).replace(f"{sel_mid}__", "") for d in deps]
                    if short_deps:
                        for sd in short_deps:
                            edge_lines.append(f"  {sd}  -->  {short_tid}  [{t['status']} @ {t.get('worker_id') or 'unassigned'}]")
                    else:
                        edge_lines.append(f"  (ROOT)  -->  {short_tid}  [{t['status']} @ {t.get('worker_id') or 'unassigned'}]")
                    dag_rows.append(
                        {
                            "Task": short_tid,
                            "Role": t.get("role", ""),
                            "Skill": t.get("skill", ""),
                            "Status": t.get("status", ""),
                            "Dependencies": ", ".join(short_deps) if short_deps else "(root / parallel)",
                            "Worker": t.get("worker_id") or "-",
                            "tmux": t.get("tmux_target") or "-",
                            "Conv ID": (t.get("agy_conversation_id") or "-")[:18],
                            "Turns": t.get("num_turns", 0),
                            "Tokens": t.get("total_tokens", 0),
                            "Target Files": ", ".join(Path(p).name for p in (t.get("target_files") or [])) or "(read-only)",
                        }
                    )
                st.dataframe(pd.DataFrame(dag_rows), width="stretch", hide_index=True)
                with st.expander("🔀 依赖关系拓扑图", expanded=True):
                    st.code("\n".join(edge_lines), language="text")
            if file_locks:
                st.caption("当前活跃文件锁（防止并发修改同一文件）：")
                st.dataframe(pd.DataFrame(file_locks), width="stretch", hide_index=True)

            # Section 7: Live Worker Terminal Output & Inter-Agent Messages
            st.markdown("### 7. 实时 Worker 终端输出 & Agent 间通信记录")
            out_col, comm_col = st.columns(2)
            with out_col:
                st.caption("Worker 实时终端输出（`tmux capture-pane` / 日志回退）")
                if workers:
                    w_ids = [str(w["worker_id"]) for w in workers]
                    sel_w = st.selectbox("选择 Worker 终端", options=w_ids, key="hybrid_term_worker_sel")
                    w_rec = next((w for w in workers if str(w["worker_id"]) == sel_w), None)
                    term_text = ""
                    if w_rec:
                        tgt = str(w_rec.get("tmux_target") or "")
                        cap = capture_pane(tgt, lines=80) if tgt else {"ok": False, "output": ""}
                        if cap.get("ok") and cap.get("output"):
                            term_text = cap["output"]
                        else:
                            lp = Path(str(w_rec.get("log_path", "")))
                            if lp.is_file():
                                term_text = "\n".join(lp.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
                    st.code(term_text or "(暂无终端输出)", language="text")
                else:
                    st.info("暂无 Worker 终端输出。")

            with comm_col:
                m_msgs = [msg for msg in all_msgs if msg.get("mission_id") == sel_mid]
                st.caption(f"Agent 间通信记录（共 {len(m_msgs)} 条）")
                if m_msgs:
                    msg_df = pd.DataFrame(
                        [
                            {
                                "Time": m.get("created_at", ""),
                                "From -> To": f"{m.get('from_agent', '')} -> {m.get('to_agent', '')}",
                                "Type": m.get("msg_type", ""),
                                "Task": str(m.get("task_id", "")).replace(f"{sel_mid}__", ""),
                                "Conv ID": (m.get("agy_conversation_id") or "-")[:14],
                                "Summary": str(m.get("summary", ""))[:120],
                            }
                            for m in reversed(m_msgs[-60:])
                        ]
                    )
                    st.dataframe(msg_df, width="stretch", hide_index=True)
                else:
                    st.info("该 Mission 暂无通信记录。")

            # Section 8: Research Outcomes & History
            st.markdown("### 8. 科研成果汇总与历史记录")
            synth_path_str = str(sel_m.get("synthesis_path") or "")
            if synth_path_str and Path(synth_path_str).is_file():
                with st.expander(f"📘 查看 Mission 综合报告 (`{Path(synth_path_str).name}`)", expanded=True):
                    st.markdown(Path(synth_path_str).read_text(encoding="utf-8", errors="replace"))

        if agy_hybrid_ver and agy_hybrid_ver.get("active"):
            v_cycle = agy_hybrid_ver.get("latest_cycle") or {}
            v_audit = agy_hybrid_ver.get("latest_reviewer_audit") or {}
            v_tasks = agy_hybrid_ver.get("tasks") or []
            with st.expander(
                f"✅ 真实 `agy-hybrid` 7 角色完整科研周期验证记录 (`{v_cycle.get('cycle_id', '')}` · Reviewer: {v_audit.get('verdict', 'N/A')})",
                expanded=False,
            ):
                st.markdown(
                    f"- 状态: `{v_cycle.get('status')}` | 模式: `{v_cycle.get('mode')}` | "
                    f"阶段: `{len(v_cycle.get('completed_stages') or [])}/8` | "
                    f"实验数: `{v_cycle.get('exp_runs')}` | agy 调用: `{v_cycle.get('agy_calls')}` | "
                    f"耗时: `{v_cycle.get('elapsed_seconds')}s`"
                )
                if v_tasks:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Stage": t.get("stage"),
                                    "Role": t.get("role"),
                                    "Status": t.get("status"),
                                    "Backend": t.get("dispatch_backend"),
                                    "Conversation ID": t.get("agy_conversation_id"),
                                }
                                for t in v_tasks
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )

    render_hybrid_live()
