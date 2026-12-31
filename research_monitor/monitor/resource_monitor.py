"""Real-time CPU, memory, workspace disk, and process telemetry via psutil."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
import psutil

from .config import WORKSPACE_ROOT


def get_system_resources() -> Dict[str, Any]:
    """Return real local CPU, memory, and workspace disk utilization."""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    cpu_count_logical = psutil.cpu_count(logical=True) or 1
    cpu_count_physical = psutil.cpu_count(logical=False) or cpu_count_logical
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(WORKSPACE_ROOT))
    try:
        load_avg = psutil.getloadavg()
    except (AttributeError, OSError):
        load_avg = None

    return {
        "cpu_percent": round(cpu_percent, 1),
        "cpu_count_logical": cpu_count_logical,
        "cpu_count_physical": cpu_count_physical,
        "load_avg": [round(x, 2) for x in load_avg] if load_avg else None,
        "memory_percent": round(vm.percent, 1),
        "memory_used_gb": round(vm.used / (1024 ** 3), 2),
        "memory_total_gb": round(vm.total / (1024 ** 3), 2),
        "memory_available_gb": round(vm.available / (1024 ** 3), 2),
        "disk_percent": round(disk.percent, 1),
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "disk_total_gb": round(disk.total / (1024 ** 3), 2),
    }


def list_research_processes(tracked_pids: Optional[Set[int]] = None) -> List[Dict[str, Any]]:
    """List processes relevant to AI research (tracked PIDs, python, streamlit, tmux, agy)."""
    tracked = tracked_pids or set()
    keywords = ("python", "streamlit", "tmux", "agy", "antigravity")
    rows: List[Dict[str, Any]] = []

    for proc in psutil.process_iter(
        attrs=["pid", "name", "status", "cpu_percent", "memory_info", "cmdline"]
    ):
        try:
            info = proc.info
            pid = int(info["pid"])
            name = (info.get("name") or "").lower()
            cmdline_list = info.get("cmdline") or []
            cmdline = " ".join(cmdline_list)
            cmdline_lower = cmdline.lower()

            is_tracked = pid in tracked
            is_workspace = str(WORKSPACE_ROOT).lower() in cmdline_lower
            is_relevant = any(k in name or k in cmdline_lower for k in keywords)
            if not (is_tracked or is_workspace or is_relevant):
                continue

            mem_info = info.get("memory_info")
            mem_mb = round(mem_info.rss / (1024 ** 2), 1) if mem_info else 0.0
            rows.append(
                {
                    "pid": pid,
                    "tracked": is_tracked,
                    "workspace": is_workspace,
                    "name": info.get("name") or "",
                    "status": info.get("status") or "",
                    "cpu_percent": round(float(info.get("cpu_percent") or 0.0), 1),
                    "memory_mb": mem_mb,
                    "command": cmdline[:140] if cmdline else (info.get("name") or ""),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    rows.sort(key=lambda r: (not r["tracked"], not r["workspace"], -r["memory_mb"]))
    return rows[:40]
