"""Multi-session and multi-pane tmux discovery and output capture."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from .config import WORKSPACE_TMUX_SOCKET


def _tmux_base_cmd(socket_path: Optional[Path] = None) -> List[str]:
    tmux_bin = shutil.which("tmux") or "tmux"
    if socket_path is not None:
        return [tmux_bin, "-S", str(socket_path)]
    return [tmux_bin]


def _run_tmux(args: List[str], socket_path: Optional[Path] = None, timeout: float = 2.5) -> Dict[str, Any]:
    cmd = _tmux_base_cmd(socket_path) + args
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": "tmux 未安装"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -2, "stdout": "", "stderr": "tmux 命令超时"}
    except Exception as exc:
        return {"ok": False, "returncode": -3, "stdout": "", "stderr": str(exc)}


def list_tmux_targets(include_workspace_socket: bool = True) -> Dict[str, Any]:
    """List tmux sessions and panes from default server and optional workspace socket."""
    tmux_bin = shutil.which("tmux")
    if not tmux_bin:
        return {
            "installed": False,
            "sessions": [],
            "panes": [],
            "errors": ["系统未安装 tmux"],
        }

    sources: List[tuple[str, Optional[Path]]] = [("default", None)]
    if include_workspace_socket and WORKSPACE_TMUX_SOCKET.exists():
        sources.append(("workspace", WORKSPACE_TMUX_SOCKET))

    all_sessions: List[Dict[str, Any]] = []
    all_panes: List[Dict[str, Any]] = []
    errors: List[str] = []

    sess_fmt = "#{session_name}\t#{session_windows}\t#{session_attached}\t#{session_created}"
    pane_fmt = (
        "#{session_name}\t#{window_index}\t#{window_name}\t#{pane_index}\t"
        "#{pane_id}\t#{pane_pid}\t#{pane_current_command}\t#{pane_current_path}\t#{pane_dead}"
    )

    for source_name, sock in sources:
        s_res = _run_tmux(["list-sessions", "-F", sess_fmt], socket_path=sock)
        if not s_res["ok"]:
            err = s_res["stderr"]
            if "no server running" not in err.lower() and "no such file" not in err.lower():
                errors.append(f"[{source_name}] {err}")
            continue

        for line in s_res["stdout"].splitlines():
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            all_sessions.append(
                {
                    "source": source_name,
                    "socket": str(sock) if sock else "",
                    "session_name": parts[0],
                    "windows": int(parts[1]) if parts[1].isdigit() else 0,
                    "attached": parts[2] == "1",
                    "created": parts[3],
                }
            )

        p_res = _run_tmux(["list-panes", "-a", "-F", pane_fmt], socket_path=sock)
        if p_res["ok"]:
            for line in p_res["stdout"].splitlines():
                parts = line.split("\t")
                if len(parts) < 9:
                    continue
                all_panes.append(
                    {
                        "source": source_name,
                        "socket": str(sock) if sock else "",
                        "session_name": parts[0],
                        "window_index": parts[1],
                        "window_name": parts[2],
                        "pane_index": parts[3],
                        "pane_id": parts[4],
                        "target": f"{parts[0]}:{parts[1]}.{parts[3]}",
                        "pane_pid": int(parts[5]) if parts[5].isdigit() else None,
                        "current_command": parts[6],
                        "current_path": parts[7],
                        "dead": parts[8] == "1",
                    }
                )

    return {
        "installed": True,
        "sessions": all_sessions,
        "panes": all_panes,
        "errors": errors,
    }


def capture_pane(
    target: str,
    lines: int = 120,
    socket_str: str = "",
) -> Dict[str, Any]:
    """Capture recent output lines from a tmux pane."""
    sock = Path(socket_str) if socket_str else None
    res = _run_tmux(
        ["capture-pane", "-p", "-J", "-t", target, "-S", f"-{max(20, int(lines))}"],
        socket_path=sock,
    )
    return {
        "ok": res["ok"],
        "output": res["stdout"] if res["ok"] else "",
        "error": res["stderr"] if not res["ok"] else "",
    }
