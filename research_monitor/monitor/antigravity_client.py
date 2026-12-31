"""Official Antigravity CLI and ConversationService integration.

Reads only real data exposed by official Antigravity interfaces:
- ConversationService Connect HTTP+JSON (when ANTIGRAVITY_LS_ADDRESS and
  ANTIGRAVITY_CSRF_TOKEN are present in the environment)
- `agy server status` and `agy conversations list` CLI commands

Unavailable fields (such as per-turn Token counts or internal subtask lists)
are never fabricated.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request


def _run_cmd(args: List[str], timeout: float = 3.0) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": "Command not found"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -2, "stdout": "", "stderr": "Command timed out"}
    except Exception as exc:
        return {"ok": False, "returncode": -3, "stdout": "", "stderr": str(exc)}


def query_conversation_service(page_size: int = 20) -> Dict[str, Any]:
    """Query local Antigravity ConversationService via official Connect HTTP+JSON."""
    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not ls_addr or not csrf:
        return {
            "available": False,
            "reason": "当前监控进程未继承 ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN 环境变量（独立启动时属正常现象）",
            "conversations": [],
        }

    url = f"http://{ls_addr}/product.v1.ConversationService/ListConversations"
    payload = json.dumps({"pageSize": page_size, "includeArchived": False}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            convs = []
            for item in data.get("conversations", []):
                state = item.get("state", {}) or {}
                ann = item.get("annotations", {}) or {}
                meta = item.get("metadata", {}) or {}
                convs.append(
                    {
                        "id": item.get("id", ""),
                        "title": ann.get("title") or state.get("summary") or "(未命名会话)",
                        "run_state": state.get("runState", "UNKNOWN"),
                        "update_time": state.get("updateTime", ""),
                        "create_time": meta.get("createTime", ""),
                        "tags": ann.get("tags") or meta.get("tags") or [],
                        "token_usage": "官方接口未暴露",
                    }
                )
            return {
                "available": True,
                "reason": "已连接本地 ConversationService",
                "conversations": convs,
            }
    except urllib.error.URLError as exc:
        return {
            "available": False,
            "reason": f"无法连接 ConversationService ({ls_addr}): {exc.reason}",
            "conversations": [],
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"查询 ConversationService 失败: {exc}",
            "conversations": [],
        }


def query_agy_usage_quota(agy_bin: Optional[str] = None, timeout: float = 5.0) -> Dict[str, Any]:
    """Query live Antigravity account quota via `agy usage --json` without fabrication."""
    resolved = agy_bin or shutil.which("agy")
    if not resolved:
        return {
            "available": False,
            "reason": "未检测到 agy 命令",
            "groups": [],
            "raw_response": "",
        }
    res = _run_cmd([resolved, "usage", "--json"], timeout=timeout)
    if not res["ok"]:
        return {
            "available": False,
            "reason": res["stderr"] or res["stdout"] or f"agy usage 返回码 {res['returncode']}",
            "groups": [],
            "raw_response": res["stdout"],
        }
    try:
        data = json.loads(res["stdout"])
        cmd_data = (data.get("command") or {}).get("data") or {}
        groups = cmd_data.get("groups") if isinstance(cmd_data.get("groups"), list) else []
        return {
            "available": True,
            "reason": "已通过 agy usage --json 读取实时额度",
            "description": str(cmd_data.get("description", "")),
            "groups": groups,
            "raw_response": str(data.get("response", "")),
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"解析 agy usage 输出失败: {exc}",
            "groups": [],
            "raw_response": res["stdout"],
        }


def get_antigravity_status() -> Dict[str, Any]:
    """Collect real status from Antigravity CLI, quota usage, and ConversationService."""
    agy_bin = shutil.which("agy")
    result: Dict[str, Any] = {
        "cli_installed": bool(agy_bin),
        "cli_path": agy_bin or "",
        "server_status": None,
        "cli_conversations_raw": "",
        "cli_conversations_error": "",
        "service": query_conversation_service(),
        "quota": {
            "available": False,
            "reason": "未检测到 agy 命令",
            "groups": [],
            "raw_response": "",
        },
        "capabilities_note": (
            "官方接口提供会话列表、运行状态(IDLE/RUNNING/CANCELLING)、账户周期剩余额度(agy usage --json)；"
            "单次 headless 调用的 turns 与 token 由 stream-json 真实记录，嵌套子 Agent 内部调用以 SQLite 调度记录与官方额度为准。"
        ),
    }

    if not agy_bin:
        result["server_status"] = {"ok": False, "stdout": "", "stderr": "未检测到 agy 命令"}
        return result

    server_res = _run_cmd([agy_bin, "server", "status"], timeout=2.5)
    result["server_status"] = server_res

    conv_res = _run_cmd([agy_bin, "conversations", "list"], timeout=3.0)
    if conv_res["ok"]:
        result["cli_conversations_raw"] = conv_res["stdout"]
    else:
        result["cli_conversations_error"] = conv_res["stderr"] or conv_res["stdout"]

    result["quota"] = query_agy_usage_quota(agy_bin=agy_bin, timeout=4.0)

    return result
