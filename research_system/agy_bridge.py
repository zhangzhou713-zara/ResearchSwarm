"""Real Antigravity (`agy`) CLI and ConversationService bridge.

Implements direct integration with Antigravity official interfaces:
- CLI probing (`agy --version`, `agy server status`, `agy conversations list`)
- Connect HTTP+JSON `ConversationService/ListConversations`
- Headless dispatch (`agy -p --output-format stream-json --json-schema ... --agent ...`)
- Session resume (`--resume <conversation_id>`)
- Strict execution guards:
  * NEVER pass `--dangerously-skip-permissions`
  * Enforce `--mode plan` for read-only roles
  * Enforce `cwd=<isolated_workspace_dir>` and `--add-dir <isolated_workspace_dir>`
    for code-editing roles
  * Enforce `--print-timeout` and `start_new_session=True` with `os.killpg` on timeout
  * Never fabricate `agy` output in offline/sandboxed environments
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import time
from typing import Any, Dict, List, Literal, Optional, Sequence
import urllib.error
import urllib.request

from .config import (
    AGY_BIN,
    DEFAULT_PATHS,
    PROJECT_ROOT,
    ResearchPaths,
    RoleSpec,
    SPHERE_BASELINE_DIR,
    SPHERE_EXTENSION_DIR,
    get_role_spec,
)

DispatchBackend = Literal["agy_cli", "agy_in_session", "local_deterministic"]


class AgySecurityError(ValueError):
    """Raised when an agy command violates security or workspace-isolation guards."""


@dataclass(frozen=True)
class AgyProbe:
    """Empirical probe result distinguishing live agy backends from local_deterministic."""

    agy_bin: str
    cli_installed: bool
    cli_version: str
    cli_usable: bool
    server_status: Dict[str, Any]
    conversations_list: Dict[str, Any]
    conversation_service: Dict[str, Any]
    service_usable: bool
    in_session: bool
    antigravity_conversation_id: str
    antigravity_root_conversation_id: str
    ls_address: str
    recommended_backend: DispatchBackend
    probe_errors: List[str] = field(default_factory=list)
    probed_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgyRunResult:
    """Structured result from executing `agy -p --output-format stream-json`."""

    ok: bool
    returncode: int
    command: List[str]
    cwd: str
    log_file: str
    conversation_id: str
    structured_output: Optional[Dict[str, Any]]
    final_text: str
    events: List[Dict[str, Any]]
    tools_initialized: List[str]
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    error: str = ""
    num_turns: int = 0
    usage: Dict[str, int] = field(default_factory=dict)
    model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_agy_bin(agy_bin: Optional[Path] = None) -> Optional[str]:
    if agy_bin is not None:
        if agy_bin.exists() and os.access(agy_bin, os.X_OK):
            return str(agy_bin)
        return None
    if AGY_BIN.exists() and os.access(AGY_BIN, os.X_OK):
        return str(AGY_BIN)
    return shutil.which("agy")


def _run_simple_cli(args: Sequence[str], timeout: float = 4.0) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            list(args),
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


def query_conversation_service(
    page_size: int = 20,
    timeout: float = 2.5,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Query local Antigravity ConversationService via official Connect HTTP+JSON."""
    source_env = env if env is not None else os.environ
    ls_addr = source_env.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = source_env.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not ls_addr or not csrf:
        return {
            "available": False,
            "reason": "ANTIGRAVITY_LS_ADDRESS or ANTIGRAVITY_CSRF_TOKEN not present in environment",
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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
                        "title": ann.get("title") or state.get("summary") or "(untitled)",
                        "run_state": state.get("runState", "UNKNOWN"),
                        "update_time": state.get("updateTime", ""),
                        "create_time": meta.get("createTime", ""),
                        "tags": ann.get("tags") or meta.get("tags") or [],
                    }
                )
            return {
                "available": True,
                "reason": "Connected to local ConversationService",
                "conversations": convs,
            }
    except urllib.error.URLError as exc:
        return {
            "available": False,
            "reason": f"ConversationService unreachable ({ls_addr}): {exc.reason}",
            "conversations": [],
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"ConversationService query failed: {exc}",
            "conversations": [],
        }


def get_server_status(agy_bin: Optional[Path] = None, timeout: float = 3.0) -> Dict[str, Any]:
    """Run `agy server status` safely."""
    resolved = _resolve_agy_bin(agy_bin)
    if not resolved:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": "agy binary not found"}
    return _run_simple_cli([resolved, "server", "status"], timeout=timeout)


def list_available_agy_agents(agy_bin: Optional[Path] = None, timeout: float = 4.0) -> List[str]:
    """Return custom agent names actually recognized by `agy agents` (empty if none/unavailable)."""
    resolved = _resolve_agy_bin(agy_bin)
    if not resolved:
        return []
    res = _run_simple_cli([resolved, "agents"], timeout=timeout)
    if not res["ok"] or not res["stdout"]:
        return []
    names: List[str] = []
    for line in res["stdout"].splitlines():
        token = line.strip().split()[0] if line.strip() else ""
        if token and token.lower() not in {"name", "agent", "agents", "available"}:
            names.append(token)
    return names


def query_agy_usage(agy_bin: Optional[Path] = None, timeout: float = 6.0) -> Dict[str, Any]:
    """Query live Antigravity account quota via `agy usage --json` without fabrication."""
    resolved = _resolve_agy_bin(agy_bin)
    if not resolved:
        return {
            "available": False,
            "reason": "agy binary not found",
            "groups": [],
            "raw_response": "",
            "queried_at": _utc_now(),
        }
    res = _run_simple_cli([resolved, "usage", "--json"], timeout=timeout)
    if not res["ok"]:
        return {
            "available": False,
            "reason": res["stderr"] or res["stdout"] or f"agy usage exited {res['returncode']}",
            "groups": [],
            "raw_response": res["stdout"],
            "queried_at": _utc_now(),
        }
    try:
        payload = json.loads(res["stdout"])
    except json.JSONDecodeError as exc:
        return {
            "available": False,
            "reason": f"Malformed JSON from agy usage: {exc}",
            "groups": [],
            "raw_response": res["stdout"],
            "queried_at": _utc_now(),
        }
    cmd_data = (payload.get("command") or {}).get("data") or {}
    groups = cmd_data.get("groups") if isinstance(cmd_data.get("groups"), list) else []
    return {
        "available": True,
        "status": str(payload.get("status", "SUCCESS")),
        "description": str(cmd_data.get("description", "")),
        "groups": groups,
        "raw_response": str(payload.get("response", "")),
        "queried_at": _utc_now(),
    }


def probe_agy(
    agy_bin: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: float = 4.0,
) -> AgyProbe:
    """Empirically probe native Antigravity CLI, ConversationService, and session env."""
    source_env = env if env is not None else os.environ
    resolved = _resolve_agy_bin(agy_bin)
    errors: List[str] = []

    in_session = source_env.get("ANTIGRAVITY_AGENT", "").strip() == "1"
    conv_id = source_env.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    root_conv_id = source_env.get("ANTIGRAVITY_ROOT_CONVERSATION_ID", "").strip()
    ls_addr = source_env.get("ANTIGRAVITY_LS_ADDRESS", "").strip()

    if not resolved:
        errors.append("agy binary not found")
        service = query_conversation_service(timeout=min(timeout, 2.5), env=source_env)
        if not service["available"]:
            errors.append(f"conversation_service: {service['reason']}")
        backend: DispatchBackend = (
            "agy_in_session" if (in_session and service["available"]) else "local_deterministic"
        )
        return AgyProbe(
            agy_bin="",
            cli_installed=False,
            cli_version="",
            cli_usable=False,
            server_status={"ok": False, "returncode": -1, "stdout": "", "stderr": "agy not found"},
            conversations_list={"ok": False, "returncode": -1, "stdout": "", "stderr": "agy not found"},
            conversation_service=service,
            service_usable=bool(service["available"]),
            in_session=in_session,
            antigravity_conversation_id=conv_id,
            antigravity_root_conversation_id=root_conv_id,
            ls_address=ls_addr,
            recommended_backend=backend,
            probe_errors=errors,
            probed_at=_utc_now(),
        )

    version_res = _run_simple_cli([resolved, "--version"], timeout=timeout)
    cli_version = version_res["stdout"] if version_res["ok"] else ""
    if not version_res["ok"]:
        errors.append(f"agy --version failed: {version_res['stderr'] or version_res['stdout']}")

    server_res = _run_simple_cli([resolved, "server", "status"], timeout=timeout)
    if not server_res["ok"]:
        errors.append(f"agy server status failed: {server_res['stderr'] or server_res['stdout']}")

    conv_res = _run_simple_cli([resolved, "conversations", "list", "--limit", "10"], timeout=timeout)
    if not conv_res["ok"]:
        errors.append(f"agy conversations list failed: {conv_res['stderr'] or conv_res['stdout']}")

    service = query_conversation_service(timeout=min(timeout, 2.5), env=source_env)
    if not service["available"]:
        errors.append(f"conversation_service: {service['reason']}")

    cli_usable = bool(version_res["ok"] and conv_res["ok"])
    service_usable = bool(service["available"])

    if cli_usable:
        recommended: DispatchBackend = "agy_cli"
    elif in_session and service_usable:
        recommended = "agy_in_session"
    else:
        recommended = "local_deterministic"

    return AgyProbe(
        agy_bin=resolved,
        cli_installed=True,
        cli_version=cli_version,
        cli_usable=cli_usable,
        server_status=server_res,
        conversations_list=conv_res,
        conversation_service=service,
        service_usable=service_usable,
        in_session=in_session,
        antigravity_conversation_id=conv_id,
        antigravity_root_conversation_id=root_conv_id,
        ls_address=ls_addr,
        recommended_backend=recommended,
        probe_errors=errors,
        probed_at=_utc_now(),
    )


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_agy_execution_guards(
    role_spec: RoleSpec,
    mode: str,
    cwd: Optional[Path],
    isolated_workspace_dir: Optional[Path],
    timeout_seconds: int,
    extra_args: Optional[Sequence[str]] = None,
) -> Path:
    """Validate security, permission, and workspace-isolation guards before agy invocation."""
    if extra_args:
        for raw_arg in extra_args:
            arg = str(raw_arg).strip()
            if "--dangerously-skip-permissions" in arg:
                raise AgySecurityError(
                    "Forbidden flag '--dangerously-skip-permissions' is strictly prohibited."
                )
            if arg == "--mode" or arg.startswith("--mode="):
                raise AgySecurityError(
                    "Overriding '--mode' via extra_args is prohibited; use the guarded 'mode' parameter."
                )
            if arg == "--cwd" or arg.startswith("--cwd="):
                raise AgySecurityError(
                    "Overriding '--cwd' via extra_args is prohibited; use the guarded 'cwd' parameter."
                )
            if arg in {"--sandbox", "--no-sandbox"} or arg.startswith("--sandbox="):
                raise AgySecurityError(
                    "Overriding '--sandbox' via extra_args is prohibited; use the 'use_sandbox' parameter."
                )

    if timeout_seconds <= 0:
        raise AgySecurityError("timeout_seconds must be positive to prevent unbounded runs.")

    valid_modes = {"plan", "accept-edits", "auto"}
    if mode not in valid_modes:
        raise AgySecurityError(f"Invalid agy mode '{mode}'. Expected one of {sorted(valid_modes)}.")

    if role_spec.read_only and mode != "plan":
        raise AgySecurityError(
            f"Read-only role '{role_spec.role}' MUST execute with --mode plan, got '{mode}'."
        )

    if role_spec.requires_isolated_workspace:
        if isolated_workspace_dir is None:
            raise AgySecurityError(
                f"Code-editing role '{role_spec.role}' requires an isolated_workspace_dir."
            )
        if cwd is None:
            raise AgySecurityError(
                f"Code-editing role '{role_spec.role}' requires cwd=<isolated_workspace_dir>."
            )
        ws_resolved = isolated_workspace_dir.resolve()
        cwd_resolved = cwd.resolve()
        if cwd_resolved != ws_resolved:
            raise AgySecurityError(
                f"Code-editing role '{role_spec.role}' cwd ({cwd_resolved}) must match "
                f"isolated_workspace_dir ({ws_resolved})."
            )
        for forbidden_direct_dir in (PROJECT_ROOT, SPHERE_BASELINE_DIR, SPHERE_EXTENSION_DIR):
            if cwd_resolved == forbidden_direct_dir.resolve():
                raise AgySecurityError(
                    f"Refusing to run code-editing role directly in canonical directory: {cwd_resolved}"
                )
        if _is_within(cwd_resolved, SPHERE_BASELINE_DIR) or _is_within(
            cwd_resolved, SPHERE_EXTENSION_DIR
        ):
            raise AgySecurityError(
                f"Isolated workspace cwd ({cwd_resolved}) cannot reside inside canonical study directories."
            )
        return cwd_resolved

    effective_cwd = (cwd or PROJECT_ROOT).resolve()
    return effective_cwd


def build_agy_command(
    role: str,
    prompt: str,
    *,
    agy_bin: Optional[Path] = None,
    mode: Optional[str] = None,
    cwd: Optional[Path] = None,
    isolated_workspace_dir: Optional[Path] = None,
    add_dirs: Optional[Sequence[Path]] = None,
    json_schema: Optional[str] = None,
    log_file: Optional[Path] = None,
    resume_conversation_id: Optional[str] = None,
    timeout_seconds: int = 120,
    use_sandbox: bool = True,
    no_server: bool = False,
    model: Optional[str] = None,
    effort: Optional[str] = None,
    include_agent_flag: bool = True,
    extra_args: Optional[Sequence[str]] = None,
) -> tuple[List[str], Path]:
    """Build and guard-validate an `agy -p --output-format stream-json` command line."""
    role_spec = get_role_spec(role)
    effective_mode = mode if mode is not None else ("plan" if role_spec.read_only else role_spec.agy_mode)

    effective_cwd = validate_agy_execution_guards(
        role_spec=role_spec,
        mode=effective_mode,
        cwd=cwd,
        isolated_workspace_dir=isolated_workspace_dir,
        timeout_seconds=timeout_seconds,
        extra_args=extra_args,
    )

    resolved_bin = _resolve_agy_bin(agy_bin) or str(agy_bin or AGY_BIN)
    cmd: List[str] = [
        resolved_bin,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
    ]
    if include_agent_flag:
        cmd.extend(["--agent", role_spec.agy_agent_name])
    cmd.extend(
        [
            "--mode",
            effective_mode,
            "--print-timeout",
            f"{int(timeout_seconds)}s",
        ]
    )

    if use_sandbox:
        cmd.append("--sandbox")
    if no_server:
        cmd.append("--no-server")
    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["--effort", effort])
    if json_schema:
        cmd.extend(["--json-schema", json_schema])
    if log_file is not None:
        cmd.extend(["--log-file", str(log_file)])
    if resume_conversation_id:
        cmd.extend(["--resume", resume_conversation_id])

    seen_dirs: set[str] = set()
    dir_candidates: List[Path] = []
    if isolated_workspace_dir is not None:
        dir_candidates.append(isolated_workspace_dir)
    if add_dirs:
        dir_candidates.extend(add_dirs)

    for directory in dir_candidates:
        resolved_dir = str(directory.resolve())
        if resolved_dir not in seen_dirs:
            seen_dirs.add(resolved_dir)
            cmd.extend(["--add-dir", resolved_dir])

    if extra_args:
        for raw_arg in extra_args:
            arg = str(raw_arg).strip()
            if "--dangerously-skip-permissions" in arg:
                raise AgySecurityError(
                    "Forbidden flag '--dangerously-skip-permissions' is strictly prohibited."
                )
            if arg == "--mode" or arg.startswith("--mode="):
                raise AgySecurityError(
                    "Overriding '--mode' via extra_args is prohibited; use the guarded 'mode' parameter."
                )
            if arg == "--cwd" or arg.startswith("--cwd="):
                raise AgySecurityError(
                    "Overriding '--cwd' via extra_args is prohibited; use the guarded 'cwd' parameter."
                )
            if arg in {"--sandbox", "--no-sandbox"} or arg.startswith("--sandbox="):
                raise AgySecurityError(
                    "Overriding '--sandbox' via extra_args is prohibited; use the 'use_sandbox' parameter."
                )
            cmd.append(arg)

    if "--dangerously-skip-permissions" in cmd:
        raise AgySecurityError(
            "Forbidden flag '--dangerously-skip-permissions' detected in command."
        )

    return cmd, effective_cwd


def parse_stream_json_events(raw_output: str) -> Dict[str, Any]:
    """Parse NDJSON output from `agy -p --output-format stream-json` without fabrication.

    Supports both real `agy 1.6.7` event envelopes (`{"event": "init"|"step_update"|"result", ...}`)
    and legacy/test envelopes (`{"type": "init"|"assistant"|"result", ...}`).
    """
    events: List[Dict[str, Any]] = []
    conversation_id = ""
    tools_initialized: List[str] = []
    structured_output: Optional[Dict[str, Any]] = None
    text_chunks: List[str] = []
    errors: List[str] = []
    num_turns = 0
    usage: Dict[str, int] = {}
    model = ""

    for line in raw_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            evt = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        events.append(evt)

        if not conversation_id:
            cid = evt.get("conversation_id") or evt.get("conversationId")
            if isinstance(cid, str) and cid.strip():
                conversation_id = cid.strip()

        evt_name = str(evt.get("event") or evt.get("type") or "")

        # Init event (v1.6.7 nested `init` or legacy top-level `tools`)
        if evt_name == "init":
            init_obj = evt.get("init") if isinstance(evt.get("init"), dict) else evt
            if isinstance(init_obj.get("tools"), list):
                tools_initialized = [str(t) for t in init_obj["tools"]]
            if isinstance(init_obj.get("model"), str) and init_obj["model"].strip():
                model = init_obj["model"].strip()

        # Step updates (v1.6.7)
        if evt_name == "step_update" and isinstance(evt.get("step_update"), dict):
            su = evt["step_update"]
            if not conversation_id and isinstance(su.get("conversation_id"), str) and su["conversation_id"].strip():
                conversation_id = su["conversation_id"].strip()
            if su.get("step_type") == "agent_response" and isinstance(su.get("text_delta"), str):
                text_chunks.append(su["text_delta"])

        # Top-level structured_output (legacy)
        if isinstance(evt.get("structured_output"), dict):
            structured_output = evt["structured_output"]

        # Result event (v1.6.7 nested dict `result`, or legacy string/dict)
        if evt_name == "result":
            res_val = evt.get("result")
            if isinstance(res_val, dict):
                if not conversation_id and isinstance(res_val.get("conversation_id"), str) and res_val["conversation_id"].strip():
                    conversation_id = res_val["conversation_id"].strip()
                if isinstance(res_val.get("num_turns"), int):
                    num_turns = int(res_val["num_turns"])
                if isinstance(res_val.get("usage"), dict):
                    usage = {
                        str(k): int(v)
                        for k, v in res_val["usage"].items()
                        if isinstance(v, (int, float))
                    }
                if isinstance(res_val.get("structured_output"), dict):
                    structured_output = res_val["structured_output"]
                elif "status" not in res_val and "response" not in res_val and "error" not in res_val:
                    # Legacy dict result directly holding structured payload
                    structured_output = res_val

                if isinstance(res_val.get("response"), str) and res_val["response"].strip():
                    resp_str = res_val["response"].strip()
                    if not text_chunks:
                        text_chunks.append(resp_str)
                    if structured_output is None:
                        try:
                            parsed = json.loads(resp_str)
                            if isinstance(parsed, dict):
                                structured_output = parsed
                        except json.JSONDecodeError:
                            pass

                res_status = str(res_val.get("status", "")).upper()
                if res_status == "ERROR" or res_val.get("error"):
                    errors.append(str(res_val.get("error") or f"agy result status={res_status}"))
            elif isinstance(res_val, str) and res_val.strip():
                text_chunks.append(res_val)
                try:
                    parsed = json.loads(res_val)
                    if isinstance(parsed, dict):
                        structured_output = parsed
                except json.JSONDecodeError:
                    pass

        for key in ("text", "message", "delta"):
            val = evt.get(key)
            if isinstance(val, str) and val and evt_name in {"assistant", "text", "message"}:
                text_chunks.append(val)

        if evt_name == "error" or evt.get("is_error") is True:
            err_msg = evt.get("error") or evt.get("message") or json.dumps(evt, ensure_ascii=False)
            errors.append(str(err_msg))

    return {
        "events": events,
        "conversation_id": conversation_id,
        "tools_initialized": tools_initialized,
        "structured_output": structured_output,
        "final_text": "".join(text_chunks).strip() if any(e.get("event") == "step_update" for e in events) else "\n".join(text_chunks).strip(),
        "errors": errors,
        "num_turns": num_turns,
        "usage": usage,
        "model": model,
    }


def _enrich_prompt_with_role_profile(role_spec: RoleSpec, prompt: str) -> str:
    """Prepend role profile instructions when `--agent <name>` is not registered in `agy agents`."""
    if not role_spec.agent_profile_path.is_file():
        return prompt
    try:
        profile_text = role_spec.agent_profile_path.read_text(encoding="utf-8").strip()
    except OSError:
        return prompt
    if not profile_text:
        return prompt
    return (
        f"[Role Profile: {role_spec.agy_agent_name}]\n"
        f"{profile_text}\n\n"
        f"[Task Instruction]\n{prompt}"
    )


def run_agy_prompt(
    role: str,
    prompt: str,
    *,
    paths: ResearchPaths = DEFAULT_PATHS,
    mode: Optional[str] = None,
    cwd: Optional[Path] = None,
    isolated_workspace_dir: Optional[Path] = None,
    add_dirs: Optional[Sequence[Path]] = None,
    json_schema: Optional[str] = None,
    log_file: Optional[Path] = None,
    resume_conversation_id: Optional[str] = None,
    timeout_seconds: int = 120,
    use_sandbox: bool = True,
    no_server: bool = False,
    model: Optional[str] = None,
    effort: Optional[str] = None,
    include_agent_flag: Optional[bool] = None,
    extra_args: Optional[Sequence[str]] = None,
) -> AgyRunResult:
    """Invoke `agy -p --output-format stream-json` with strict guards and process-group timeout."""
    role_spec = get_role_spec(role)
    effective_log = log_file or (
        paths.agy_logs_dir / f"agy_{role}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.log"
    )
    effective_log.parent.mkdir(parents=True, exist_ok=True)

    # Determine whether `agy` recognizes the custom `--agent` profile
    if include_agent_flag is None:
        if paths.agy_bin.exists():
            avail = list_available_agy_agents(agy_bin=paths.agy_bin)
            use_agent_flag = role_spec.agy_agent_name in avail
        else:
            use_agent_flag = True
    else:
        use_agent_flag = include_agent_flag

    effective_prompt = prompt if use_agent_flag else _enrich_prompt_with_role_profile(role_spec, prompt)

    cmd, effective_cwd = build_agy_command(
        role=role,
        prompt=effective_prompt,
        agy_bin=paths.agy_bin,
        mode=mode,
        cwd=cwd,
        isolated_workspace_dir=isolated_workspace_dir,
        add_dirs=add_dirs,
        json_schema=json_schema,
        log_file=effective_log,
        resume_conversation_id=resume_conversation_id,
        timeout_seconds=timeout_seconds,
        use_sandbox=use_sandbox,
        no_server=no_server,
        model=model,
        effort=effort,
        include_agent_flag=use_agent_flag,
        extra_args=extra_args,
    )

    if not Path(cmd[0]).exists():
        return AgyRunResult(
            ok=False,
            returncode=-1,
            command=cmd,
            cwd=str(effective_cwd),
            log_file=str(effective_log),
            conversation_id=resume_conversation_id or "",
            structured_output=None,
            final_text="",
            events=[],
            tools_initialized=[],
            stdout="",
            stderr="",
            timed_out=False,
            duration_seconds=0.0,
            error=f"agy binary not found at {cmd[0]}",
        )

    start_ts = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(effective_cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    timed_out = False
    stdout = ""
    stderr = ""
    try:
        stdout, stderr = proc.communicate(timeout=float(timeout_seconds) + 5.0)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()

    duration = max(0.0, time.monotonic() - start_ts)
    parsed = parse_stream_json_events(stdout)
    returncode = -9 if timed_out else int(proc.returncode or 0)
    ok = (not timed_out) and (returncode == 0) and (not parsed["errors"])

    error_msg = ""
    if timed_out:
        error_msg = f"agy process group killed after exceeding timeout ({timeout_seconds}s)"
    elif parsed["errors"]:
        error_msg = "; ".join(parsed["errors"])
    elif returncode != 0:
        error_msg = stderr.strip() or f"agy exited with code {returncode}"

    return AgyRunResult(
        ok=ok,
        returncode=returncode,
        command=cmd,
        cwd=str(effective_cwd),
        log_file=str(effective_log),
        conversation_id=parsed["conversation_id"] or (resume_conversation_id or ""),
        structured_output=parsed["structured_output"],
        final_text=parsed["final_text"],
        events=parsed["events"],
        tools_initialized=parsed["tools_initialized"],
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        duration_seconds=round(duration, 4),
        error=error_msg,
        num_turns=int(parsed.get("num_turns", 0)),
        usage=dict(parsed.get("usage") or {}),
        model=str(parsed.get("model") or model or ""),
    )


def format_command_preview(cmd: Sequence[str]) -> str:
    """Return shell-safe command preview string for logs and documentation."""
    return " ".join(shlex.quote(part) for part in cmd)
