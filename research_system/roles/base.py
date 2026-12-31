"""Role execution context, structured JSON schemas, and Antigravity dispatch helper."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence
import jsonschema

from ..agy_bridge import AgyRunResult, run_agy_prompt
from ..config import ResearchBudgetConfig, ResearchPaths, get_role_spec
from ..experiment_registry import ExperimentRegistry
from ..messaging import MessageBus
from ..monitor_sync import MonitorSync
from ..task_queue import TaskRecord
from ..workspace_isolation import WorkspaceManager

ExecutionMode = Literal["deterministic", "agy-hybrid"]


ROLE_OUTPUT_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "pi": {
        "type": "object",
        "required": ["cycle_id", "objective", "study_matrix", "summary"],
        "properties": {
            "cycle_id": {"type": "string", "minLength": 1},
            "objective": {"type": "string", "minLength": 1},
            "study_matrix": {"type": "object"},
            "summary": {"type": "string", "minLength": 1},
            "conclusion": {"type": "string"},
        },
        "additionalProperties": True,
    },
    "literature": {
        "type": "object",
        "required": ["cycle_id", "web_search_status", "citations"],
        "properties": {
            "cycle_id": {"type": "string", "minLength": 1},
            "web_search_status": {
                "type": "string",
                "enum": ["unavailable_offline", "verified"],
            },
            "citations": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["citation_id", "source_type", "title", "summary"],
                    "properties": {
                        "citation_id": {"type": "string", "minLength": 1},
                        "source_type": {"type": "string", "enum": ["local_file", "web_verified"]},
                        "title": {"type": "string", "minLength": 1},
                        "path": {"type": "string"},
                        "line_range": {"type": "string"},
                        "sha256": {"type": "string"},
                        "url": {"type": "string"},
                        "metadata_hash": {"type": "string"},
                        "summary": {"type": "string", "minLength": 1},
                    },
                    "additionalProperties": True,
                },
            },
        },
        "additionalProperties": True,
    },
    "theory": {
        "type": "object",
        "required": ["cycle_id", "mathematical_derivation", "hypotheses"],
        "properties": {
            "cycle_id": {"type": "string", "minLength": 1},
            "mathematical_derivation": {
                "type": "object",
                "required": ["algorithm", "update_rule", "stagnation_restart_rule", "bounds_handling"],
                "properties": {
                    "algorithm": {"type": "string", "minLength": 1},
                    "update_rule": {"type": "string", "minLength": 1},
                    "stagnation_restart_rule": {"type": "string", "minLength": 1},
                    "bounds_handling": {"type": "string", "minLength": 1},
                },
                "additionalProperties": True,
            },
            "hypotheses": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": [
                        "hypothesis_id",
                        "statement",
                        "metric",
                        "null_hypothesis",
                        "expected_direction",
                        "falsification_criterion",
                    ],
                    "properties": {
                        "hypothesis_id": {"type": "string", "minLength": 1},
                        "statement": {"type": "string", "minLength": 1},
                        "metric": {"type": "string", "minLength": 1},
                        "null_hypothesis": {"type": "string", "minLength": 1},
                        "expected_direction": {"type": "string", "minLength": 1},
                        "falsification_criterion": {"type": "string", "minLength": 1},
                    },
                    "additionalProperties": True,
                },
            },
        },
        "additionalProperties": True,
    },
    "implementation": {
        "type": "object",
        "required": ["cycle_id", "workspace_id", "algorithm", "unit_test_passed", "diff_summary"],
        "properties": {
            "cycle_id": {"type": "string", "minLength": 1},
            "workspace_id": {"type": "string", "minLength": 1},
            "algorithm": {"type": "string", "minLength": 1},
            "unit_test_passed": {"type": "boolean"},
            "diff_summary": {"type": "object"},
        },
        "additionalProperties": True,
    },
    "experiment": {
        "type": "object",
        "required": ["cycle_id", "runs", "total_runs", "completed_runs", "failed_runs"],
        "properties": {
            "cycle_id": {"type": "string", "minLength": 1},
            "runs": {"type": "array"},
            "total_runs": {"type": "integer", "minimum": 0},
            "completed_runs": {"type": "integer", "minimum": 0},
            "failed_runs": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": True,
    },
    "analysis": {
        "type": "object",
        "required": ["report_path", "summary_table", "pairwise_tests"],
        "properties": {
            "report_path": {"type": "string", "minLength": 1},
            "summary_table": {"type": "array"},
            "pairwise_tests": {"type": "array"},
        },
        "additionalProperties": True,
    },
    "reviewer": {
        "type": "object",
        "required": ["verdict", "checks", "summary"],
        "properties": {
            "verdict": {"type": "string", "enum": ["APPROVE", "REVISE", "REJECT"]},
            "target_stage": {"type": ["string", "null"]},
            "checks": {"type": "array"},
            "summary": {"type": "string", "minLength": 1},
            "issues": {"type": "array"},
        },
        "additionalProperties": True,
    },
}


def validate_role_output(role: str, payload: Dict[str, Any]) -> None:
    """Validate a role output payload against its canonical JSON schema."""
    spec = get_role_spec(role)
    schema = ROLE_OUTPUT_SCHEMAS[spec.role]
    jsonschema.validate(instance=payload, schema=schema)


@dataclass
class RoleContext:
    """Runtime context passed into every stage/role handler."""

    cycle_id: str
    stage: str
    task: TaskRecord
    paths: ResearchPaths
    budget: ResearchBudgetConfig
    mode: ExecutionMode
    registry: ExperimentRegistry
    message_bus: MessageBus
    workspace_manager: WorkspaceManager
    monitor_sync: MonitorSync
    cycle_state: Dict[str, Any]
    artifacts_dir: Path
    revisions_used: int = 0
    agy_calls_remaining: int = 20
    remaining_wall_seconds: float = 900.0


@dataclass
class RoleExecutionResult:
    """Structured outcome returned by a stage/role handler."""

    ok: bool
    summary: str
    artifacts_out: List[str] = field(default_factory=list)
    output_data: Dict[str, Any] = field(default_factory=dict)
    dispatch_backend: str = "local_deterministic"
    agy_conversation_id: str = ""
    agy_calls_used: int = 0
    exp_runs_used: int = 0
    verdict: str = ""
    target_stage: str = ""
    error: str = ""


def _gemini_compatible_schema(schema: Any) -> Any:
    """Recursively ensure JSON schema complies with Gemini function/structured schema rules."""
    if isinstance(schema, list):
        return [_gemini_compatible_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: Dict[str, Any] = {}
    for key, val in schema.items():
        if key == "type" and isinstance(val, list):
            non_null = [t for t in val if t != "null"]
            out[key] = non_null[0] if non_null else "string"
        else:
            out[key] = _gemini_compatible_schema(val)
    if out.get("type") == "array" and "items" not in out:
        out["items"] = {"type": "object"}
    return out


def dispatch_agy_role_prompt(
    ctx: RoleContext,
    *,
    role: str,
    prompt: str,
    cwd: Optional[Path] = None,
    isolated_workspace_dir: Optional[Path] = None,
    add_dirs: Optional[Sequence[Path]] = None,
    resume_conversation_id: Optional[str] = None,
    schema_override: Optional[Dict[str, Any]] = None,
) -> AgyRunResult:
    """Execute a real guarded `agy -p --output-format stream-json` call in `agy-hybrid` mode."""
    spec = get_role_spec(role)
    if ctx.agy_calls_remaining <= 0:
        return AgyRunResult(
            ok=False,
            returncode=-1,
            command=[],
            cwd=str(cwd or ctx.paths.project_root),
            log_file="",
            conversation_id=resume_conversation_id or "",
            structured_output=None,
            final_text="",
            events=[],
            tools_initialized=[],
            stdout="",
            stderr="",
            timed_out=False,
            duration_seconds=0.0,
            error="Budget exceeded: max_agy_calls reached before dispatch.",
        )

    timeout_sec = max(10, min(180, int(ctx.remaining_wall_seconds)))
    log_file = ctx.paths.agy_logs_dir / f"{ctx.cycle_id}_{ctx.task.task_id}_{spec.role}.log"
    schema_dict = _gemini_compatible_schema(schema_override or ROLE_OUTPUT_SCHEMAS[spec.role])
    model_name = os.environ.get("RESEARCH_AGY_MODEL", "gemini-helium-low").strip() or None

    return run_agy_prompt(
        role=spec.role,
        prompt=prompt,
        paths=ctx.paths,
        mode="plan" if spec.read_only else spec.agy_mode,
        cwd=cwd,
        isolated_workspace_dir=isolated_workspace_dir,
        add_dirs=add_dirs,
        json_schema=json.dumps(schema_dict, ensure_ascii=False),
        log_file=log_file,
        resume_conversation_id=resume_conversation_id,
        timeout_seconds=timeout_sec,
        use_sandbox=True,
        model=model_name,
    )
