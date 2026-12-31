"""Role schemas, context, and stage handlers for the 7 scientific roles."""

from .base import (
    ROLE_OUTPUT_SCHEMAS,
    ExecutionMode,
    RoleContext,
    RoleExecutionResult,
    dispatch_agy_role_prompt,
    validate_role_output,
)
from .handlers import (
    DEFAULT_STAGE_HANDLERS,
    StageHandler,
    get_role_for_stage,
    handle_s1_pi_plan,
    handle_s2_literature,
    handle_s3_theory,
    handle_s4_implementation,
    handle_s5_experiment,
    handle_s6_analysis,
    handle_s7_reviewer,
    handle_s8_pi_synthesis,
)

__all__ = [
    "DEFAULT_STAGE_HANDLERS",
    "ROLE_OUTPUT_SCHEMAS",
    "ExecutionMode",
    "RoleContext",
    "RoleExecutionResult",
    "StageHandler",
    "dispatch_agy_role_prompt",
    "get_role_for_stage",
    "handle_s1_pi_plan",
    "handle_s2_literature",
    "handle_s3_theory",
    "handle_s4_implementation",
    "handle_s5_experiment",
    "handle_s6_analysis",
    "handle_s7_reviewer",
    "handle_s8_pi_synthesis",
    "validate_role_output",
]
