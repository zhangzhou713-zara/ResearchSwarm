"""Production multi-agent scientific research system built on native Antigravity interfaces."""

from .config import (
    DEFAULT_BUDGET,
    DEFAULT_PATHS,
    ROLES,
    ResearchBudgetConfig,
    ResearchPaths,
    RoleSpec,
    ensure_directories,
    get_role_spec,
)

__all__ = [
    "DEFAULT_BUDGET",
    "DEFAULT_PATHS",
    "ROLES",
    "ResearchBudgetConfig",
    "ResearchPaths",
    "RoleSpec",
    "ensure_directories",
    "get_role_spec",
]
