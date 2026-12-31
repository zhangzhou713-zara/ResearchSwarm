"""Core configuration, paths, 7-role specifications, and conservative budget caps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Tuple


def _resolve_project_root() -> Path:
    env_root = os.environ.get("RESEARCH_SWARM_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def _resolve_default_python(project_root: Path, monitor_root: Path) -> Path:
    env_py = os.environ.get("RESEARCH_SWARM_PYTHON", "").strip()
    if env_py:
        return Path(env_py).expanduser()
    for candidate in (
        project_root / ".venv" / "bin" / "python",
        monitor_root / ".venv" / "bin" / "python",
    ):
        if candidate.exists():
            return candidate
    return Path(sys.executable)


def _resolve_default_agy_bin() -> Path:
    env_agy = os.environ.get("AGY_BIN", "").strip()
    if env_agy:
        return Path(env_agy).expanduser()
    found = shutil.which("agy")
    if found:
        return Path(found)
    return Path.home() / ".local" / "bin" / "agy"


PROJECT_ROOT = _resolve_project_root()
SYSTEM_ROOT = PROJECT_ROOT / "research_system"
MONITOR_ROOT = PROJECT_ROOT / "research_monitor"
SPHERE_BASELINE_DIR = (
    PROJECT_ROOT / "examples" / "sphere_optimization"
    if (PROJECT_ROOT / "examples" / "sphere_optimization").exists()
    else PROJECT_ROOT / "sphere_random_search"
)
GEMINI_AGENTS_DIR = PROJECT_ROOT / ".gemini" / "agents"
DOCS_DIR = PROJECT_ROOT / "docs"
STUDIES_DIR = SYSTEM_ROOT / "studies"
SPHERE_EXTENSION_DIR = STUDIES_DIR / "sphere_extension"

VENV_PYTHON = _resolve_default_python(PROJECT_ROOT, MONITOR_ROOT)
AGY_BIN = _resolve_default_agy_bin()

ROLE_ORDER: Tuple[str, ...] = (
    "pi",
    "literature",
    "theory",
    "implementation",
    "experiment",
    "analysis",
    "reviewer",
)


@dataclass(frozen=True)
class RoleSpec:
    """Definition of one scientific research agent role."""

    role: str
    display_name: str
    monitor_agent_id: str
    agy_agent_name: str
    agent_profile_path: Path
    read_only: bool
    agy_mode: str
    requires_isolated_workspace: bool
    description: str

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["agent_profile_path"] = str(self.agent_profile_path)
        return data


ROLES: Dict[str, RoleSpec] = {
    "pi": RoleSpec(
        role="pi",
        display_name="Principal Investigator Agent",
        monitor_agent_id="agent_pi",
        agy_agent_name="pi_agent",
        agent_profile_path=GEMINI_AGENTS_DIR / "pi_agent.md",
        read_only=False,
        agy_mode="accept-edits",
        requires_isolated_workspace=False,
        description="Formulates cycle plan, coordinates 7-role task graph, enforces gates, and synthesizes conclusions.",
    ),
    "literature": RoleSpec(
        role="literature",
        display_name="Literature Agent",
        monitor_agent_id="agent_literature",
        agy_agent_name="literature_agent",
        agent_profile_path=GEMINI_AGENTS_DIR / "literature_agent.md",
        read_only=True,
        agy_mode="plan",
        requires_isolated_workspace=False,
        description="Surveys verifiable local repository artifacts and live-verified external references only.",
    ),
    "theory": RoleSpec(
        role="theory",
        display_name="Theory Agent",
        monitor_agent_id="agent_theory",
        agy_agent_name="theory_agent",
        agent_profile_path=GEMINI_AGENTS_DIR / "theory_agent.md",
        read_only=True,
        agy_mode="plan",
        requires_isolated_workspace=False,
        description="Derives mathematical optimization formulations, algorithm designs, and falsifiable hypotheses.",
    ),
    "implementation": RoleSpec(
        role="implementation",
        display_name="Implementation Agent",
        monitor_agent_id="agent_implementation",
        agy_agent_name="implementation_agent",
        agent_profile_path=GEMINI_AGENTS_DIR / "implementation_agent.md",
        read_only=False,
        agy_mode="accept-edits",
        requires_isolated_workspace=True,
        description="Implements candidate algorithms inside an isolated workspace and submits diffs to Gate 2.",
    ),
    "experiment": RoleSpec(
        role="experiment",
        display_name="Experiment Agent",
        monitor_agent_id="agent_experiment",
        agy_agent_name="experiment_agent",
        agent_profile_path=GEMINI_AGENTS_DIR / "experiment_agent.md",
        read_only=False,
        agy_mode="accept-edits",
        requires_isolated_workspace=False,
        description="Executes controlled benchmark and ablation runs via Python subprocesses and streams real metrics.",
    ),
    "analysis": RoleSpec(
        role="analysis",
        display_name="Analysis Agent",
        monitor_agent_id="agent_analysis",
        agy_agent_name="analysis_agent",
        agent_profile_path=GEMINI_AGENTS_DIR / "analysis_agent.md",
        read_only=True,
        agy_mode="plan",
        requires_isolated_workspace=False,
        description="Computes exact statistics from raw metrics.jsonl and generates convergence visualizations.",
    ),
    "reviewer": RoleSpec(
        role="reviewer",
        display_name="Reviewer Agent",
        monitor_agent_id="agent_reviewer",
        agy_agent_name="reviewer_agent",
        agent_profile_path=GEMINI_AGENTS_DIR / "reviewer_agent.md",
        read_only=True,
        agy_mode="plan",
        requires_isolated_workspace=False,
        description="Performs independent adversarial checks of provenance, metric accuracy, fairness, and budgets.",
    ),
}


def get_role_spec(role: str) -> RoleSpec:
    """Return RoleSpec for a canonical role name, raising ValueError if unknown."""
    key = role.strip().lower()
    if key not in ROLES:
        raise ValueError(f"Unknown research role '{role}'. Expected one of {ROLE_ORDER}.")
    return ROLES[key]


@dataclass(frozen=True)
class ResearchBudgetConfig:
    """Conservative single-cycle circuit breakers (R4)."""

    max_cycles: int = 1
    max_stage_transitions: int = 20
    max_stage_revisions: int = 2
    max_retries_per_task: int = 2
    max_wall_time_seconds: float = 900.0
    max_agy_calls: int = 20
    max_exp_runs: int = 35
    max_iterations_per_exp: int = 5000

    def __post_init__(self) -> None:
        if self.max_cycles < 1:
            raise ValueError("max_cycles must be >= 1")
        if self.max_stage_transitions < 1:
            raise ValueError("max_stage_transitions must be >= 1")
        if self.max_stage_revisions < 0:
            raise ValueError("max_stage_revisions must be >= 0")
        if self.max_retries_per_task < 0:
            raise ValueError("max_retries_per_task must be >= 0")
        if self.max_wall_time_seconds <= 0:
            raise ValueError("max_wall_time_seconds must be > 0")
        if self.max_agy_calls < 0:
            raise ValueError("max_agy_calls must be >= 0")
        if self.max_exp_runs < 1:
            raise ValueError("max_exp_runs must be >= 1")
        if self.max_iterations_per_exp < 1:
            raise ValueError("max_iterations_per_exp must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_BUDGET = ResearchBudgetConfig()


@dataclass(frozen=True)
class ResearchPaths:
    """Filesystem locations for runtime state and monitor integration."""

    project_root: Path = PROJECT_ROOT
    system_root: Path = SYSTEM_ROOT
    data_dir: Path = SYSTEM_ROOT / "data"
    monitor_data_dir: Path = MONITOR_ROOT / "data"
    sphere_baseline_dir: Path = SPHERE_BASELINE_DIR
    sphere_extension_dir: Path = SPHERE_EXTENSION_DIR
    gemini_agents_dir: Path = GEMINI_AGENTS_DIR
    agy_bin: Path = AGY_BIN
    venv_python: Path = VENV_PYTHON

    @property
    def task_queue_path(self) -> Path:
        return self.data_dir / "task_queue.json"

    @property
    def messages_path(self) -> Path:
        return self.data_dir / "messages.jsonl"

    @property
    def experiments_index_path(self) -> Path:
        return self.data_dir / "experiments_index.jsonl"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_dir / "checkpoints"

    @property
    def workspaces_dir(self) -> Path:
        return self.data_dir / "workspaces"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def human_requests_dir(self) -> Path:
        return self.data_dir / "human_requests"

    @property
    def agy_logs_dir(self) -> Path:
        return self.data_dir / "agy_logs"

    @property
    def monitor_agents_dir(self) -> Path:
        return self.monitor_data_dir / "agents"

    @property
    def monitor_experiments_dir(self) -> Path:
        return self.monitor_data_dir / "experiments"

    @property
    def monitor_notes_path(self) -> Path:
        return self.monitor_data_dir / "notes" / "research_log.jsonl"

    @property
    def monitor_log_archives_dir(self) -> Path:
        return self.monitor_data_dir / "log_archives"

    @classmethod
    def for_testing(cls, base_dir: Path) -> "ResearchPaths":
        """Build an isolated ResearchPaths tree under base_dir for unit/integration tests."""
        base = base_dir.resolve()
        return cls(
            project_root=PROJECT_ROOT,
            system_root=SYSTEM_ROOT,
            data_dir=base / "research_system_data",
            monitor_data_dir=base / "research_monitor_data",
            sphere_baseline_dir=SPHERE_BASELINE_DIR,
            sphere_extension_dir=base / "sphere_extension",
            gemini_agents_dir=GEMINI_AGENTS_DIR,
            agy_bin=AGY_BIN,
            venv_python=VENV_PYTHON,
        )


DEFAULT_PATHS = ResearchPaths()


def ensure_directories(paths: ResearchPaths = DEFAULT_PATHS) -> None:
    """Create runtime data directories safely without modifying unrelated trees."""
    for directory in (
        paths.data_dir,
        paths.checkpoints_dir,
        paths.workspaces_dir,
        paths.artifacts_dir,
        paths.human_requests_dir,
        paths.agy_logs_dir,
        paths.monitor_agents_dir,
        paths.monitor_experiments_dir,
        paths.monitor_notes_path.parent,
        paths.monitor_log_archives_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
