"""Structured research round notebook: hypotheses, edits, results, and conclusions."""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Dict, List

from .config import RESEARCH_LOG_FILE, ensure_directories


def list_research_rounds() -> List[Dict[str, Any]]:
    """Read all research rounds from research_log.jsonl (newest first)."""
    ensure_directories()
    if not RESEARCH_LOG_FILE.exists():
        return []
    rounds: List[Dict[str, Any]] = []
    with RESEARCH_LOG_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rounds.append(obj)
            except json.JSONDecodeError:
                continue
    rounds.reverse()
    return rounds


def append_research_round(
    hypothesis: str,
    algorithm_changes: str,
    experiment_results: str,
    conclusion: str,
    linked_experiment: str = "",
    status: str = "verified",
) -> Dict[str, Any]:
    """Append a structured research round record."""
    ensure_directories()
    existing = list_research_rounds()
    round_num = len(existing) + 1
    record = {
        "round_id": f"R{round_num:03d}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "linked_experiment": linked_experiment.strip(),
        "status": status.strip() or "in_progress",
        "hypothesis": hypothesis.strip(),
        "algorithm_changes": algorithm_changes.strip(),
        "experiment_results": experiment_results.strip(),
        "conclusion": conclusion.strip(),
    }
    with RESEARCH_LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
