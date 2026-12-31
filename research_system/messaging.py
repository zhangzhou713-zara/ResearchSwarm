"""File-locked append-only inter-agent message log (`messages.jsonl`)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
import uuid

from .config import DEFAULT_PATHS, ResearchPaths, get_role_spec

VALID_MSG_TYPES = frozenset(
    {
        "task_handoff",
        "review_request",
        "review_verdict",
        "retry_notice",
        "human_escalation",
        "artifact_published",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_role_or_system(role: str) -> str:
    cleaned = role.strip().lower()
    if cleaned in {"human", "system", "orchestrator"}:
        return cleaned
    return get_role_spec(cleaned).role


@dataclass(frozen=True)
class AgentMessage:
    """Structured inter-agent handoff/notification message."""

    msg_id: str
    cycle_id: str
    from_role: str
    to_role: str
    msg_type: str
    task_id: str
    agy_conversation_id: str
    summary: str
    artifact_refs: List[str] = field(default_factory=list)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if self.msg_type not in VALID_MSG_TYPES:
            raise ValueError(
                f"Invalid msg_type '{self.msg_type}'. Expected one of {sorted(VALID_MSG_TYPES)}."
            )
        _validate_role_or_system(self.from_role)
        _validate_role_or_system(self.to_role)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AgentMessage":
        return cls(
            msg_id=str(payload["msg_id"]),
            cycle_id=str(payload["cycle_id"]),
            from_role=str(payload["from_role"]),
            to_role=str(payload["to_role"]),
            msg_type=str(payload["msg_type"]),
            task_id=str(payload.get("task_id", "")),
            agy_conversation_id=str(payload.get("agy_conversation_id", "")),
            summary=str(payload.get("summary", "")),
            artifact_refs=[str(r) for r in payload.get("artifact_refs", [])],
            timestamp=str(payload.get("timestamp", "")),
        )


class MessageBus:
    """Append-only NDJSON message log protected by `fcntl.flock`."""

    def __init__(
        self,
        messages_path: Optional[Path] = None,
        paths: ResearchPaths = DEFAULT_PATHS,
    ) -> None:
        self.messages_path = (messages_path or paths.messages_path).resolve()
        self.lock_path = self.messages_path.parent / f".{self.messages_path.name}.lock"
        self.messages_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def publish(
        self,
        *,
        cycle_id: str,
        from_role: str,
        to_role: str,
        msg_type: str,
        task_id: str,
        summary: str,
        agy_conversation_id: str = "",
        artifact_refs: Optional[List[str]] = None,
        msg_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> AgentMessage:
        """Append a structured message to `messages.jsonl` under exclusive flock."""
        msg = AgentMessage(
            msg_id=msg_id or f"msg_{uuid.uuid4().hex[:12]}",
            cycle_id=cycle_id,
            from_role=_validate_role_or_system(from_role),
            to_role=_validate_role_or_system(to_role),
            msg_type=msg_type,
            task_id=task_id,
            agy_conversation_id=agy_conversation_id,
            summary=summary,
            artifact_refs=list(artifact_refs or []),
            timestamp=timestamp or _utc_now(),
        )
        line = json.dumps(msg.to_dict(), ensure_ascii=False) + "\n"
        with self._locked():
            with self.messages_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        return msg

    def list_messages(
        self,
        *,
        cycle_id: Optional[str] = None,
        from_role: Optional[str] = None,
        to_role: Optional[str] = None,
        task_id: Optional[str] = None,
        msg_type: Optional[str] = None,
    ) -> List[AgentMessage]:
        """Read and filter messages from `messages.jsonl`."""
        with self._locked():
            if not self.messages_path.exists():
                return []
            messages: List[AgentMessage] = []
            with self.messages_path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        payload = json.loads(stripped)
                        msg = AgentMessage.from_dict(payload)
                    except (json.JSONDecodeError, KeyError, ValueError):
                        continue
                    if cycle_id is not None and msg.cycle_id != cycle_id:
                        continue
                    if from_role is not None and msg.from_role != from_role:
                        continue
                    if to_role is not None and msg.to_role != to_role:
                        continue
                    if task_id is not None and msg.task_id != task_id:
                        continue
                    if msg_type is not None and msg.msg_type != msg_type:
                        continue
                    messages.append(msg)
            return messages
