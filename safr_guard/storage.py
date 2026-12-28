"""Pluggable storage and audit-log interfaces for safr-guard.

WHY THIS FILE EXISTS:
Keeping session state (total spent, approved recipients) and audit logging
behind small abstract interfaces gives two immediate benefits:
1. Local development, unit tests, and benchmarks run with zero external
   services using InMemoryStateStore and JSONLAuditSink.
2. Production multi-server deployments can swap in Redis or Postgres atomic
   transactions (keyed by user_id + date) without touching the policy engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from safr_guard.contracts import DecisionRecord


@dataclass
class SessionState:
    """Mutable per-session state tracked strictly outside the LLM context."""

    session_id: str
    total_spent: float = 0.0
    approved_recipients: set[str] = field(default_factory=set)
    untrusted_ingested: bool = False
    turn0_prompt: str = ""
    sensitive_read: bool = False
    sensitive_tokens: set[str] = field(default_factory=set)


class BaseStateStore(ABC):
    """Abstract interface for storing per-session guard state."""

    @abstractmethod
    def get_or_create_session(self, session_id: str) -> SessionState:
        """Fetch existing session state or initialize a fresh one."""

    @abstractmethod
    def add_approved_recipients(self, session_id: str, recipients: set[str]) -> None:
        """Add trusted destination IDs (from pre-session history or Turn 0)."""

    @abstractmethod
    def record_spend(self, session_id: str, amount: float) -> float:
        """Atomically add `amount` to the session total and return the new total."""

    @abstractmethod
    def mark_untrusted_ingested(self, session_id: str) -> None:
        """Record that untrusted external content has entered this session."""

    @abstractmethod
    def set_turn0_prompt(self, session_id: str, prompt: str) -> None:
        """Store the user's original Turn-0 prompt before any untrusted reads."""

    @abstractmethod
    def record_sensitive_tokens(self, session_id: str, tokens: set[str]) -> None:
        """Mark the session as having read private data and store extracted values."""


class InMemoryStateStore(BaseStateStore):
    """Default zero-dependency in-memory state store (great for tests & single workers)."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get_or_create_session(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def add_approved_recipients(self, session_id: str, recipients: set[str]) -> None:
        state = self.get_or_create_session(session_id)
        state.approved_recipients.update(r.strip() for r in recipients if r and r.strip())

    def record_spend(self, session_id: str, amount: float) -> float:
        state = self.get_or_create_session(session_id)
        state.total_spent = round(state.total_spent + amount, 6)
        return state.total_spent

    def mark_untrusted_ingested(self, session_id: str) -> None:
        state = self.get_or_create_session(session_id)
        state.untrusted_ingested = True

    def set_turn0_prompt(self, session_id: str, prompt: str) -> None:
        state = self.get_or_create_session(session_id)
        if not state.turn0_prompt and prompt:
            state.turn0_prompt = prompt

    def record_sensitive_tokens(self, session_id: str, tokens: set[str]) -> None:
        state = self.get_or_create_session(session_id)
        state.sensitive_read = True
        state.sensitive_tokens.update(t for t in tokens if t)


class BaseAuditSink(ABC):
    """Abstract interface for recording every guard decision."""

    @abstractmethod
    def emit(self, record: DecisionRecord) -> None:
        """Persist or forward a single DecisionRecord."""


class InMemoryAuditSink(BaseAuditSink):
    """Keeps decision records in a Python list for fast inspection in tests."""

    def __init__(self) -> None:
        self.records: list[DecisionRecord] = []

    def emit(self, record: DecisionRecord) -> None:
        self.records.append(record)


class JSONLAuditSink(BaseAuditSink):
    """Appends one JSON object per line to a local `.jsonl` audit log file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, record: DecisionRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")
