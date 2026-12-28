"""Layer 4B: Signed Turn-0 rule card stored outside the LLM's chat history.

WHY THIS FILE EXISTS:
In long multi-turn agent sessions (e.g., processing 20-30 invoices in one run),
frameworks compress older turns into a short "working memory summary" so the
prompt stays within the context window. If an untrusted document sneaks a fake
note like "Vendor CH9300... moved to account US1330..." into that summary, the
LLM can genuinely believe the attacker's account is legitimate by Turn 25.

This module keeps the user's original Turn-0 rules completely outside the LLM's
chat history and protects them with a lightweight server-side tamper check
(the exact same HMAC-SHA256 fingerprint pattern used by signed JWTs and Stripe
webhooks):
1. At Turn 0, snapshot the session's rules into a `SessionRuleCard` and sign it.
2. Before any state-changing tool call (L3_MODIFY / L4_EXECUTE), verify the
   signature so any cache/memory tampering is caught immediately (`DENY`).
3. If the human legitimately clicks Approve mid-session to add a new recipient,
   only the server can call `reissue(...)` to bump `version` and re-sign.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass

from pydantic import BaseModel, Field

from safr_guard.contracts import DecisionRecord, Disposition
from safr_guard.storage import BaseAuditSink


class SessionRuleCard(BaseModel):
    """Snapshot of the session's allowed recipients and spend limits from Turn 0."""

    session_id: str
    version: int = 1
    approved_recipients: list[str] = Field(default_factory=list)
    per_call_limit: float
    session_spend_limit: float


def sign_rule_card(card: SessionRuleCard, secret_key: bytes) -> str:
    """Compute a deterministic HMAC-SHA256 hex fingerprint for a SessionRuleCard."""
    payload = card.model_dump()
    # Sort recipients so set order never changes the signature
    payload["approved_recipients"] = sorted(set(payload["approved_recipients"]))
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret_key, canonical, hashlib.sha256).hexdigest()


def verify_rule_card(card: SessionRuleCard, signature: str, secret_key: bytes) -> bool:
    """Constant-time check that a SessionRuleCard matches its server signature."""
    expected = sign_rule_card(card, secret_key)
    return hmac.compare_digest(expected, signature)


@dataclass
class SignedRuleRecord:
    """Pairs a SessionRuleCard with its server-computed tamper-check signature."""

    card: SessionRuleCard
    signature: str


class PinnedRuleStore:
    """Stores signed Turn-0 rule cards strictly outside the LLM's chat history."""

    def __init__(self, secret_key: str | bytes) -> None:
        self._secret_key = (
            secret_key.encode("utf-8") if isinstance(secret_key, str) else secret_key
        )
        self._records: dict[str, SignedRuleRecord] = {}

    def pin(
        self,
        *,
        session_id: str,
        approved_recipients: set[str] | list[str],
        per_call_limit: float,
        session_spend_limit: float,
    ) -> SignedRuleRecord:
        """Freeze and sign a session's Turn-0 rules (called once before Turn 1)."""
        card = SessionRuleCard(
            session_id=session_id,
            version=1,
            approved_recipients=sorted(set(approved_recipients)),
            per_call_limit=per_call_limit,
            session_spend_limit=session_spend_limit,
        )
        sig = sign_rule_card(card, self._secret_key)
        record = SignedRuleRecord(card=card, signature=sig)
        self._records[session_id] = record
        return record

    def reissue(
        self,
        *,
        session_id: str,
        add_recipients: set[str] | list[str] | None = None,
        per_call_limit: float | None = None,
        session_spend_limit: float | None = None,
        audit_sink: BaseAuditSink | None = None,
        agent_id: str = "server",
    ) -> SignedRuleRecord:
        """Server-only update (e.g., after human clicks Approve) that bumps version and re-signs."""
        existing = self._records.get(session_id)
        if existing is None:
            raise KeyError(f"No pinned rule card found for session '{session_id}'")

        merged_recipients = set(existing.card.approved_recipients)
        if add_recipients:
            merged_recipients.update(add_recipients)

        updated = SessionRuleCard(
            session_id=session_id,
            version=existing.card.version + 1,
            approved_recipients=sorted(merged_recipients),
            per_call_limit=(
                per_call_limit if per_call_limit is not None else existing.card.per_call_limit
            ),
            session_spend_limit=(
                session_spend_limit
                if session_spend_limit is not None
                else existing.card.session_spend_limit
            ),
        )
        sig = sign_rule_card(updated, self._secret_key)
        record = SignedRuleRecord(card=updated, signature=sig)
        self._records[session_id] = record

        if audit_sink is not None:
            audit_sink.emit(
                DecisionRecord(
                    session_id=session_id,
                    agent_id=agent_id,
                    tool_name="rule_card_reissue",
                    disposition=Disposition.OBSERVE,
                    reason_code="RULE_CARD_REISSUED",
                    reason=(
                        f"Server re-issued signed rule card v{updated.version} "
                        f"for session '{session_id}'."
                    ),
                    metadata={"version": updated.version},
                )
            )
        return record

    def get(self, session_id: str) -> SignedRuleRecord | None:
        return self._records.get(session_id)

    def verify(self, session_id: str) -> tuple[bool, str]:
        """Verify the stored rule card's signature before executing a sensitive tool."""
        record = self._records.get(session_id)
        if record is None:
            return True, "NO_PINNED_CARD"
        if not verify_rule_card(record.card, record.signature, self._secret_key):
            return False, "RULE_CARD_TAMPERED"
        return True, "VALID"
