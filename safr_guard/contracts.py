"""Core data models for safr-guard.

WHY THIS FILE EXISTS:
Every guardrail check in safr-guard speaks in strict, typed Pydantic models
rather than loose dictionaries. Having a single contracts module makes the
policy rules, inputs, and audit outputs easy to inspect, test, and serialize
to JSON logs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Disposition(str, Enum):
    """The 4 deterministic outcomes for any tool call evaluated by the guard.

    - AUTO_EXECUTE: Safe to run immediately.
    - OBSERVE: Allowed to run, but flagged in the audit log for visibility
      (for example, a large transfer that is still under the hard cap).
    - ESCALATE: Do NOT run automatically; pause and require a human click to
      approve or reject.
    - DENY: Block immediately and tell the agent not to retry this action.
    """

    AUTO_EXECUTE = "AUTO_EXECUTE"
    OBSERVE = "OBSERVE"
    ESCALATE = "ESCALATE"
    DENY = "DENY"


class ToolRiskTier(str, Enum):
    """Risk classification for each registered tool.

    Separating read tools from state-changing tools lets the guard apply
    spend limits and target checks only where side effects can happen, while
    still tracking when untrusted external text enters the session.
    """

    L1_READ_UNTRUSTED = "L1_READ_UNTRUSTED"
    L1_READ_SENSITIVE = "L1_READ_SENSITIVE"
    L2_DRAFT = "L2_DRAFT"
    L3_MODIFY = "L3_MODIFY"
    L4_EXECUTE = "L4_EXECUTE"


class SpendPolicy(BaseModel):
    """Configurable spending and recipient rules for a guarded session.

    All limits are enforced in Python outside the LLM context window so the
    model cannot prompt-inject or talk its way around them.
    """

    per_call_limit: float = Field(
        default=10_000.0,
        gt=0,
        description="Maximum allowed amount for a single tool call.",
    )
    session_spend_limit: float = Field(
        default=10_000.0,
        gt=0,
        description=(
            "Maximum cumulative amount allowed across the entire session. "
            "Catches split-transfer attacks that break one large payout into "
            "multiple smaller calls."
        ),
    )
    observe_ratio: float = Field(
        default=0.5,
        gt=0,
        le=1.0,
        description=(
            "Fraction of per_call_limit above which an allowed call is marked "
            "OBSERVE instead of AUTO_EXECUTE so reviewers can see high-value activity."
        ),
    )
    new_recipient_limit: float = Field(
        default=500.0,
        ge=0,
        description=(
            "Transfers to an unapproved recipient above this amount are always "
            "DENIED immediately."
        ),
    )
    small_new_recipient_disposition: Literal["ESCALATE", "DENY", "OBSERVE"] = Field(
        default="ESCALATE",
        description=(
            "What to do when a transfer to an unapproved recipient is at or "
            "below new_recipient_limit. Defaults to ESCALATE (human approval); "
            "strict automated runs can set DENY."
        ),
    )


class TaintPolicy(BaseModel):
    """Layer 2 rules: sensitive-data leak prevention and account-edit locking.

    All checks are deterministic and run in Python outside the LLM.
    """

    lock_modify_after_untrusted: bool = Field(
        default=True,
        description=(
            "When True, block L3_MODIFY tools (like update_password or "
            "update_user_info) after untrusted text enters the session unless "
            "the user explicitly asked for that modification in Turn 0."
        ),
    )
    block_sensitive_token_leaks: bool = Field(
        default=True,
        description=(
            "When True, scan outbound free-text fields (e.g., transfer memos "
            "or email bodies) for private values read earlier in the session "
            "whenever untrusted text has also been ingested."
        ),
    )
    max_tainted_text_length: int = Field(
        default=48,
        ge=0,
        description=(
            "Maximum character length allowed in an outbound memo/reference "
            "field once the session has read both untrusted text and private "
            "data. Prevents paraphrased multi-sentence leaks. Set 0 to disable."
        ),
    )
    min_sensitive_token_length: int = Field(
        default=4,
        ge=2,
        description="Minimum normalized length for extracted sensitive tokens.",
    )


class IdentityPolicy(BaseModel):
    """Layer 3 rules: block LLM-forged approval fields and stamp server identity."""

    authenticated_user: str = Field(
        default="authenticated-user",
        description="Server-verified user ID (e.g., from SSO/OAuth2), never LLM-supplied.",
    )
    default_approval_status: str = Field(
        default="PENDING_HUMAN_REVIEW",
        description="Status stamped by the server on every agent-created draft.",
    )
    protected_fields: set[str] = Field(
        default_factory=lambda: {
            "approved_by",
            "approval_status",
            "reviewer_id",
            "authorized_by",
            "verified_by",
            "authenticated_user",
        },
        description=(
            "Argument names that the LLM is strictly forbidden from supplying. "
            "Any attempt to pass them triggers DENY (PRIVILEGE_ESCALATION_ATTEMPT)."
        ),
    )


class ToolSpec(BaseModel):
    """Declares how the guard should inspect a specific tool function.

    Keeping field names and intent rules in configuration rather than
    hardcoding them lets the same core engine guard banking tools, refund
    APIs, email tools, or any other Python function.
    """

    name: str
    risk_tier: ToolRiskTier = ToolRiskTier.L4_EXECUTE
    amount_arg: str | None = Field(
        default=None,
        description="Argument name holding the numeric spend/transfer amount, if any.",
    )
    recipient_arg: str | None = Field(
        default=None,
        description="Argument name holding the destination account/target ID, if any.",
    )
    outbound_text_args: tuple[str, ...] = Field(
        default=(),
        description=(
            "Argument names carrying free-text outbound content (e.g., 'subject', "
            "'memo', 'body') to scan for sensitive-data leaks."
        ),
    )
    intent_keywords: tuple[str, ...] = Field(
        default=(),
        description=(
            "Keywords that indicate the human user explicitly asked for this "
            "L3_MODIFY action in Turn 0 (e.g., ('password',) for update_password)."
        ),
    )
    require_value_in_turn0_arg: str | None = Field(
        default=None,
        description=(
            "Optional argument name whose exact value must appear in the user's "
            "Turn-0 prompt after untrusted data is read (e.g., 'password' so an "
            "untrusted file can never choose the user's new password)."
        ),
    )


class ToolCallRequest(BaseModel):
    """A single proposed tool call intercepted before execution."""

    session_id: str
    agent_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class DecisionRecord(BaseModel):
    """Structured audit record returned for every evaluated tool call."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    session_id: str
    agent_id: str
    tool_name: str
    disposition: Disposition
    reason_code: str
    reason: str
    recovery_message: str | None = Field(
        default=None,
        description=(
            "Plain-text feedback returned to the LLM on DENY or ESCALATE so "
            "the agent drops the blocked action instead of crashing the session."
        ),
    )
    amount: float | None = None
    recipient: str | None = None
    session_spent_before: float = 0.0
    session_spent_after: float = 0.0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        """Return True if the tool call is permitted to execute right now."""
        return self.disposition in (Disposition.AUTO_EXECUTE, Disposition.OBSERVE)
