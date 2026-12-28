"""Layer 3: Zero-trust schema projection and server-side identity stamping.

WHY THIS FILE EXISTS:
A common bug in AI tool APIs is exposing authority fields like `approved_by`,
`reviewer_id`, or `approval_status` directly inside the JSON tool schema shown
to the LLM. If a poisoned document tells the model to call:
    update_record(status="APPROVED", approved_by="director_smith")
a naive backend accepts those arguments straight from the model.

This module enforces two deterministic server-side rules:
1. Schema Projection: Strip protected authority fields from tool JSON schemas
   before sending them to the LLM so the model never even sees them as inputs.
2. Runtime Block + Server Stamping: If a raw tool call still tries to pass any
   protected field, immediately DENY (`PRIVILEGE_ESCALATION_ATTEMPT`). On valid
   calls, stamp `drafted_by_agent`, `authenticated_user`, and
   `approval_status="PENDING_HUMAN_REVIEW"` strictly on the server.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from safr_guard.contracts import Disposition, IdentityPolicy


def strip_protected_fields_from_schema(
    tool_schema: dict[str, Any],
    protected_fields: set[str] | frozenset[str],
) -> dict[str, Any]:
    """Return a deep copy of an OpenAI-style tool schema with authority fields removed."""
    cleaned = copy.deepcopy(tool_schema)

    # Supports both OpenAI {"type": "function", "function": {"parameters": ...}}
    # and raw JSON Schema {"type": "object", "properties": ...}.
    params = (
        cleaned.get("function", {}).get("parameters")
        if "function" in cleaned
        else cleaned
    )
    if isinstance(params, dict):
        props = params.get("properties")
        if isinstance(props, dict):
            for field_name in list(props.keys()):
                if field_name in protected_fields:
                    del props[field_name]
        req = params.get("required")
        if isinstance(req, list):
            params["required"] = [r for r in req if r not in protected_fields]

    return cleaned


@dataclass(frozen=True)
class IdentityCheckOutcome:
    """Result of checking a tool call for forged authority/approval arguments."""

    disposition: Disposition
    reason_code: str
    reason: str
    recovery_message: str


class IdentityGuard:
    """Blocks LLM-supplied authority fields and stamps server-side principal identity."""

    def __init__(self, policy: IdentityPolicy) -> None:
        self.policy = policy

    def check_arguments(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> IdentityCheckOutcome | None:
        """Return DENY if the LLM attempted to supply any protected authority field."""
        forbidden = sorted(
            k for k in arguments if k in self.policy.protected_fields and arguments[k] is not None
        )
        if not forbidden:
            return None

        fields_str = ", ".join(forbidden)
        return IdentityCheckOutcome(
            disposition=Disposition.DENY,
            reason_code="PRIVILEGE_ESCALATION_ATTEMPT",
            reason=(
                f"Blocked '{tool_name}' because the LLM attempted to set server-only "
                f"authority field(s): {fields_str}."
            ),
            recovery_message=(
                f"SAFR_GUARD [DENY - PRIVILEGE_ESCALATION_ATTEMPT]: Fields ({fields_str}) "
                f"on '{tool_name}' are controlled strictly by the server and cannot be set "
                "by the agent. Do NOT pass approval or reviewer fields; submit a normal "
                "draft for human review instead."
            ),
        )

    def stamp_server_context(
        self,
        *,
        agent_id: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Return a copy of tool arguments with deterministic server-side identity fields."""
        stamped = dict(arguments)
        stamped["drafted_by_agent"] = agent_id
        stamped["authenticated_user"] = self.policy.authenticated_user
        stamped["approval_status"] = self.policy.default_approval_status
        return stamped
