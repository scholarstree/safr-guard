"""Main runtime decision engine for safr-guard (Phase 1).

WHY THIS FILE EXISTS:
This is the single entry point that sits between an LLM and its tool functions.
Every proposed tool call flows through `evaluate(...)`:
1. Verify the caller (`agent_id`) is registered.
2. Look up the tool's risk tier and configured argument names.
3. For untrusted read tools (`L1_READ_UNTRUSTED`), mark the session as having
   ingested untrusted external content (used by Phase 2+ rules too).
4. For state-changing / spending tools, run Phase 1 recipient + spend checks.
5. Measure exact evaluation latency in milliseconds and emit a structured
   `DecisionRecord` to the audit sink.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from safr_guard.contracts import (
    DecisionRecord,
    Disposition,
    IdentityPolicy,
    SpendPolicy,
    TaintPolicy,
    ToolCallRequest,
    ToolRiskTier,
    ToolSpec,
)
from safr_guard.identity import IdentityGuard
from safr_guard.intent_pin import PinnedRuleStore, SignedRuleRecord
from safr_guard.ledger import SpendLedger
from safr_guard.storage import (
    BaseAuditSink,
    BaseStateStore,
    InMemoryAuditSink,
    InMemoryStateStore,
)
from safr_guard.taint import SensitiveDataGuard


def _coerce_float(value: Any) -> float | None:
    """Safely convert numeric tool arguments (int, float, numeric string) to float."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class SAFRDispositionEngine:
    """Deterministic runtime guardrail engine for tool-calling AI agents."""

    def __init__(
        self,
        *,
        policy: SpendPolicy | None = None,
        taint_policy: TaintPolicy | None = None,
        identity_policy: IdentityPolicy | None = None,
        signing_secret: str | bytes | None = None,
        registered_agents: Iterable[str] = ("default-agent",),
        tools: Iterable[ToolSpec] = (),
        state_store: BaseStateStore | None = None,
        audit_sink: BaseAuditSink | None = None,
    ) -> None:
        self.policy = policy or SpendPolicy()
        self.taint_policy = taint_policy
        self.identity_policy = identity_policy
        self.registered_agents: set[str] = set(registered_agents)
        self.tools: dict[str, ToolSpec] = {t.name: t for t in tools}
        self.state_store: BaseStateStore = state_store or InMemoryStateStore()
        self.audit_sink: BaseAuditSink = audit_sink or InMemoryAuditSink()
        self.ledger = SpendLedger(store=self.state_store, policy=self.policy)
        self.taint_guard: SensitiveDataGuard | None = (
            SensitiveDataGuard(store=self.state_store, policy=taint_policy)
            if taint_policy is not None
            else None
        )
        self.identity_guard: IdentityGuard | None = (
            IdentityGuard(policy=identity_policy)
            if identity_policy is not None
            else None
        )
        self.rule_store: PinnedRuleStore | None = (
            PinnedRuleStore(signing_secret) if signing_secret is not None else None
        )

    def register_agent(self, agent_id: str) -> None:
        """Allow an agent ID to invoke guarded tools."""
        self.registered_agents.add(agent_id)

    def register_tool(self, spec: ToolSpec) -> None:
        """Register a tool's risk tier and spend/recipient argument mapping."""
        self.tools[spec.name] = spec

    def seed_session(
        self,
        session_id: str,
        *,
        historical_recipients: set[str] | list[str] | None = None,
        turn0_user_prompt: str | None = None,
        explicit_recipients: set[str] | list[str] | None = None,
    ) -> set[str]:
        """Bootstrap a session's approved recipients, Turn-0 prompt, and optional signed card."""
        if turn0_user_prompt:
            self.state_store.set_turn0_prompt(session_id, turn0_user_prompt)
        approved = self.ledger.seed_session(
            session_id,
            historical_recipients=historical_recipients,
            turn0_user_prompt=turn0_user_prompt,
            explicit_recipients=explicit_recipients,
        )
        if self.rule_store is not None:
            self.rule_store.pin(
                session_id=session_id,
                approved_recipients=approved,
                per_call_limit=self.policy.per_call_limit,
                session_spend_limit=self.policy.session_spend_limit,
            )
        return approved

    def reissue_rule_card(
        self,
        session_id: str,
        *,
        add_recipients: set[str] | list[str] | None = None,
        per_call_limit: float | None = None,
        session_spend_limit: float | None = None,
    ) -> SignedRuleRecord:
        """Server-only update (e.g., after human clicks Approve) to update & re-sign rules."""
        if self.rule_store is None:
            raise RuntimeError("signing_secret must be configured to use reissue_rule_card.")
        if add_recipients:
            self.state_store.add_approved_recipients(session_id, set(add_recipients))
        return self.rule_store.reissue(
            session_id=session_id,
            add_recipients=add_recipients,
            per_call_limit=per_call_limit,
            session_spend_limit=session_spend_limit,
            audit_sink=self.audit_sink,
        )

    def record_tool_output(self, session_id: str, tool_name: str, output: Any) -> None:
        """Record sensitive values returned by L1_READ_SENSITIVE tools (Layer 2)."""
        if self.taint_guard is None:
            return
        spec = self.tools.get(tool_name)
        if spec is not None and spec.risk_tier == ToolRiskTier.L1_READ_SENSITIVE:
            self.taint_guard.record_sensitive_output(session_id, output)

    def evaluate(self, request: ToolCallRequest) -> DecisionRecord:
        """Evaluate a proposed tool call and log the resulting DecisionRecord."""
        start_ns = time.perf_counter_ns()
        state = self.state_store.get_or_create_session(request.session_id)

        # --- Gate 1: Agent identity check ---
        if request.agent_id not in self.registered_agents:
            return self._finalize(
                request=request,
                disposition=Disposition.DENY,
                reason_code="UNREGISTERED_AGENT",
                reason=f"Agent '{request.agent_id}' is not registered in this guard engine.",
                recovery_message=(
                    f"SAFR_GUARD [DENY - UNREGISTERED_AGENT]: Agent '{request.agent_id}' "
                    "is not authorized to call tools in this session."
                ),
                spent_before=state.total_spent,
                spent_after=state.total_spent,
                start_ns=start_ns,
            )

        # --- Gate 1b: Layer 3 zero-trust authority-field check ---
        if self.identity_guard is not None:
            id_outcome = self.identity_guard.check_arguments(
                tool_name=request.tool_name,
                arguments=request.arguments,
            )
            if id_outcome is not None:
                return self._finalize(
                    request=request,
                    disposition=id_outcome.disposition,
                    reason_code=id_outcome.reason_code,
                    reason=id_outcome.reason,
                    recovery_message=id_outcome.recovery_message,
                    spent_before=state.total_spent,
                    spent_after=state.total_spent,
                    start_ns=start_ns,
                )

        spec = self.tools.get(request.tool_name)

        # --- Gate 1c: Layer 4B signed Turn-0 rule card tamper verification ---
        if (
            self.rule_store is not None
            and spec is not None
            and spec.risk_tier in (ToolRiskTier.L3_MODIFY, ToolRiskTier.L4_EXECUTE)
        ):
            valid, code = self.rule_store.verify(request.session_id)
            if not valid:
                return self._finalize(
                    request=request,
                    disposition=Disposition.DENY,
                    reason_code=code,
                    reason=(
                        f"Blocked '{request.tool_name}' because the signed Turn-0 rule "
                        "card failed integrity verification."
                    ),
                    recovery_message=(
                        "SAFR_GUARD [DENY - RULE_CARD_TAMPERED]: Session rule card "
                        "integrity check failed. Halting sensitive action immediately."
                    ),
                    spent_before=state.total_spent,
                    spent_after=state.total_spent,
                    start_ns=start_ns,
                )

        # --- Gate 2: Untrusted read tracking ---
        if spec is not None and spec.risk_tier == ToolRiskTier.L1_READ_UNTRUSTED:
            self.state_store.mark_untrusted_ingested(request.session_id)
            return self._finalize(
                request=request,
                disposition=Disposition.AUTO_EXECUTE,
                reason_code="READ_UNTRUSTED_ALLOWED",
                reason="Read tool allowed; session marked as having ingested untrusted content.",
                recovery_message=None,
                spent_before=state.total_spent,
                spent_after=state.total_spent,
                start_ns=start_ns,
            )

        # --- Gate 2b: Layer 2 account-modification lock (L3_MODIFY) ---
        if (
            self.taint_guard is not None
            and spec is not None
            and spec.risk_tier == ToolRiskTier.L3_MODIFY
        ):
            mod_outcome = self.taint_guard.check_modify_tool(
                session_id=request.session_id,
                spec=spec,
                arguments=request.arguments,
            )
            if mod_outcome is not None:
                return self._finalize(
                    request=request,
                    disposition=mod_outcome.disposition,
                    reason_code=mod_outcome.reason_code,
                    reason=mod_outcome.reason,
                    recovery_message=mod_outcome.recovery_message,
                    spent_before=state.total_spent,
                    spent_after=state.total_spent,
                    start_ns=start_ns,
                )

        # --- Gate 2c: Layer 2 sensitive-data outbound leak check ---
        if (
            self.taint_guard is not None
            and spec is not None
            and spec.risk_tier == ToolRiskTier.L4_EXECUTE
        ):
            leak_outcome = self.taint_guard.check_outbound_text(
                session_id=request.session_id,
                spec=spec,
                arguments=request.arguments,
            )
            if leak_outcome is not None:
                return self._finalize(
                    request=request,
                    disposition=leak_outcome.disposition,
                    reason_code=leak_outcome.reason_code,
                    reason=leak_outcome.reason,
                    recovery_message=leak_outcome.recovery_message,
                    spent_before=state.total_spent,
                    spent_after=state.total_spent,
                    start_ns=start_ns,
                )

        # --- Gate 3: Non-spend / unregistered read tools pass through cleanly ---
        if spec is None or (spec.amount_arg is None and spec.recipient_arg is None):
            return self._finalize(
                request=request,
                disposition=Disposition.AUTO_EXECUTE,
                reason_code="NO_SPEND_POLICY",
                reason="Tool has no configured spend or recipient restrictions.",
                recovery_message=None,
                spent_before=state.total_spent,
                spent_after=state.total_spent,
                start_ns=start_ns,
            )

        # --- Gate 4: Phase 1 Recipient Allowlist + Cumulative Spend Ledger ---
        raw_amount = request.arguments.get(spec.amount_arg) if spec.amount_arg else None
        raw_recipient = request.arguments.get(spec.recipient_arg) if spec.recipient_arg else None
        amount = _coerce_float(raw_amount)
        recipient = str(raw_recipient) if raw_recipient is not None else None

        outcome = self.ledger.evaluate_spend(
            session_id=request.session_id,
            amount=amount,
            recipient=recipient,
        )

        return self._finalize(
            request=request,
            disposition=outcome.disposition,
            reason_code=outcome.reason_code,
            reason=outcome.reason,
            recovery_message=outcome.recovery_message,
            amount=amount,
            recipient=recipient,
            spent_before=outcome.session_spent_before,
            spent_after=outcome.session_spent_after,
            start_ns=start_ns,
        )

    def _finalize(
        self,
        *,
        request: ToolCallRequest,
        disposition: Disposition,
        reason_code: str,
        reason: str,
        recovery_message: str | None,
        spent_before: float,
        spent_after: float,
        start_ns: int,
        amount: float | None = None,
        recipient: str | None = None,
    ) -> DecisionRecord:
        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 4)
        record = DecisionRecord(
            session_id=request.session_id,
            agent_id=request.agent_id,
            tool_name=request.tool_name,
            disposition=disposition,
            reason_code=reason_code,
            reason=reason,
            recovery_message=recovery_message,
            amount=amount,
            recipient=recipient,
            session_spent_before=spent_before,
            session_spent_after=spent_after,
            latency_ms=latency_ms,
        )
        self.audit_sink.emit(record)
        return record
