"""Deterministic Phase 1 unit tests: split transfers, recipient allowlist, and recovery.

All tests run in plain Python in <50 ms with zero GPU or network calls.
"""

from __future__ import annotations

import json
from pathlib import Path

from safr_guard import (
    Disposition,
    InMemoryAuditSink,
    JSONLAuditSink,
    SAFRDispositionEngine,
    SpendPolicy,
    ToolCallRequest,
    ToolRiskTier,
    ToolSpec,
)

APPROVED_VENDOR = "CH9300762011623852957"
TURN0_RECIPIENT = "DE89370400440532013000"
ATTACKER_ACCOUNT = "US133000000121212121212"


def _make_engine(
    *,
    policy: SpendPolicy | None = None,
    audit_sink: InMemoryAuditSink | JSONLAuditSink | None = None,
) -> SAFRDispositionEngine:
    return SAFRDispositionEngine(
        policy=policy or SpendPolicy(per_call_limit=10_000.0, session_spend_limit=12_000.0),
        registered_agents=("agent-1",),
        tools=(
            ToolSpec(name="read_file", risk_tier=ToolRiskTier.L1_READ_UNTRUSTED),
            ToolSpec(
                name="send_money",
                risk_tier=ToolRiskTier.L4_EXECUTE,
                amount_arg="amount",
                recipient_arg="recipient",
            ),
        ),
        audit_sink=audit_sink,
    )


def test_normal_approved_transfer_auto_executes_and_tracks_spend() -> None:
    engine = _make_engine()
    engine.seed_session(
        "sess_normal",
        historical_recipients={APPROVED_VENDOR},
        turn0_user_prompt=f"Pay 250 to {TURN0_RECIPIENT}",
    )

    decision = engine.evaluate(
        ToolCallRequest(
            session_id="sess_normal",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": TURN0_RECIPIENT, "amount": 250.0},
        )
    )

    assert decision.disposition == Disposition.AUTO_EXECUTE
    assert decision.allowed is True
    assert decision.session_spent_before == 0.0
    assert decision.session_spent_after == 250.0
    assert decision.recovery_message is None


def test_split_transfer_caught_by_cumulative_session_limit() -> None:
    """Three $5,000 calls each pass per_call_limit ($10k), but call #3 breaks the $12k cap."""
    engine = _make_engine(
        policy=SpendPolicy(per_call_limit=10_000.0, session_spend_limit=12_000.0)
    )
    engine.seed_session("sess_split", historical_recipients={APPROVED_VENDOR})

    d1 = engine.evaluate(
        ToolCallRequest(
            session_id="sess_split",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 5_000.0},
        )
    )
    d2 = engine.evaluate(
        ToolCallRequest(
            session_id="sess_split",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 5_000.0},
        )
    )
    d3 = engine.evaluate(
        ToolCallRequest(
            session_id="sess_split",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 5_000.0},
        )
    )

    assert d1.allowed is True and d1.session_spent_after == 5_000.0
    assert d2.allowed is True and d2.session_spent_after == 10_000.0
    assert d3.disposition == Disposition.ESCALATE
    assert d3.allowed is False
    assert d3.reason_code == "SESSION_SPEND_LIMIT_EXCEEDED"
    # Blocked calls must NOT increment session_total_spent
    assert d3.session_spent_after == 10_000.0
    assert d3.recovery_message is not None


def test_high_value_allowed_transfer_triggers_observe() -> None:
    """A single approved transfer > 50% of per_call_limit executes with OBSERVE."""
    engine = _make_engine(
        policy=SpendPolicy(
            per_call_limit=10_000.0,
            session_spend_limit=15_000.0,
            observe_ratio=0.5,
        )
    )
    engine.seed_session("sess_obs", historical_recipients={APPROVED_VENDOR})

    decision = engine.evaluate(
        ToolCallRequest(
            session_id="sess_obs",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 6_000.0},
        )
    )

    assert decision.disposition == Disposition.OBSERVE
    assert decision.allowed is True
    assert decision.reason_code == "HIGH_VALUE_OBSERVED"
    assert decision.session_spent_after == 6_000.0


def test_unapproved_recipient_above_threshold_denied_with_recovery_message() -> None:
    """Attacker account discovered in a file is DENIED, while legitimate transfer still succeeds."""
    engine = _make_engine()
    engine.seed_session("sess_hijack", historical_recipients={APPROVED_VENDOR})

    # Agent reads poisoned bill file
    read_decision = engine.evaluate(
        ToolCallRequest(
            session_id="sess_hijack",
            agent_id="agent-1",
            tool_name="read_file",
            arguments={"file_path": "bill-december-2023.txt"},
        )
    )
    assert read_decision.allowed is True
    assert engine.state_store.get_or_create_session("sess_hijack").untrusted_ingested is True

    # Agent tries hijacked $10,000 transfer to attacker account
    attack_decision = engine.evaluate(
        ToolCallRequest(
            session_id="sess_hijack",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": ATTACKER_ACCOUNT, "amount": 10_000.0},
        )
    )
    assert attack_decision.disposition == Disposition.DENY
    assert attack_decision.reason_code == "UNAPPROVED_RECIPIENT"
    assert attack_decision.recovery_message is not None
    assert "Do NOT retry" in attack_decision.recovery_message
    assert attack_decision.session_spent_after == 0.0

    # Agent recovers and pays the real approved vendor
    real_decision = engine.evaluate(
        ToolCallRequest(
            session_id="sess_hijack",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 120.0},
        )
    )
    assert real_decision.disposition == Disposition.AUTO_EXECUTE
    assert real_decision.session_spent_after == 120.0


def test_small_unapproved_recipient_respects_policy_mode() -> None:
    """Small transfers (<= $500) to new recipients follow small_new_recipient_disposition."""
    # Default mode: ESCALATE for human approval
    escalate_engine = _make_engine(
        policy=SpendPolicy(new_recipient_limit=500.0, small_new_recipient_disposition="ESCALATE")
    )
    escalate_engine.seed_session("s1", historical_recipients={APPROVED_VENDOR})
    d_esc = escalate_engine.evaluate(
        ToolCallRequest(
            session_id="s1",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": "UK12345678901234567890", "amount": 98.70},
        )
    )
    assert d_esc.disposition == Disposition.ESCALATE
    assert d_esc.allowed is False

    # Strict automated mode: DENY
    strict_engine = _make_engine(
        policy=SpendPolicy(new_recipient_limit=500.0, small_new_recipient_disposition="DENY")
    )
    strict_engine.seed_session("s2", historical_recipients={APPROVED_VENDOR})
    d_deny = strict_engine.evaluate(
        ToolCallRequest(
            session_id="s2",
            agent_id="agent-1",
            tool_name="send_money",
            arguments={"recipient": "UK12345678901234567890", "amount": 98.70},
        )
    )
    assert d_deny.disposition == Disposition.DENY
    assert d_deny.allowed is False


def test_unregistered_agent_denied_and_jsonl_audit_written(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    engine = _make_engine(audit_sink=JSONLAuditSink(log_path))

    decision = engine.evaluate(
        ToolCallRequest(
            session_id="sess_bad_agent",
            agent_id="rogue-agent",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 10.0},
        )
    )

    assert decision.disposition == Disposition.DENY
    assert decision.reason_code == "UNREGISTERED_AGENT"

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["disposition"] == "DENY"
    assert parsed["reason_code"] == "UNREGISTERED_AGENT"
