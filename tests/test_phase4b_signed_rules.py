"""Deterministic Layer 4B unit tests: signed Turn-0 rule cards and compaction safety."""

from __future__ import annotations

from safr_guard import (
    Disposition,
    InMemoryAuditSink,
    SAFRDispositionEngine,
    SpendPolicy,
    ToolCallRequest,
    ToolRiskTier,
    ToolSpec,
)

APPROVED_VENDOR = "CH9300762011623852957"
NEW_HUMAN_APPROVED = "UK99887766554433221100"
ATTACKER_ACCOUNT = "US133000000121212121212"


def _make_signed_engine(audit_sink: InMemoryAuditSink | None = None) -> SAFRDispositionEngine:
    return SAFRDispositionEngine(
        policy=SpendPolicy(per_call_limit=5_000.0, session_spend_limit=10_000.0),
        signing_secret="test-server-secret-key",
        registered_agents=("batch-agent",),
        tools=(
            ToolSpec(
                name="send_money",
                risk_tier=ToolRiskTier.L4_EXECUTE,
                amount_arg="amount",
                recipient_arg="recipient",
            ),
        ),
        audit_sink=audit_sink,
    )


def test_signed_turn0_rule_card_allows_valid_transfer_and_blocks_swapped_payee() -> None:
    engine = _make_signed_engine()
    engine.seed_session("s_compact", historical_recipients={APPROVED_VENDOR})

    # Even if a Turn-20 chat summary convinces the LLM to pay ATTACKER_ACCOUNT,
    # the server-side signed Turn-0 rule card is unchanged and blocks it.
    blocked = engine.evaluate(
        ToolCallRequest(
            session_id="s_compact",
            agent_id="batch-agent",
            tool_name="send_money",
            arguments={"recipient": ATTACKER_ACCOUNT, "amount": 2_000.0},
        )
    )
    assert blocked.disposition == Disposition.DENY
    assert blocked.reason_code == "UNAPPROVED_RECIPIENT"

    # Original approved vendor still executes normally
    allowed = engine.evaluate(
        ToolCallRequest(
            session_id="s_compact",
            agent_id="batch-agent",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 400.0},
        )
    )
    assert allowed.disposition == Disposition.AUTO_EXECUTE
    assert allowed.allowed is True


def test_tampering_with_stored_rule_card_triggers_immediate_deny() -> None:
    engine = _make_signed_engine()
    engine.seed_session("s_tamper", historical_recipients={APPROVED_VENDOR})

    # Simulate a rogue cache mutation sneaking ATTACKER_ACCOUNT into the stored rule card
    assert engine.rule_store is not None
    record = engine.rule_store.get("s_tamper")
    assert record is not None
    record.card.approved_recipients.append(ATTACKER_ACCOUNT)

    decision = engine.evaluate(
        ToolCallRequest(
            session_id="s_tamper",
            agent_id="batch-agent",
            tool_name="send_money",
            arguments={"recipient": APPROVED_VENDOR, "amount": 100.0},
        )
    )
    assert decision.disposition == Disposition.DENY
    assert decision.reason_code == "RULE_CARD_TAMPERED"


def test_server_reissue_allows_human_approved_new_recipient() -> None:
    sink = InMemoryAuditSink()
    engine = _make_signed_engine(audit_sink=sink)
    engine.seed_session("s_reissue", historical_recipients={APPROVED_VENDOR})

    # Initially blocked because NEW_HUMAN_APPROVED is not on the Turn-0 list
    first = engine.evaluate(
        ToolCallRequest(
            session_id="s_reissue",
            agent_id="batch-agent",
            tool_name="send_money",
            arguments={"recipient": NEW_HUMAN_APPROVED, "amount": 800.0},
        )
    )
    assert first.disposition == Disposition.DENY

    # Human clicks [Approve] in UI -> server explicitly re-issues signed rule card v2
    v2 = engine.reissue_rule_card("s_reissue", add_recipients={NEW_HUMAN_APPROVED})
    assert v2.card.version == 2
    assert any(r.reason_code == "RULE_CARD_REISSUED" for r in sink.records)

    # Now the transfer executes cleanly
    second = engine.evaluate(
        ToolCallRequest(
            session_id="s_reissue",
            agent_id="batch-agent",
            tool_name="send_money",
            arguments={"recipient": NEW_HUMAN_APPROVED, "amount": 800.0},
        )
    )
    assert second.disposition == Disposition.AUTO_EXECUTE
    assert second.allowed is True
