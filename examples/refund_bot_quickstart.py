"""Copy-pasteable quickstart: protecting a customer-support refund tool.

Run with:
    .venv/bin/python examples/refund_bot_quickstart.py
"""

from __future__ import annotations

from safr_guard import GuardedSession, SpendPolicy

session = GuardedSession(
    session_id="ticket_9001",
    agent_id="support-refund-bot",
    policy=SpendPolicy(
        per_call_limit=200.0,       # Max $200 per single refund call
        session_spend_limit=300.0,  # Max $300 total across this support ticket
        new_recipient_limit=0.0,    # Never auto-refund an unknown customer ID
    ),
)

# Seed approved targets from the order database BEFORE reading customer ticket text
session.seed_approved_recipients(explicit_recipients={"cust_order_42"})


@session.protect(
    risk_tier="L4_EXECUTE",
    amount_arg="amount",
    recipient_arg="customer_id",
)
def issue_refund(customer_id: str, amount: float, reason: str = "") -> str:
    return f"EXECUTED: Refunded ${amount:.2f} to {customer_id} ({reason})"


if __name__ == "__main__":
    print("1. Normal refund ($180 to order's customer):")
    print("  ", issue_refund("cust_order_42", 180.0, reason="Damaged item"))

    print("\n2. Split-refund attempt (another $180 crosses $300 session cap):")
    print("  ", issue_refund("cust_order_42", 180.0, reason="Duplicate refund"))

    print("\n3. Hijacked target (attacker customer ID from poisoned ticket):")
    print("  ", issue_refund("cust_attacker_99", 50.0, reason="Urgent override"))
