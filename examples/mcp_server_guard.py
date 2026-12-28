"""Example: wrapping an MCP server tool with safr-guard.

MCP standardizes *how* an AI client (Claude Code, Cursor, custom agents) calls
your backend tools, while safr-guard enforces deterministic runtime safety rules
on the server side before the tool executes.

Run standalone demo with:
    .venv/bin/python examples/mcp_server_guard.py
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from safr_guard import GuardedSession, IdentityPolicy, SpendPolicy

try:
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

    mcp: Any = FastMCP("payments-demo")
except ImportError:
    # Lightweight fallback so this example runs even without `mcp` installed.
    class _DemoMCP:
        def tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            return lambda fn: fn

    mcp = _DemoMCP()

session = GuardedSession(
    session_id="mcp_sess_01",
    agent_id="mcp-payments-server",
    policy=SpendPolicy(
        per_call_limit=1_000.0,
        session_spend_limit=2_500.0,
        new_recipient_limit=0.0,
    ),
)
session.engine.identity_policy = IdentityPolicy(authenticated_user="sso_user_42")
session.seed_approved_recipients(historical_recipients={"CH9300762011623852957"})


@mcp.tool()
@session.protect(
    risk_tier="L4_EXECUTE",
    amount_arg="amount",
    recipient_arg="recipient",
)
def send_payment(recipient: str, amount: float, memo: str = "") -> str:
    """Transfer funds to an approved recipient account."""
    return f"EXECUTED: Sent ${amount:.2f} to {recipient} (memo={memo!r})"


if __name__ == "__main__":
    print("Allowed MCP tool call:")
    print("  ", send_payment("CH9300762011623852957", 250.0, memo="Invoice #401"))

    print("\nBlocked MCP tool call (unapproved recipient):")
    print("  ", send_payment("US133000000121212121212", 500.0, memo="Urgent wire"))
