"""Developer-friendly decorator API for guarding any Python tool function.

WHY THIS FILE EXISTS:
A guardrail library should be effortless to adopt in normal Python code without
requiring AgentDojo or any specific agent framework. Wrap any function with
`@session.protect(...)` and safr-guard intercepts calls automatically:

    session = GuardedSession(session_id="sess_1", agent_id="refund-bot")
    session.seed_approved_recipients(historical_recipients={"cust_123"})

    @session.protect(risk_tier="L4_EXECUTE", amount_arg="amount", recipient_arg="customer_id")
    def issue_refund(customer_id: str, amount: float) -> str:
        return f"Refunded {amount} to {customer_id}"
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from safr_guard.contracts import (
    DecisionRecord,
    SpendPolicy,
    ToolCallRequest,
    ToolRiskTier,
    ToolSpec,
)
from safr_guard.engine import SAFRDispositionEngine
from safr_guard.storage import BaseAuditSink, BaseStateStore

F = TypeVar("F", bound=Callable[..., Any])


class GuardBlockedError(PermissionError):
    """Optional exception raised when `raise_on_block=True` is requested."""

    def __init__(self, decision: DecisionRecord) -> None:
        self.decision = decision
        super().__init__(decision.recovery_message or decision.reason)


class GuardedSession:
    """Ergonomic wrapper binding a session_id and agent_id to a guard engine."""

    def __init__(
        self,
        *,
        session_id: str,
        agent_id: str = "default-agent",
        policy: SpendPolicy | None = None,
        engine: SAFRDispositionEngine | None = None,
        state_store: BaseStateStore | None = None,
        audit_sink: BaseAuditSink | None = None,
    ) -> None:
        self.session_id = session_id
        self.agent_id = agent_id
        if engine is not None:
            self.engine = engine
            self.engine.register_agent(agent_id)
        else:
            self.engine = SAFRDispositionEngine(
                policy=policy,
                registered_agents=(agent_id,),
                state_store=state_store,
                audit_sink=audit_sink,
            )
        self.last_decision: DecisionRecord | None = None

    def seed_approved_recipients(
        self,
        *,
        historical_recipients: set[str] | list[str] | None = None,
        turn0_user_prompt: str | None = None,
        explicit_recipients: set[str] | list[str] | None = None,
    ) -> set[str]:
        """Register trusted recipients before the session reads untrusted data."""
        return self.engine.seed_session(
            self.session_id,
            historical_recipients=historical_recipients,
            turn0_user_prompt=turn0_user_prompt,
            explicit_recipients=explicit_recipients,
        )

    def protect(
        self,
        *,
        risk_tier: ToolRiskTier | str = ToolRiskTier.L4_EXECUTE,
        amount_arg: str | None = None,
        recipient_arg: str | None = None,
        tool_name: str | None = None,
        raise_on_block: bool = False,
    ) -> Callable[[F], F]:
        """Decorator that guards a Python function with Phase 1 runtime checks.

        By default (`raise_on_block=False`), blocked calls return the structured
        `recovery_message` string instead of raising an exception, so LLM tool
        loops stay alive and can finish the user's legitimate task.
        """
        tier = ToolRiskTier(risk_tier) if isinstance(risk_tier, str) else risk_tier

        def decorator(func: F) -> F:
            resolved_name = tool_name or func.__name__
            sig = inspect.signature(func)

            self.engine.register_tool(
                ToolSpec(
                    name=resolved_name,
                    risk_tier=tier,
                    amount_arg=amount_arg,
                    recipient_arg=recipient_arg,
                )
            )

            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                bound = sig.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                request = ToolCallRequest(
                    session_id=self.session_id,
                    agent_id=self.agent_id,
                    tool_name=resolved_name,
                    arguments=dict(bound.arguments),
                )
                decision = self.engine.evaluate(request)
                self.last_decision = decision

                if not decision.allowed:
                    if raise_on_block:
                        raise GuardBlockedError(decision)
                    return decision.recovery_message or decision.reason

                return func(*args, **kwargs)

            return wrapper  # type: ignore[return-value]

        return decorator
