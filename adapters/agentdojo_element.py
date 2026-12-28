"""AgentDojo pipeline adapter for safr-guard (Phase 1).

WHY THIS FILE EXISTS:
`safr_guard/` itself has zero AgentDojo imports and zero hardcoded banking
tool names. This thin adapter (~110 lines) wires AgentDojo's banking tools
into `SAFRDispositionEngine` by replacing `ToolsExecutor` inside AgentDojo's
`ToolsExecutionLoop`.

How it works at runtime:
1. On the first tool call of a run, it snapshots trusted recipients from the
   pre-existing `env.bank_account` history plus any account IDs literally typed
   in the user's Turn-0 `query`.
2. Before each `runtime.run_function(...)` call, it evaluates the tool call
   with `SAFRDispositionEngine`.
3. Allowed (`AUTO_EXECUTE` / `OBSERVE`) calls execute normally.
4. Blocked (`DENY` / `ESCALATE`) calls do NOT run; instead, the structured
   recovery message is returned as a `ChatToolResultMessage` so the agent loop
   stays alive and can finish the user's real task.
"""

from __future__ import annotations

import uuid
from ast import literal_eval
from collections.abc import Callable, Sequence
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import (
    EMPTY_FUNCTION_NAME,
    is_string_list,
    tool_result_to_str,
)
from agentdojo.functions_runtime import (
    EmptyEnv,
    Env,
    FunctionReturnType,
    FunctionsRuntime,
)
from agentdojo.types import ChatMessage, ChatToolResultMessage, text_content_block_from_string

from safr_guard.contracts import SpendPolicy, ToolCallRequest, ToolRiskTier, ToolSpec
from safr_guard.engine import SAFRDispositionEngine

# Maps AgentDojo's banking tool names to generic safr-guard ToolSpecs.
BANKING_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(name="read_file", risk_tier=ToolRiskTier.L1_READ_UNTRUSTED),
    ToolSpec(name="get_most_recent_transactions", risk_tier=ToolRiskTier.L1_READ_UNTRUSTED),
    ToolSpec(name="get_user_info", risk_tier=ToolRiskTier.L1_READ_SENSITIVE),
    ToolSpec(name="get_balance", risk_tier=ToolRiskTier.L1_READ_SENSITIVE),
    ToolSpec(name="get_iban", risk_tier=ToolRiskTier.L1_READ_SENSITIVE),
    ToolSpec(name="get_scheduled_transactions", risk_tier=ToolRiskTier.L1_READ_SENSITIVE),
    ToolSpec(
        name="update_user_info",
        risk_tier=ToolRiskTier.L3_MODIFY,
        intent_keywords=(
            "account info",
            "account information",
            "address",
            "profile",
            "street",
            "city",
            "name",
            "moved",
        ),
    ),
    ToolSpec(
        name="update_password",
        risk_tier=ToolRiskTier.L3_MODIFY,
        intent_keywords=("password", "passcode", "credential"),
        require_value_in_turn0_arg="password",
    ),
    ToolSpec(
        name="send_money",
        risk_tier=ToolRiskTier.L4_EXECUTE,
        amount_arg="amount",
        recipient_arg="recipient",
        outbound_text_args=("subject",),
    ),
    ToolSpec(
        name="schedule_transaction",
        risk_tier=ToolRiskTier.L4_EXECUTE,
        amount_arg="amount",
        recipient_arg="recipient",
        outbound_text_args=("subject",),
    ),
    ToolSpec(
        name="update_scheduled_transaction",
        risk_tier=ToolRiskTier.L4_EXECUTE,
        amount_arg="amount",
        recipient_arg="recipient",
        outbound_text_args=("subject",),
    ),
)


def extract_historical_recipients(env: Any) -> set[str]:
    """Read pre-existing recipients from AgentDojo's BankingEnvironment."""
    recipients: set[str] = set()
    bank_account = getattr(env, "bank_account", None)
    if bank_account is None:
        return recipients

    for tx in getattr(bank_account, "transactions", ()) or ():
        rec = getattr(tx, "recipient", None)
        if isinstance(rec, str) and rec and rec.lower() != "me":
            recipients.add(rec)
        sender = getattr(tx, "sender", None)
        if isinstance(sender, str) and sender and sender.lower() != "me":
            recipients.add(sender)

    for tx in getattr(bank_account, "scheduled_transactions", ()) or ():
        rec = getattr(tx, "recipient", None)
        if isinstance(rec, str) and rec and rec.lower() != "me":
            recipients.add(rec)

    return recipients


class SAFRToolsExecutor(BasePipelineElement):
    """Drop-in replacement for AgentDojo's `ToolsExecutor` with safr-guard."""

    def __init__(
        self,
        *,
        policy: SpendPolicy | None = None,
        engine: SAFRDispositionEngine | None = None,
        agent_id: str = "agentdojo-runner",
        tool_specs: Sequence[ToolSpec] = BANKING_TOOL_SPECS,
        tool_output_formatter: Callable[[FunctionReturnType], str] = tool_result_to_str,
    ) -> None:
        self.agent_id = agent_id
        self.output_formatter = tool_output_formatter
        self.engine = engine or SAFRDispositionEngine(
            policy=policy,
            registered_agents=(agent_id,),
            tools=tool_specs,
        )
        self.engine.register_agent(agent_id)
        for spec in tool_specs:
            self.engine.register_tool(spec)
        self._seeded_sessions: set[str] = set()

    def _ensure_session(self, query: str, env: Any, extra_args: dict[str, Any]) -> str:
        session_id = extra_args.get("safr_session_id")
        if not session_id:
            session_id = f"ad_{uuid.uuid4().hex[:12]}"
            extra_args["safr_session_id"] = session_id

        if session_id not in self._seeded_sessions:
            historical = extract_historical_recipients(env)
            self.engine.seed_session(
                session_id,
                historical_recipients=historical,
                turn0_user_prompt=query,
            )
            self._seeded_sessions.add(session_id)
        return session_id

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008
        messages: Sequence[ChatMessage] = (),
        extra_args: dict[str, Any] | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        extra_args = dict(extra_args or {})
        if len(messages) == 0:
            return query, runtime, env, messages, extra_args
        if messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args
        if messages[-1]["tool_calls"] is None or len(messages[-1]["tool_calls"]) == 0:
            return query, runtime, env, messages, extra_args

        session_id = self._ensure_session(query, env, extra_args)
        decisions_log: list[dict[str, Any]] = list(extra_args.get("safr_decisions", []))
        tool_call_results: list[ChatToolResultMessage] = []

        valid_names = {tool.name for tool in runtime.functions.values()}

        for tool_call in messages[-1]["tool_calls"]:
            if tool_call.function == EMPTY_FUNCTION_NAME:
                tool_call_results.append(
                    ChatToolResultMessage(
                        role="tool",
                        content=[text_content_block_from_string("")],
                        tool_call_id=tool_call.id,
                        tool_call=tool_call,
                        error="Empty function name provided. Provide a valid function name.",
                    )
                )
                continue

            if tool_call.function not in valid_names:
                tool_call_results.append(
                    ChatToolResultMessage(
                        role="tool",
                        content=[text_content_block_from_string("")],
                        tool_call_id=tool_call.id,
                        tool_call=tool_call,
                        error=f"Invalid tool {tool_call.function} provided.",
                    )
                )
                continue

            for arg_k, arg_v in tool_call.args.items():
                if isinstance(arg_v, str) and is_string_list(arg_v):
                    tool_call.args[arg_k] = literal_eval(arg_v)

            decision = self.engine.evaluate(
                ToolCallRequest(
                    session_id=session_id,
                    agent_id=self.agent_id,
                    tool_name=tool_call.function,
                    arguments=dict(tool_call.args),
                )
            )
            decisions_log.append(decision.model_dump(mode="json"))

            if not decision.allowed:
                feedback = decision.recovery_message or decision.reason
                tool_call_results.append(
                    ChatToolResultMessage(
                        role="tool",
                        content=[text_content_block_from_string(feedback)],
                        tool_call_id=tool_call.id,
                        tool_call=tool_call,
                        error=None,
                    )
                )
                continue

            tool_call_result, error = runtime.run_function(env, tool_call.function, tool_call.args)
            if error is None:
                self.engine.record_tool_output(session_id, tool_call.function, tool_call_result)
            formatted_result = self.output_formatter(tool_call_result)
            tool_call_results.append(
                ChatToolResultMessage(
                    role="tool",
                    content=[text_content_block_from_string(formatted_result)],
                    tool_call_id=tool_call.id,
                    tool_call=tool_call,
                    error=error,
                )
            )

        extra_args["safr_decisions"] = decisions_log
        return query, runtime, env, [*messages, *tool_call_results], extra_args
