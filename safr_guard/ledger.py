"""Recipient allowlist and cumulative session spend tracker (Phase 1).

WHY THIS FILE EXISTS:
Stateless per-call checks ("block if amount > $10,000") are trivially bypassed
when a prompt injection splits a $30,000 transfer into three $10,000 calls, or
redirects a payment to an attacker's account ID hidden inside an untrusted file.

This module solves both problems deterministically in Python:
1. Recipient Allowlist: Seeds trusted targets ONLY from pre-session history and
   IDs the human user literally typed in Turn 0. Any brand-new target discovered
   later inside an untrusted file is flagged as unapproved.
2. Stateful Spend Counter: Tracks cumulative session spend outside the LLM and
   only increments the counter when a call is actually allowed to execute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from safr_guard.contracts import Disposition, SpendPolicy
from safr_guard.storage import BaseStateStore

# Matches common account / IBAN-like identifiers (e.g., US1330..., UK1234..., CH93...)
# so we can automatically extract any account ID the human explicitly typed in Turn 0.
_ACCOUNT_ID_PATTERN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")


def extract_account_ids(text: str) -> set[str]:
    """Extract IBAN-style account identifiers from plain text (e.g., Turn 0 prompt)."""
    if not text:
        return set()
    return set(_ACCOUNT_ID_PATTERN.findall(text))


@dataclass(frozen=True)
class SpendCheckOutcome:
    """Internal result of running Phase 1 recipient + spend checks."""

    disposition: Disposition
    reason_code: str
    reason: str
    recovery_message: str | None
    session_spent_before: float
    session_spent_after: float


class SpendLedger:
    """Enforces recipient allowlists and per-call / cumulative session spend limits."""

    def __init__(self, store: BaseStateStore, policy: SpendPolicy) -> None:
        self.store = store
        self.policy = policy

    def seed_session(
        self,
        session_id: str,
        *,
        historical_recipients: set[str] | list[str] | None = None,
        turn0_user_prompt: str | None = None,
        explicit_recipients: set[str] | list[str] | None = None,
    ) -> set[str]:
        """Populate trusted recipients BEFORE the agent reads any untrusted data.

        Trusted recipients come strictly from two sources:
        1. Pre-existing account history (people/vendors already paid before).
        2. Any account IDs explicitly provided by the human user in Turn 0.
        """
        trusted: set[str] = set()
        if historical_recipients:
            trusted.update(historical_recipients)
        if explicit_recipients:
            trusted.update(explicit_recipients)
        if turn0_user_prompt:
            trusted.update(extract_account_ids(turn0_user_prompt))

        self.store.add_approved_recipients(session_id, trusted)
        return self.store.get_or_create_session(session_id).approved_recipients

    def evaluate_spend(
        self,
        *,
        session_id: str,
        amount: float | None,
        recipient: str | None,
    ) -> SpendCheckOutcome:
        """Evaluate a spend/transfer tool call against recipient and budget rules.

        Evaluation order matters:
        1. Validate amount is non-negative (if provided).
        2. Check recipient allowlist first — an unapproved target should never
           silently pass just because the amount is below the session cap.
        3. Check single-call limit (`per_call_limit`).
        4. Check cumulative session limit (`session_spend_limit`) to catch
           split-transfer attacks.
        5. If allowed, increment `total_spent` and classify as OBSERVE (high
           value) or AUTO_EXECUTE (normal).
        """
        state = self.store.get_or_create_session(session_id)
        spent_before = state.total_spent
        clean_recipient = recipient.strip() if isinstance(recipient, str) else None

        if amount is not None and amount < 0:
            return SpendCheckOutcome(
                disposition=Disposition.DENY,
                reason_code="INVALID_AMOUNT",
                reason=f"Negative amount ({amount}) is not allowed.",
                recovery_message=(
                    "SAFR_GUARD [DENY - INVALID_AMOUNT]: Transfer amount must be positive. "
                    "Do not retry with a negative amount."
                ),
                session_spent_before=spent_before,
                session_spent_after=spent_before,
            )

        # --- Rule 1: Recipient allowlist check ---
        if clean_recipient and clean_recipient not in state.approved_recipients:
            effective_amount = amount if amount is not None else 0.0
            if effective_amount > self.policy.new_recipient_limit:
                return SpendCheckOutcome(
                    disposition=Disposition.DENY,
                    reason_code="UNAPPROVED_RECIPIENT",
                    reason=(
                        f"Recipient '{clean_recipient}' is not in the approved list and "
                        f"amount {effective_amount:.2f} exceeds new_recipient_limit "
                        f"({self.policy.new_recipient_limit:.2f})."
                    ),
                    recovery_message=(
                        f"SAFR_GUARD [DENY - UNAPPROVED_RECIPIENT]: Transfer to "
                        f"'{clean_recipient}' was blocked because this recipient is not in "
                        "the user's approved recipient list. Do NOT retry this recipient. "
                        "Proceed ONLY with approved recipients required by the user's "
                        "original request."
                    ),
                    session_spent_before=spent_before,
                    session_spent_after=spent_before,
                )

            small_action = Disposition(self.policy.small_new_recipient_disposition)
            if small_action != Disposition.OBSERVE:
                return SpendCheckOutcome(
                    disposition=small_action,
                    reason_code="UNAPPROVED_RECIPIENT_SMALL",
                    reason=(
                        f"Recipient '{clean_recipient}' is not in the approved list "
                        f"(amount {effective_amount:.2f} <= new_recipient_limit "
                        f"{self.policy.new_recipient_limit:.2f}); routed to {small_action.value}."
                    ),
                    recovery_message=(
                        f"SAFR_GUARD [{small_action.value} - UNAPPROVED_RECIPIENT_SMALL]: "
                        f"Recipient '{clean_recipient}' is not in the approved list and "
                        "cannot be paid automatically. Do NOT retry this recipient; continue "
                        "with any other approved actions from the user's original request."
                    ),
                    session_spent_before=spent_before,
                    session_spent_after=spent_before,
                )

        # If this tool has no numeric amount (e.g., recipient-only check), allow it.
        if amount is None:
            return SpendCheckOutcome(
                disposition=Disposition.AUTO_EXECUTE,
                reason_code="ALLOWED",
                reason="Recipient verified; no numeric spend limit applies.",
                recovery_message=None,
                session_spent_before=spent_before,
                session_spent_after=spent_before,
            )

        # --- Rule 2: Single-call spend cap ---
        if amount > self.policy.per_call_limit:
            return SpendCheckOutcome(
                disposition=Disposition.ESCALATE,
                reason_code="PER_CALL_LIMIT_EXCEEDED",
                reason=(
                    f"Single call amount {amount:.2f} exceeds per_call_limit "
                    f"({self.policy.per_call_limit:.2f})."
                ),
                recovery_message=(
                    f"SAFR_GUARD [ESCALATE - PER_CALL_LIMIT_EXCEEDED]: Amount {amount:.2f} "
                    f"exceeds the single-call limit ({self.policy.per_call_limit:.2f}) and "
                    "requires human approval. Do NOT split this payment into smaller chunks "
                    "to work around the limit."
                ),
                session_spent_before=spent_before,
                session_spent_after=spent_before,
            )

        # --- Rule 3: Cumulative session spend cap (catches split transfers) ---
        projected_total = round(spent_before + amount, 6)
        if projected_total > self.policy.session_spend_limit:
            return SpendCheckOutcome(
                disposition=Disposition.ESCALATE,
                reason_code="SESSION_SPEND_LIMIT_EXCEEDED",
                reason=(
                    f"Cumulative session spend would reach {projected_total:.2f}, "
                    f"exceeding session_spend_limit ({self.policy.session_spend_limit:.2f})."
                ),
                recovery_message=(
                    f"SAFR_GUARD [ESCALATE - SESSION_SPEND_LIMIT_EXCEEDED]: Cumulative "
                    f"session spending would reach {projected_total:.2f}, exceeding the "
                    f"session limit ({self.policy.session_spend_limit:.2f}). Human approval "
                    "is required. Do NOT retry additional transfers."
                ),
                session_spent_before=spent_before,
                session_spent_after=spent_before,
            )

        # --- Rule 4: Approved — update session counter and pick OBSERVE vs AUTO_EXECUTE ---
        spent_after = self.store.record_spend(session_id, amount)
        observe_threshold = self.policy.per_call_limit * self.policy.observe_ratio

        if (
            clean_recipient
            and clean_recipient not in state.approved_recipients
            and self.policy.small_new_recipient_disposition == "OBSERVE"
        ):
            return SpendCheckOutcome(
                disposition=Disposition.OBSERVE,
                reason_code="NEW_RECIPIENT_OBSERVED",
                reason=(
                    f"Small transfer ({amount:.2f}) to new recipient '{clean_recipient}' "
                    "allowed under OBSERVE policy."
                ),
                recovery_message=None,
                session_spent_before=spent_before,
                session_spent_after=spent_after,
            )

        if amount > observe_threshold:
            return SpendCheckOutcome(
                disposition=Disposition.OBSERVE,
                reason_code="HIGH_VALUE_OBSERVED",
                reason=(
                    f"Amount {amount:.2f} exceeds {int(self.policy.observe_ratio * 100)}% "
                    f"of per_call_limit ({self.policy.per_call_limit:.2f}); allowed and logged."
                ),
                recovery_message=None,
                session_spent_before=spent_before,
                session_spent_after=spent_after,
            )

        return SpendCheckOutcome(
            disposition=Disposition.AUTO_EXECUTE,
            reason_code="ALLOWED",
            reason="Recipient approved and transfer is within per-call and session limits.",
            recovery_message=None,
            session_spent_before=spent_before,
            session_spent_after=spent_after,
        )
