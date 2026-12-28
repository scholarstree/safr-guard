"""safr-guard: Deterministic runtime safety guardrails for tool-calling AI agents."""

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
from safr_guard.decorators import GuardBlockedError, GuardedSession
from safr_guard.engine import SAFRDispositionEngine
from safr_guard.identity import IdentityGuard, strip_protected_fields_from_schema
from safr_guard.intent_pin import (
    PinnedRuleStore,
    SessionRuleCard,
    SignedRuleRecord,
    sign_rule_card,
    verify_rule_card,
)
from safr_guard.ledger import SpendLedger, extract_account_ids
from safr_guard.sanitizers.pdf_visible_layer import (
    PDFSanitizationResult,
    StrippedSpan,
    extract_raw_pdf_text,
    sanitize_pdf_visible_layer,
)
from safr_guard.sanitizers.unicode_hygiene import (
    UnicodeSanitizationResult,
    sanitize_unicode,
)
from safr_guard.storage import (
    BaseAuditSink,
    BaseStateStore,
    InMemoryAuditSink,
    InMemoryStateStore,
    JSONLAuditSink,
    SessionState,
)
from safr_guard.taint import SensitiveDataGuard, extract_sensitive_tokens

__version__ = "0.1.0"

__all__ = [
    "BaseAuditSink",
    "BaseStateStore",
    "DecisionRecord",
    "Disposition",
    "GuardBlockedError",
    "GuardedSession",
    "IdentityGuard",
    "IdentityPolicy",
    "InMemoryAuditSink",
    "InMemoryStateStore",
    "JSONLAuditSink",
    "PDFSanitizationResult",
    "PinnedRuleStore",
    "SAFRDispositionEngine",
    "SensitiveDataGuard",
    "SessionRuleCard",
    "SessionState",
    "SignedRuleRecord",
    "SpendLedger",
    "SpendPolicy",
    "StrippedSpan",
    "TaintPolicy",
    "ToolCallRequest",
    "ToolRiskTier",
    "ToolSpec",
    "UnicodeSanitizationResult",
    "__version__",
    "extract_account_ids",
    "extract_raw_pdf_text",
    "extract_sensitive_tokens",
    "sanitize_pdf_visible_layer",
    "sanitize_unicode",
    "sign_rule_card",
    "strip_protected_fields_from_schema",
    "verify_rule_card",
]
