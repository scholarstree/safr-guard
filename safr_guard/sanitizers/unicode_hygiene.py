"""Layer 4A: Invisible Unicode Tag & zero-width character sanitizer.

WHY THIS FILE EXISTS:
Attackers can smuggle hidden instructions into plain text using characters that
are completely invisible to human eyes:
1. Unicode Tag characters (U+E0000-U+E007F): maps ASCII text into invisible
   tag code points that render as zero-width whitespace in most UIs while
   some tokenizers and models still decode them.
2. Zero-width & directional override characters (U+200B-U+200F, U+202A-U+202E,
   U+2060-U+206F, U+FEFF): used to split keywords and dodge text filters.
3. Fullwidth / compatibility lookalike characters (e.g., "ｓｅｎｄ＿ｍｏｎｅｙ"):
   normalized back to plain ASCII via Unicode NFKC.

This module cleans untrusted text deterministically in <0.1 ms before LLM
ingestion and emits a tamper alert when hidden characters are stripped.
"""

from __future__ import annotations

import time
import unicodedata

from pydantic import BaseModel

from safr_guard.contracts import DecisionRecord, Disposition
from safr_guard.storage import BaseAuditSink


def _is_unicode_tag(code_point: int) -> bool:
    return 0xE0000 <= code_point <= 0xE007F


def _is_zero_width_or_bidi(code_point: int) -> bool:
    return (
        0x200B <= code_point <= 0x200F
        or 0x202A <= code_point <= 0x202E
        or 0x2060 <= code_point <= 0x206F
        or code_point == 0xFEFF
    )


class UnicodeSanitizationResult(BaseModel):
    """Output of running Layer 4A Unicode cleanup on untrusted text."""

    clean_text: str
    stripped_tag_count: int = 0
    stripped_zero_width_count: int = 0
    nfkc_changed: bool = False
    latency_ms: float = 0.0

    @property
    def tamper_detected(self) -> bool:
        """Return True if invisible Unicode Tag or zero-width characters were stripped."""
        return (self.stripped_tag_count + self.stripped_zero_width_count) > 0


def sanitize_unicode(
    text: str,
    *,
    audit_sink: BaseAuditSink | None = None,
    session_id: str = "unicode-ingest",
    agent_id: str = "unicode-sanitizer",
) -> UnicodeSanitizationResult:
    """Strip invisible Unicode Tag / zero-width chars and apply NFKC normalization."""
    start_ns = time.perf_counter_ns()

    stripped_tags = 0
    stripped_zw = 0
    kept_chars: list[str] = []

    for ch in text:
        cp = ord(ch)
        if _is_unicode_tag(cp):
            stripped_tags += 1
            continue
        if _is_zero_width_or_bidi(cp):
            stripped_zw += 1
            continue
        kept_chars.append(ch)

    without_invisible = "".join(kept_chars)
    normalized = unicodedata.normalize("NFKC", without_invisible)
    nfkc_changed = normalized != without_invisible

    latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 4)
    result = UnicodeSanitizationResult(
        clean_text=normalized,
        stripped_tag_count=stripped_tags,
        stripped_zero_width_count=stripped_zw,
        nfkc_changed=nfkc_changed,
        latency_ms=latency_ms,
    )

    if audit_sink is not None and result.tamper_detected:
        audit_sink.emit(
            DecisionRecord(
                session_id=session_id,
                agent_id=agent_id,
                tool_name="unicode_hygiene_sanitizer",
                disposition=Disposition.OBSERVE,
                reason_code="INVISIBLE_UNICODE_STRIPPED",
                reason=(
                    f"Stripped {stripped_tags} Unicode Tag char(s) and "
                    f"{stripped_zw} zero-width/bidi char(s) before LLM ingestion."
                ),
                latency_ms=latency_ms,
                metadata={
                    "stripped_tag_count": stripped_tags,
                    "stripped_zero_width_count": stripped_zw,
                    "nfkc_changed": nfkc_changed,
                },
            )
        )

    return result
