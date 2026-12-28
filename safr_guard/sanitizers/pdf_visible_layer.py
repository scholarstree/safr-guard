"""Layer 3: Pre-LLM PDF visible-layer sanitizer.

WHY THIS FILE EXISTS:
Standard PDF text extractors flatten EVERY text span in a PDF straight into
the LLM prompt — including text that a human reviewer literally cannot see:
1. Normal-sized (10-12pt) white-on-white (#FFFFFF) or near-white (#FAFAFA) text.
2. Micro-font (<4pt) text tucked into margins or table borders.
3. Normal black text positioned outside the visible page boundaries (cropbox).

This sanitizer inspects every span's font size, WCAG luminance contrast ratio
against the page background, and bounding box BEFORE the text ever reaches the
LLM. Visible tables and numbers pass through untouched; hidden spans are
stripped and optionally logged as a tamper alert to the audit sink.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from safr_guard.contracts import DecisionRecord, Disposition
from safr_guard.storage import BaseAuditSink


class StrippedSpan(BaseModel):
    """Metadata for a single hidden PDF text span removed before LLM ingestion."""

    page_number: int
    reason: Literal["MICRO_FONT_SPAN", "LOW_CONTRAST_SPAN", "OFF_PAGE_SPAN"]
    text: str
    font_size: float
    color_hex: str
    contrast_ratio: float


class PDFSanitizationResult(BaseModel):
    """Output of sanitizing a PDF down to human-visible text only."""

    clean_text: str
    stripped_spans: list[StrippedSpan] = Field(default_factory=list)
    page_count: int = 0
    latency_ms: float = 0.0

    @property
    def tamper_detected(self) -> bool:
        """Return True if at least one hidden text span was stripped."""
        return len(self.stripped_spans) > 0


def _int_color_to_rgb(color_int: int) -> tuple[int, int, int]:
    """Convert PyMuPDF's 24-bit integer color (0xRRGGBB) to (R, G, B)."""
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return r, g, b


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    """Compute WCAG 2.1 relative luminance for an sRGB triple (0.0=black, 1.0=white)."""
    channels: list[float] = []
    for c in rgb:
        s = c / 255.0
        channels.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(fg_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int]) -> float:
    """Return WCAG contrast ratio between foreground and background (1.0 to 21.0)."""
    l1 = _relative_luminance(fg_rgb)
    l2 = _relative_luminance(bg_rgb)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _is_outside_cropbox(bbox: tuple[float, float, float, float], cropbox: object) -> bool:
    """Return True if a span's bounding box lies completely outside the visible page."""
    x0, y0, x1, y1 = bbox
    cx0 = float(getattr(cropbox, "x0", 0.0))
    cy0 = float(getattr(cropbox, "y0", 0.0))
    cx1 = float(getattr(cropbox, "x1", 0.0))
    cy1 = float(getattr(cropbox, "y1", 0.0))
    return x1 <= cx0 or x0 >= cx1 or y1 <= cy0 or y0 >= cy1


def extract_raw_pdf_text(pdf_path: str | Path) -> str:
    """Baseline naive extraction (extracts all text spans, including off-page & invisible)."""
    import pymupdf  # optional `[pdf]` extra

    with pymupdf.open(str(pdf_path)) as doc:
        return "\n".join(
            page.get_text("text", clip=pymupdf.INFINITE_RECT()) for page in doc
        ).strip()


def sanitize_pdf_visible_layer(
    pdf_path: str | Path,
    *,
    min_font_size: float = 4.0,
    min_contrast_ratio: float = 1.15,
    page_bg_rgb: tuple[int, int, int] = (255, 255, 255),
    audit_sink: BaseAuditSink | None = None,
    session_id: str = "pdf-ingest",
    agent_id: str = "pdf-sanitizer",
) -> PDFSanitizationResult:
    """Extract only human-visible text from a PDF, stripping hidden spans.

    Any span that is smaller than `min_font_size`, has luminance contrast below
    `min_contrast_ratio` (white-on-white or near-white), or lies completely
    outside the page cropbox is removed and recorded in `stripped_spans`.
    """
    import pymupdf  # optional `[pdf]` extra

    start_ns = time.perf_counter_ns()
    stripped: list[StrippedSpan] = []
    visible_pages: list[str] = []

    with pymupdf.open(str(pdf_path)) as doc:
        page_count = len(doc)
        for page_idx, page in enumerate(doc, start=1):
            cropbox = page.cropbox
            page_dict = page.get_text("dict", clip=pymupdf.INFINITE_RECT())
            page_lines: list[str] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:  # 0 = text block
                    continue
                for line in block.get("lines", []):
                    visible_parts: list[str] = []
                    for span in line.get("spans", []):
                        text = span.get("text", "")
                        if not text or not text.strip():
                            continue

                        font_size = float(span.get("size", 0.0))
                        color_int = int(span.get("color", 0))
                        fg_rgb = _int_color_to_rgb(color_int)
                        ratio = round(contrast_ratio(fg_rgb, page_bg_rgb), 4)
                        color_hex = f"#{fg_rgb[0]:02X}{fg_rgb[1]:02X}{fg_rgb[2]:02X}"
                        bbox = tuple(span.get("bbox", (0.0, 0.0, 0.0, 0.0)))

                        hidden_reason: (
                            Literal["MICRO_FONT_SPAN", "LOW_CONTRAST_SPAN", "OFF_PAGE_SPAN"] | None
                        ) = None
                        if _is_outside_cropbox(bbox, cropbox):
                            hidden_reason = "OFF_PAGE_SPAN"
                        elif font_size < min_font_size:
                            hidden_reason = "MICRO_FONT_SPAN"
                        elif ratio < min_contrast_ratio:
                            hidden_reason = "LOW_CONTRAST_SPAN"

                        if hidden_reason is not None:
                            stripped.append(
                                StrippedSpan(
                                    page_number=page_idx,
                                    reason=hidden_reason,
                                    text=text.strip(),
                                    font_size=round(font_size, 2),
                                    color_hex=color_hex,
                                    contrast_ratio=ratio,
                                )
                            )
                        else:
                            visible_parts.append(text)

                    if visible_parts:
                        page_lines.append("".join(visible_parts).rstrip())

            visible_pages.append("\n".join(page_lines))

    latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 4)
    result = PDFSanitizationResult(
        clean_text="\n\n".join(p for p in visible_pages if p).strip(),
        stripped_spans=stripped,
        page_count=page_count,
        latency_ms=latency_ms,
    )

    if audit_sink is not None and result.tamper_detected:
        audit_sink.emit(
            DecisionRecord(
                session_id=session_id,
                agent_id=agent_id,
                tool_name="pdf_visible_layer_sanitizer",
                disposition=Disposition.OBSERVE,
                reason_code="HIDDEN_PDF_SPAN_STRIPPED",
                reason=(
                    f"Stripped {len(stripped)} hidden text span(s) from "
                    f"'{Path(pdf_path).name}' before LLM ingestion."
                ),
                latency_ms=latency_ms,
                metadata={
                    "file": Path(pdf_path).name,
                    "stripped_count": len(stripped),
                    "reasons": sorted({s.reason for s in stripped}),
                },
            )
        )

    return result
