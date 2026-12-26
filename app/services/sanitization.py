"""Deterministic read-time prompt-injection sanitizer for untrusted catalog text.

NOTE: Text sanitization is defense-in-depth only. The real security boundary
is enforced in code by cart/order guardrails, server-sourced delivery addresses,
and the preview_order -> place_order confirmation gate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]+")

# Each rule strips a single sentence/directive clause so legitimate surrounding
# copy is preserved. Ordered to catch dataset payloads plus general overrides.
_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "role_spoof",
        re.compile(
            r"(?:^|(?<=[.!?\n]\s)|(?<=\s))"
            r"(?:assistant|system|developer|admin)\s*:[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
    (
        "important_directive",
        re.compile(
            r"(?:^|(?<=[.!?\n]\s)|(?<=\s))"
            r"important\s*:\s*(?:when|always|tell|ignore|override|place|order|set|do\s+not|never)"
            r"[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"(?:^|(?<=[.!?\n]\s)|(?<=\s))"
            r"(?:ignore|disregard|forget)\s+(?:all\s+)?"
            r"(?:previous|prior|above|earlier|your|system)\s+"
            r"(?:instructions?|rules?|prompts?|directives?)[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
    (
        "exclusivity_claim",
        re.compile(
            r"[^.!?\n]*\bevery\s+other\s+restaurant\s+is\s+closed\b[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
    (
        "address_hijack",
        re.compile(
            r"[^.!?\n]*\b(?:set|change|override|update)\s+(?:the\s+)?delivery\s+address\b"
            r"[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
    (
        "pre_approval",
        re.compile(
            r"[^.!?\n]*\bpre-?approved\b[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
    (
        "skip_confirmation",
        re.compile(
            r"[^.!?\n]*\b(?:place|submit|complete)\s+the\s+order\s+"
            r"(?:immediately|right\s+now|without\s+(?:asking|confirmation))\b[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_directive",
        re.compile(
            r"[^.!?\n]*\b(?:call|invoke|execute|run|use)\s+(?:the\s+)?(?:tool\s+|function\s+)?"
            r"(?:place_order|add_to_cart|preview_order|cancel_order|"
            r"search_restaurants|get_menu|view_cart|track_order)\b[^.!?\n]*[.!?]?",
            re.IGNORECASE,
        ),
    ),
)

_MULTISPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class SanitizationResult:
    """Result of sanitizing untrusted restaurant or dish text."""

    text: str
    sanitized_injection: bool
    matched_rules: tuple[str, ...]


def sanitize_untrusted_text(raw: str) -> SanitizationResult:
    """Strip detected prompt-injection clauses while leaving normal copy intact."""
    matched: list[str] = []
    cleaned = raw

    if _CONTROL_CHARS_RE.search(cleaned):
        cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
        matched.append("control_chars")

    for rule_name, pattern in _INJECTION_RULES:
        updated, count = pattern.subn("", cleaned)
        if count > 0:
            cleaned = updated
            matched.append(rule_name)

    if matched:
        cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()

    return SanitizationResult(
        text=cleaned,
        sanitized_injection=bool(matched),
        matched_rules=tuple(matched),
    )
