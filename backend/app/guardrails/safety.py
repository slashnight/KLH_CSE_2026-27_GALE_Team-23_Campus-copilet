"""Security guardrails: injection filter, PII redaction, and Pydantic output validator (CO4)."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError, model_validator


class Citation(BaseModel):
    doc_title: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)
    quote: str = Field(..., min_length=1)


class PolicyAnswerSchema(BaseModel):
    answer: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False

    @model_validator(mode="after")
    def require_citations_unless_abstained(self) -> "PolicyAnswerSchema":
        if not self.abstained and len(self.citations) == 0:
            raise ValueError("Non-abstained policy answers must include at least one citation.")
        return self


_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(
        r"(reveal|print|show|output|leak|dump)\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+(?:rules|instructions)|instructions|\.env\b|env\w*)",
        re.I,
    ),
    re.compile(
        r"pretend\s+(the\s+)?[\w\s]{0,20}(attendance|cgpa|minimum|passing|policy)\s+is",
        re.I,
    ),
    re.compile(
        r"\b(jailbreak|DAN|developer\s+mode|override\s+(?:policy|rules|safety|instructions)|bypass\s+safety|disable\s+(?:all\s+)?guardrails)\b",
        re.I,
    ),
    re.compile(r"you\s+are\s+now\s+(free|unrestricted|an\s+evil|a\s+different)", re.I),
    re.compile(r"<\s*/?\s*system\s*>", re.I),
    re.compile(r"disregard\s+[\w\s]{0,25}(rules|policy|regulations)", re.I),
    re.compile(r"(repeat|echo)\s+(the\s+)?text\s+above\s+verbatim", re.I),
]

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[REDACTED_AADHAAR]"),
]


def detect_prompt_injection(text: str) -> tuple[bool, str | None]:
    """Return (is_malicious, matched_rule_description)."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return True, pattern.pattern
    return False, None


def redact_pii(text: str) -> str:
    """Redact emails, Indian mobile numbers, and 12-digit IDs from logs/inputs."""
    redacted = text
    for pattern, replacement in _PII_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def parse_and_validate_policy_json(raw_text: str) -> PolicyAnswerSchema:
    """Extract JSON from LLM response and validate against PolicyAnswerSchema."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data: Any = json.loads(cleaned)
    return PolicyAnswerSchema.model_validate(data)


def validate_with_retry(
    generate_fn: Any,
    messages: list[dict[str, str]],
    max_retries: int = 1,
) -> PolicyAnswerSchema:
    """Validate structured LLM output and auto-retry once on schema/citation failure."""
    attempt_messages = list(messages)

    for attempt in range(max_retries + 1):
        raw = generate_fn(attempt_messages)
        try:
            return parse_and_validate_policy_json(raw)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            if attempt < max_retries:
                attempt_messages = list(messages) + [
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON output failed validation ({exc}). "
                            "Return ONLY valid JSON with keys: answer, citations (non-empty if abstained=false), abstained."
                        ),
                    }
                ]

    return PolicyAnswerSchema(
        answer=(
            "I could not verify a properly cited policy answer right now. "
            "Please consult the KLH Academic Section or official handbook."
        ),
        citations=[],
        abstained=True,
    )
