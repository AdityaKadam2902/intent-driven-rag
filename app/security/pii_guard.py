"""
Deterministic Data Loss Prevention (DLP): Secret & Restricted PII Guardrails.

Zero-latency regex + Luhn validation that strips API keys, PEM private keys,
database credential URIs, JWTs, US SSNs, and Luhn-valid payment card numbers
at both pipeline ingress (before LLM / Redis cache) and egress (before output).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from app.observability.metrics import record_dlp_redaction

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN\s+(?:[A-Z0-9]+\s+)?PRIVATE\s+KEY-----"
    r"[\s\S]*?"
    r"(?:-----END\s+(?:[A-Z0-9]+\s+)?PRIVATE\s+KEY-----|$)",
    re.IGNORECASE,
)
_GEMINI_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{30,45}\b")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_GITHUB_TOKEN_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")
_GENERIC_SK_RE = re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}\b")
_JWT_TOKEN_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_DB_URI_RE = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://[^:\s/]+:[^@\s]+@[^\s\"'<>]+",
    re.IGNORECASE,
)
_US_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\$)\b(?:\d[ -]?){13,18}\d\b")

_SECRET_RULES: tuple[tuple[str, re.Pattern, str], ...] = (
    ("pem_private_key", _PEM_PRIVATE_KEY_RE, "[REDACTED_PRIVATE_KEY]"),
    ("gemini_api_key", _GEMINI_KEY_RE, "[REDACTED_API_KEY]"),
    ("aws_access_key", _AWS_KEY_RE, "[REDACTED_AWS_KEY]"),
    ("github_token", _GITHUB_TOKEN_RE, "[REDACTED_GITHUB_TOKEN]"),
    ("api_secret_token", _GENERIC_SK_RE, "[REDACTED_API_SECRET]"),
    ("jwt_bearer_token", _JWT_TOKEN_RE, "[REDACTED_JWT]"),
    ("database_uri_secret", _DB_URI_RE, "[REDACTED_DB_URI]"),
)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or len(set(digits)) == 1:
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass
class DlpScanResult:
    sanitized_text: str
    redactions: list[str] = field(default_factory=list)

    @property
    def modified(self) -> bool:
        return bool(self.redactions)

    @property
    def has_secrets(self) -> bool:
        return any(r not in {"us_ssn", "payment_card"} for r in self.redactions)

    @property
    def has_pii(self) -> bool:
        return any(r in {"us_ssn", "payment_card"} for r in self.redactions)


def scan_and_redact(text: str, *, stage: str = "output") -> DlpScanResult:
    """Scans text for secrets and Restricted PII, masking matches deterministically."""
    if not text:
        return DlpScanResult(sanitized_text=text or "")

    redacted = text
    categories: list[str] = []

    for category, pattern, replacement in _SECRET_RULES:
        updated, count = pattern.subn(replacement, redacted)
        if count > 0:
            redacted = updated
            if category not in categories:
                categories.append(category)

    updated_ssn, ssn_count = _US_SSN_RE.subn("[REDACTED_SSN]", redacted)
    if ssn_count > 0:
        redacted = updated_ssn
        categories.append("us_ssn")

    def _mask_card(match: re.Match) -> str:
        raw = match.group(0)
        digits = re.sub(r"[^0-9]", "", raw)
        if _passes_luhn(digits):
            if "payment_card" not in categories:
                categories.append("payment_card")
            return "[REDACTED_CARD]"
        return raw

    redacted = _CARD_CANDIDATE_RE.sub(_mask_card, redacted)

    for cat in categories:
        record_dlp_redaction(stage=stage, category=cat)

    return DlpScanResult(sanitized_text=redacted, redactions=categories)
