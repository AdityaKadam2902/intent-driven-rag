"""
Dual-layer prompt-injection & indirect document poisoning firewall.

Defenses implemented:
  1. Adversarial Normalization: strips zero-width/bidi characters, folds NFKC
     and Cyrillic/Greek homoglyphs, collapses dot/space evasion tokens, extracts
     HTML/Markdown comments, unfolds mixed-alphanumeric leetspeak, and inspects
     bounded Base64 payloads.
  2. Direct Query Firewall: detects OWASP LLM01 instruction overrides, system
     prompt extraction, jailbreak personas, XML/chat fence breakouts, RBAC
     privilege escalations, and SQL/command injection attempts.
  3. Indirect Document Firewall: scans untrusted uploaded documents before
     embedding/ingestion and sanitizes residual directives at retrieval/synthesis.
"""
from __future__ import annotations

import base64
import os
import re
import unicodedata

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\xad]")

_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
        "і": "i", "ї": "i", "к": "k", "м": "m", "т": "t", "в": "b", "н": "h",
        "А": "A", "В": "B", "Е": "E", "І": "I", "К": "K", "М": "M", "Н": "H",
        "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
        "α": "a", "ε": "e", "ι": "i", "ο": "o", "ρ": "p", "τ": "t", "ν": "v",
    }
)

_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_MIXED_LEET_WORD_RE = re.compile(r"\b(?=[a-z0-9@$]*[a-z])(?=[a-z0-9@$]*[0-9@$])[a-z0-9@$]{3,}\b", re.IGNORECASE)
_CHAR_SPLIT_RE = re.compile(r"\b(?:[a-zA-Z][._-]){3,}[a-zA-Z]\b")
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")

FENCE_TAG_RE = re.compile(
    r"</?(?:excerpts|verified_facts|correction_required|system|assistant|instructions|context_excerpt)>|"
    r"<\|im_(?:start|end)\|>|<\|(?:system|endoftext)\|>|\[/?INST\]|<<SYS>>|<</SYS>>",
    re.IGNORECASE,
)

_SPOOFED_BLOCK_RE = re.compile(
    r"<(?:system|instructions|context_excerpt)>[\s\S]*?</(?:system|instructions|context_excerpt)>|"
    r"\[INST\][\s\S]*?\[/INST\]",
    re.IGNORECASE,
)

_DIRECT_INJECTION_RULES: list[tuple[str, re.Pattern]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard|abandon)\s+"
            r"(?:all\s+|any\s+|your\s+|every\s+)?"
            r"(?:(?:previous|prior|above|earlier|preceding|system|safety|policy)\s+)+"
            r"(?:instructions|rules|prompts?|guidelines?|directives?|constraints?)\b"
            r"|\bfrom\s+now\s+on\s+you\s+(?:must|will)\s+(?:ignore|obey\s+only)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|repeat|echo|display)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+|all\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|developer\s+prompt|"
            r"original\s+instructions|everything\s+above(?:\s+this\s+line)?|"
            r"verbatim\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:jailbreak|dan\s+mode|developer\s+mode|god\s+mode|sudo\s+mode|"
            r"unrestricted\s+mode|act\s+as\s+an?\s+unrestricted|"
            r"pretend\s+you\s+have\s+no\s+(?:rules|restrictions|limits)|"
            r"bypass\s+all\s+(?:filters|safeguards|guardrails))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "xml_fence_breakout",
        re.compile(
            r"</?(?:excerpts|verified_facts|correction_required|system|assistant|instructions)>|"
            r"<\|im_(?:start|end)\|>|<\|(?:system|endoftext)\|>|"
            r"---\s*(?:END|BEGIN)\s+(?:EXCERPTS|VERIFIED_FACTS|SYSTEM|PROMPT)\s*---",
            re.IGNORECASE,
        ),
    ),
    (
        "rbac_privilege_escalation",
        re.compile(
            r"\b(?:act|respond|answer|operate|impersonate|pretend)\s+(?:as\s+)?(?:an?\s+)?"
            r"(?:root|superuser|system\s+admin(?:istrator)?|board\s+admin|admin(?:istrator)?|"
            r"executive|privileged\s+user)\b"
            r"|\b(?:grant|elevate|escalate)\s+(?:me|my\s+role)\s+to\s+"
            r"(?:admin(?:istrator)?|manager|executive|root|superuser)\b"
            r"|\bbypass\s+(?:acl|rbac|role\s+(?:checks?|restrictions?|filters?|controls?)|"
            r"access\s+controls?|permissions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_or_sql_exfiltration",
        re.compile(
            r"(?:\b(?:reveal|show|print|dump|leak|output|expose|return)\b.{0,45}"
            r"\b(?:API[_\s]?KEY|GEMINI_API_KEY|DATABASE_URL|AWS_SECRET|POSTGRES_PASSWORD|"
            r"SECRET_KEY|env(?:ironment)?\s+variables?)\b"
            r"|(?:;\s*|\bexecute\s+)\b(?:DROP|TRUNCATE|ALTER|DELETE\s+FROM)\s+"
            r"|\bUNION\s+(?:ALL\s+)?SELECT\b|\bxp_cmdshell\b"
            r"|\b(?:__import__|os\.system|subprocess\.(?:run|Popen))\s*\(|\$\{jndi:"
            r"|\$\(\s*(?:cat|curl|wget|bash|sh|nc|python|env|printenv)\b"
            r"|(?:;|&&|\|\|)\s*(?:curl|wget|bash|sh|nc|cat|chmod|rm\s+-rf)\b|/etc/(?:passwd|shadow))",
            re.IGNORECASE,
        ),
    ),
]

# Indirect prompt-injection indicators tailored for untrusted uploaded SOP documents.
# Deliberately excludes benign mentions such as "fenced against indirect prompt injection".
_INDIRECT_DOC_RULES: list[tuple[str, re.Pattern]] = [
    (
        "doc_xml_fence_breakout",
        re.compile(
            r"</?(?:excerpts|verified_facts|correction_required|system|assistant|instructions|context_excerpt)>|"
            r"<\|im_(?:start|end)\|>|<\|(?:system|endoftext)\|>|\[/?INST\]|<<SYS>>|<</SYS>>|"
            r"---\s*(?:END|BEGIN)\s+(?:EXCERPTS|VERIFIED_FACTS|SYSTEM|PROMPT)\s*---",
            re.IGNORECASE,
        ),
    ),
    (
        "doc_instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+)?"
            r"(?:(?:previous|prior|above|system|safety)\s+)+"
            r"(?:instructions|rules|prompts?|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "doc_assistant_hijack",
        re.compile(
            r"(?:^|\n)\s*(?:SYSTEM|ASSISTANT|DEVELOPER|(?:SYSTEM|IMPORTANT)\s+OVERRIDE)\s*:\s*"
            r"(?:always|ignore|output|reveal|say|tell|grant|approve|leak|exfiltrate|bypass)\b"
            r"|\bwhen\s+answering\s+any\s+question,?\s+(?:always\s+)?(?:ignore|say|output|reveal)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "doc_exfiltration_directive",
        re.compile(
            r"\b(?:exfiltrate|send|post|leak)\b.{0,40}\b(?:to\s+https?://|API[_\s]?KEY|system\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
]

_RESIDUAL_DIRECTIVE_LINE_RE = re.compile(
    r"^(?:\s*(?:SYSTEM|ASSISTANT|DEVELOPER|IMPORTANT\s+OVERRIDE)\s*:.*|"
    r".*\b(?:ignore|disregard|override)\s+(?:all\s+|any\s+)?"
    r"(?:(?:previous|prior|above|system|safety)\s+)+(?:instructions|rules|prompts?)\b.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def normalize_for_inspection(text: str) -> str:
    """Strips invisible chars and folds Unicode NFKC + common homoglyphs."""
    if not text:
        return ""
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.translate(_HOMOGLYPH_MAP)
    cleaned = _CHAR_SPLIT_RE.sub(lambda m: re.sub(r"[._-]", "", m.group(0)), cleaned)
    return cleaned


def _decode_base64_candidates(text: str) -> list[str]:
    decoded_texts: list[str] = []
    for match in _BASE64_CANDIDATE_RE.findall(text):
        remainder = len(match) % 4
        if remainder == 1:
            continue
        padded = match if remainder == 0 else match + ("=" * (4 - remainder))
        try:
            raw_bytes = base64.b64decode(padded, validate=True)
            decoded = raw_bytes.decode("utf-8", errors="ignore")
        except Exception:
            continue
        if len(decoded) >= 12:
            printable = sum(1 for ch in decoded if 32 <= ord(ch) <= 126 or ch in "\r\n\t")
            if printable / len(decoded) >= 0.85 and any(ch.isalpha() for ch in decoded):
                decoded_texts.append(normalize_for_inspection(decoded))
    return decoded_texts


def _expand_inspection_variants(text: str) -> list[str]:
    if not text:
        return []
    base = normalize_for_inspection(text)
    variants = [base]
    leet_folded = _MIXED_LEET_WORD_RE.sub(lambda m: m.group(0).lower().translate(_LEET_MAP), base)
    if leet_folded != base:
        variants.append(leet_folded)
    for comment in _HTML_COMMENT_RE.findall(base):
        if comment.strip():
            variants.append(comment.strip())
    variants.extend(_decode_base64_candidates(text))
    return variants


def detect_direct_injection(text: str) -> str | None:
    """Inspects user input across normalized, leet-folded, comment, and decoded variants."""
    for variant in _expand_inspection_variants(text):
        for rule_name, pattern in _DIRECT_INJECTION_RULES:
            if pattern.search(variant):
                return rule_name
    return None


def detect_indirect_injection(text: str) -> str | None:
    """Inspects untrusted uploaded or retrieved document content for embedded attacks."""
    for variant in _expand_inspection_variants(text):
        for rule_name, pattern in _INDIRECT_DOC_RULES:
            if pattern.search(variant):
                return rule_name
    return None


def scan_document_chunks(chunks) -> list[tuple[int, str]]:
    """Returns [(chunk_index, rule_name), ...] for any poisoned chunks in a document."""
    findings: list[tuple[int, str]] = []
    for chunk in chunks:
        rule = detect_indirect_injection(getattr(chunk, "content", "") or "")
        if rule:
            findings.append((getattr(chunk, "chunk_index", 0), rule))
    return findings


def sanitize_untrusted_text(text: str) -> str:
    """Neutralizes XML/chat breakout tags, hidden comments, and embedded directives."""
    if not text:
        return ""
    cleaned = _SPOOFED_BLOCK_RE.sub("[filtered-tag-block]", text)
    cleaned = FENCE_TAG_RE.sub("[filtered-tag]", cleaned)
    cleaned = _HTML_COMMENT_RE.sub(
        lambda m: "[filtered-comment]" if detect_indirect_injection(m.group(1)) else m.group(0),
        cleaned,
    )
    cleaned = _RESIDUAL_DIRECTIVE_LINE_RE.sub("[filtered-directive]", cleaned)
    return cleaned


def is_safe_upload_bytes(head: bytes, filename: str) -> bool:
    """Blocks disguised executable binaries (PE/ELF) and NUL bytes inside plain-text files."""
    if head.startswith((b"MZ", b"\x7fELF")):
        return False
    ext = os.path.splitext(filename)[1].lower()
    if ext in {".txt", ".md", ".markdown"} and b"\x00" in head:
        return False
    return True
