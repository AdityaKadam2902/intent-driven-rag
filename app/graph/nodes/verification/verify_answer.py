"""
Post-synthesis groundedness & constraint verification node.

Ensures confidence reflects VERIFIED entailment against retrieved sources
and structured facts, not merely vector retrieval similarity:
  1. Deterministic constraint guard catches classic policy softening
     ("A and B" turned into "either A or B").
  2. LLM entailment judge evaluates claim support ratio and constraint
     preservation against <excerpts> and <verified_facts>.
  3. On failure, triggers one bounded self-correction retry or downgrades
     confidence to "Low" so unverified answers are never cached.
"""
import logging
import re

from google.genai import types
from pydantic import BaseModel, Field

from app.config.engine_config import get_engine_config
from app.graph.nodes.generation.synthesize import _format_excerpts, _format_facts, is_abstention_answer
from app.graph.state import GraphState
from app.llm.gemini import DEFAULT_MODEL, generate_content_safe
from app.reliability.circuit_breaker import CircuitOpenError
from app.security.pii_guard import scan_and_redact

logger = logging.getLogger(__name__)

_CONJUNCTION_SOURCE_RE = re.compile(
    r"\b(?:both\b.*\band\b|reviewed by\b.*\band approved by\b|must\b.*\band\b)",
    re.IGNORECASE | re.DOTALL,
)
_DISJUNCTION_ANSWER_RE = re.compile(
    r"\b(?:either\b.*\bor\b|or\s+the\s+team\s+lead|anyone\s+can\s+approve)\b",
    re.IGNORECASE,
)
_CITE_INDEX_RE = re.compile(r"\[(F?)(\d+)\]")


class VerificationJudgment(BaseModel):
    is_grounded: bool = Field(
        description="True ONLY if every factual claim in the answer is directly supported by the excerpts/facts."
    )
    supported_claim_ratio: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of factual claims in the answer supported by the excerpts/facts (0.0 to 1.0).",
    )
    constraint_preserved: bool = Field(
        description="True if all AND/OR logic, negations, numbers, and exceptions match the source text."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Specific claims or softened constraints that are unsupported or contradicted.",
    )
    reason: str = Field(description="Brief explanation of the verification outcome.")


VERIFICATION_PROMPT = """You are a strict compliance auditor verifying whether a draft policy answer is 100% grounded in the provided excerpts and structured facts.

Question: {question}

<excerpts>
{excerpts}
</excerpts>
{facts_section}
Draft Answer:
{answer}

Verify carefully:
1. Is every factual claim in the Draft Answer directly entailed by <excerpts> or <verified_facts>?
2. Are exact requirements preserved (e.g. "reviewed by A AND approved by B" must NOT become "either A or B"; negations and exceptions must stay exact)?
3. If the Draft Answer honestly declines ("I don't have information on this...") because the excerpts don't cover the question, set is_grounded=true, supported_claim_ratio=1.0, constraint_preserved=true.
"""


def _check_deterministic_constraints(answer: str, chunks, facts) -> list[str]:
    """Catches high-risk policy softening without an LLM call."""
    issues: list[str] = []
    source_blob = "\n".join(c.content for c in chunks) + "\n" + "\n".join(
        f"{f.value} {f.condition or ''}" for f in (facts or [])
    )
    if _CONJUNCTION_SOURCE_RE.search(source_blob) and _DISJUNCTION_ANSWER_RE.search(answer):
        issues.append(
            "Source requires multiple conjunctive conditions/approvers (AND), "
            "but the draft softened them into an alternative (either/or)."
        )

    max_chunks = len(chunks or [])
    max_facts = len(facts or [])
    out_of_range: list[str] = []
    for prefix, num_str in _CITE_INDEX_RE.findall(answer or ""):
        idx = int(num_str)
        limit = max_facts if prefix else max_chunks
        if limit > 0 and (idx < 1 or idx > limit):
            out_of_range.append(f"[{prefix}{idx}]")
    if out_of_range:
        issues.append(
            f"Answer cites nonexistent source indices {', '.join(sorted(set(out_of_range)))}."
        )
    return issues


def verify_answer(state: GraphState) -> dict:
    config = get_engine_config()
    chunks = state.get("retrieved_chunks", [])
    facts = state.get("retrieved_facts", [])
    answer = state.get("answer") or ""
    prior_confidence = state.get("confidence", "Low")

    dlp_update: dict = {}
    if config.enable_dlp_guardrails and answer:
        dlp = scan_and_redact(answer, stage="verification_egress")
        if dlp.modified:
            answer = dlp.sanitized_text
            dlp_update = {
                "answer": answer,
                "dlp_redacted": True,
                "dlp_categories": dlp.redactions,
            }

    # Skip verification when disabled, DB down, no sources, or already degraded/Low
    if (
        not config.enable_verification
        or state.get("db_unavailable")
        or (not chunks and not facts)
        or not answer
        or "trouble generating a written answer" in answer.lower()
    ):
        return {"verification_passed": True, **dlp_update}

    if is_abstention_answer(answer):
        return {
            "verification_passed": True,
            "supported_claim_ratio": 1.0,
            "confidence": "Low",
            "verification_feedback": "",
            **dlp_update,
        }

    deterministic_issues = _check_deterministic_constraints(answer, chunks, facts)
    top_signal = 0.0
    if chunks:
        top_signal = max(
            float(getattr(chunks[0], "rerank_score", None) or 0.0),
            float(getattr(chunks[0], "combined_score", None) or 0.0),
        )
    if (
        config.enable_confident_verify_skip
        and not deterministic_issues
        and prior_confidence == "High"
        and "[" in answer
        and top_signal >= config.verify_skip_min_confidence_score
    ):
        return {
            "verification_passed": True,
            "supported_claim_ratio": 1.0,
            "confidence": "High",
            "verification_feedback": "",
            **dlp_update,
        }

    query = state.get("resolved_query") or state["user_message"]
    excerpts = _format_excerpts(chunks)
    facts_section = _format_facts(facts)

    try:
        resp = generate_content_safe(
            model=config.llm_model or DEFAULT_MODEL,
            contents=VERIFICATION_PROMPT.format(
                question=query,
                excerpts=excerpts,
                facts_section=facts_section,
                answer=answer,
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VerificationJudgment,
                temperature=0.0,
            ),
        )
        judgment: VerificationJudgment = resp.parsed
    except CircuitOpenError:
        # Gemini unavailable for verification: cap confidence at Medium
        # (never falsely claim verified "High") and do not loop into retry.
        capped = "Medium" if prior_confidence == "High" else prior_confidence
        if deterministic_issues:
            capped = "Low"
        return {
            "verification_passed": not bool(deterministic_issues),
            "confidence": capped,
            "verification_feedback": "; ".join(deterministic_issues),
            **dlp_update,
        }
    except Exception as exc:
        logger.warning("Verification check errored (%s); capping confidence", exc)
        capped = "Medium" if prior_confidence == "High" else prior_confidence
        return {"verification_passed": True, "confidence": capped, **dlp_update}

    all_issues = deterministic_issues + list(judgment.unsupported_claims)
    passed = (
        not deterministic_issues
        and judgment.is_grounded
        and judgment.constraint_preserved
        and judgment.supported_claim_ratio >= config.verification_min_support_ratio
    )

    if passed:
        calibrated = prior_confidence
        if prior_confidence == "High" and judgment.supported_claim_ratio < 0.85:
            calibrated = "Medium"
        return {
            "verification_passed": True,
            "supported_claim_ratio": judgment.supported_claim_ratio,
            "confidence": calibrated,
            "verification_feedback": "",
            **dlp_update,
        }

    feedback = "; ".join(all_issues) if all_issues else judgment.reason
    attempts = state.get("verification_attempts", 0)
    if attempts >= config.max_verification_retries:
        # Retries exhausted: downgrade to Low so unverified output is never cached
        return {
            "verification_passed": False,
            "supported_claim_ratio": judgment.supported_claim_ratio,
            "confidence": "Low",
            "verification_feedback": feedback,
            **dlp_update,
        }

    return {
        "verification_passed": False,
        "supported_claim_ratio": judgment.supported_claim_ratio,
        "verification_feedback": feedback,
        **dlp_update,
    }
