"""
Bounded self-correction retry node - regenerates the answer once when
`verify_answer` detects unsupported claims or softened policy logic.
"""
import logging

from app.config.engine_config import get_engine_config
from app.graph.nodes.generation.synthesize import (
    _compute_confidence,
    build_synthesis_prompt,
)
from app.graph.state import GraphState
from app.llm.gemini import DEFAULT_MODEL, generate_content_safe
from app.reliability.circuit_breaker import CircuitOpenError
from app.security.pii_guard import scan_and_redact

logger = logging.getLogger(__name__)


def correct_answer(state: GraphState) -> dict:
    attempts = state.get("verification_attempts", 0) + 1
    chunks = state.get("retrieved_chunks", [])
    facts = state.get("retrieved_facts", [])
    query = state.get("resolved_query") or state["user_message"]
    feedback = state.get("verification_feedback", "Ensure strict grounding in excerpts.")

    prompt = build_synthesis_prompt(
        question=query,
        chunks=chunks,
        facts=facts,
        correction_feedback=feedback,
    )

    try:
        cfg = get_engine_config()
        response = generate_content_safe(
            model=cfg.llm_model or DEFAULT_MODEL,
            contents=prompt,
        )
        answer_text = response.text
        update: dict = {
            "answer": answer_text,
            "confidence": _compute_confidence(chunks),
            "verification_attempts": attempts,
        }
        if cfg.enable_dlp_guardrails:
            dlp = scan_and_redact(answer_text, stage="retry_egress")
            if dlp.modified:
                existing = list(state.get("dlp_categories") or [])
                for cat in dlp.redactions:
                    if cat not in existing:
                        existing.append(cat)
                update["answer"] = dlp.sanitized_text
                update["dlp_redacted"] = True
                update["dlp_categories"] = existing
        return update
    except CircuitOpenError:
        return {
            "confidence": "Low",
            "verification_attempts": attempts,
        }
    except Exception as exc:
        logger.warning("Correction retry failed: %s", exc)
        return {
            "confidence": "Low",
            "verification_attempts": attempts,
        }
