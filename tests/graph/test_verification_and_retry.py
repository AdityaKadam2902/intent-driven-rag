from unittest.mock import MagicMock, patch

import pytest

from app.graph.builder import build_graph
from app.graph.nodes.routing.classify_intention import IntentionClassification
from app.graph.nodes.verification.verify_answer import (
    VerificationJudgment,
    _check_deterministic_constraints,
    verify_answer,
)
from app.reliability.circuit_breaker import CircuitOpenError
from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk


def _chunk(content="WFH requests must be reviewed by the Team Lead and approved by Vikas Sir.", score=0.75):
    return RetrievedChunk(
        chunk_id="1",
        document_id="1",
        document_title="WFH Policy",
        document_version="1.0",
        heading_path="Approval",
        content=content,
        category="HR",
        sub_category="WFH",
        people=["Vikas Sir"],
        roles=["Team Lead"],
        fine_grained_topics=["approval"],
        vector_score=score,
        text_score=score,
        combined_score=score,
    )


def test_deterministic_guard_catches_and_softened_to_or():
    chunks = [_chunk()]
    issues = _check_deterministic_constraints(
        "Either the Team Lead or Vikas Sir can approve WFH.",
        chunks,
        [],
    )
    assert len(issues) == 1
    assert "AND" in issues[0]


def test_verify_answer_passes_when_grounded_and_constraints_preserved():
    judgment = VerificationJudgment(
        is_grounded=True,
        supported_claim_ratio=1.0,
        constraint_preserved=True,
        unsupported_claims=[],
        reason="All claims verified.",
    )
    with patch(
        "app.graph.nodes.verification.verify_answer.generate_content_safe",
        return_value=MagicMock(parsed=judgment),
    ):
        res = verify_answer({
            "user_message": "who approves WFH",
            "retrieved_chunks": [_chunk()],
            "answer": "Both the Team Lead and Vikas Sir must approve WFH [1].",
            "confidence": "High",
        })

    assert res["verification_passed"] is True
    assert res["confidence"] == "High"


def test_verify_answer_caps_confidence_on_gemini_outage():
    with patch(
        "app.graph.nodes.verification.verify_answer.generate_content_safe",
        side_effect=CircuitOpenError("open"),
    ):
        res = verify_answer({
            "user_message": "who approves WFH",
            "retrieved_chunks": [_chunk()],
            "answer": "Team Lead and Vikas Sir approve [1].",
            "confidence": "High",
        })

    assert res["confidence"] == "Medium"


@pytest.mark.real_verification
def test_compiled_graph_retries_once_on_softened_constraint_and_succeeds():
    classify_resp = MagicMock(parsed=IntentionClassification(intention="informational"))
    bad_synth = MagicMock(text="Either the Team Lead or Vikas Sir can approve.")
    fixed_synth = MagicMock(text="Both the Team Lead and Vikas Sir must approve [1].")

    fail_judgment = VerificationJudgment(
        is_grounded=True,
        supported_claim_ratio=0.5,
        constraint_preserved=False,
        unsupported_claims=["Softened AND to either/or"],
        reason="Changed AND to OR",
    )
    pass_judgment = VerificationJudgment(
        is_grounded=True,
        supported_claim_ratio=1.0,
        constraint_preserved=True,
        unsupported_claims=[],
        reason="Exact AND rule preserved.",
    )

    with patch("app.graph.nodes.routing.classify_intention.generate_content_safe", return_value=classify_resp), \
         patch("app.graph.nodes.retrieval.retrieve.hybrid_search", return_value=[_chunk()]), \
         patch("app.graph.nodes.generation.synthesize.generate_content_safe", return_value=bad_synth), \
         patch("app.graph.nodes.retry.correct_answer.generate_content_safe", return_value=fixed_synth) as retry_call, \
         patch(
             "app.graph.nodes.verification.verify_answer.generate_content_safe",
             side_effect=[MagicMock(parsed=fail_judgment), MagicMock(parsed=pass_judgment)],
         ):
        result = build_graph().invoke({"user_message": "who approves WFH"})

    retry_call.assert_called_once()
    assert result["verification_passed"] is True
    assert result["verification_attempts"] == 1
    assert "Both the Team Lead and Vikas Sir" in result["answer"]
    assert result["confidence"] == "High"


@pytest.mark.real_verification
def test_compiled_graph_downgrades_to_low_when_retry_still_fails():
    classify_resp = MagicMock(parsed=IntentionClassification(intention="informational"))
    bad_synth = MagicMock(text="Unverified claim.")
    still_bad = MagicMock(text="Still unverified claim.")
    fail_judgment = VerificationJudgment(
        is_grounded=False,
        supported_claim_ratio=0.2,
        constraint_preserved=True,
        unsupported_claims=["Fabricated policy detail"],
        reason="Unsupported claim",
    )

    with patch("app.graph.nodes.routing.classify_intention.generate_content_safe", return_value=classify_resp), \
         patch("app.graph.nodes.retrieval.retrieve.hybrid_search", return_value=[_chunk()]), \
         patch("app.graph.nodes.generation.synthesize.generate_content_safe", return_value=bad_synth), \
         patch("app.graph.nodes.retry.correct_answer.generate_content_safe", return_value=still_bad) as retry_call, \
         patch(
             "app.graph.nodes.verification.verify_answer.generate_content_safe",
             side_effect=[MagicMock(parsed=fail_judgment), MagicMock(parsed=fail_judgment)],
         ):
        result = build_graph().invoke({"user_message": "who approves WFH"})

    retry_call.assert_called_once()
    assert result["verification_passed"] is False
    assert result["confidence"] == "Low"


def test_deterministic_guard_catches_out_of_range_citations():
    issues = _check_deterministic_constraints(
        "PTO requires manager sign-off [3] and HR notice [F2].",
        [_chunk()],
        [],
    )
    assert any("[3]" in issue for issue in issues)


def test_verify_answer_forces_low_confidence_on_abstention_answer():
    with patch("app.graph.nodes.verification.verify_answer.generate_content_safe") as mock_llm:
        res = verify_answer({
            "user_message": "What is full-time PTO quota?",
            "retrieved_chunks": [_chunk(score=0.9)],
            "answer": "The provided excerpts and verified facts do not contain that rule.",
            "confidence": "Medium",
        })

    mock_llm.assert_not_called()
    assert res["verification_passed"] is True
    assert res["confidence"] == "Low"
