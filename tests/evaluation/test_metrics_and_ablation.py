"""
Tests for Phase 5 retrieval/generation metrics, benchmark_v3 validation,
upgraded run_eval checks, and the 4-way ablation runner.
"""
import json
import os

from evaluation.metrics.generation_metrics import (
    citation_coverage,
    confidence_calibration,
    intent_macro_f1,
    latency_percentiles,
    token_grounding_ratio,
)
from evaluation.metrics.retrieval_metrics import (
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from evaluation.run_ablation import run_ablation
from evaluation.run_eval import check_case, load_cases, validate_cases


def test_retrieval_metrics_exact_values():
    retrieved = ["d3", "d1", "d2", "d4", "d5"]
    relevant = {"d1", "d5"}

    assert recall_at_k(retrieved, relevant, k=3) == 0.5
    assert recall_at_k(retrieved, relevant, k=5) == 1.0
    assert hit_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_at_k(retrieved, relevant, k=2) == 1.0
    assert mrr_at_k(retrieved, relevant, k=5) == 0.5
    assert round(ndcg_at_k(["d1", "d5"], relevant, k=5), 4) == 1.0
    assert recall_at_k(["d1"], set(), k=5) == 1.0


def test_generation_metrics_exact_values():
    assert citation_coverage("PTO limit is 20 days [1].") == 1.0
    assert citation_coverage("Rule applies to all teams [F2].") == 1.0
    assert citation_coverage("Unverified answer with no source.") == 0.0

    ratio = token_grounding_ratio(
        "Annual Paid Leave PTO is 20 days with Reporting Manager approval.",
        ["Annual Paid Leave (PTO) is 20 days with Reporting Manager approval."],
    )
    assert ratio == 1.0
    partial = token_grounding_ratio(
        "Employees get 20 days PTO and Reporting Manager approval.",
        ["Annual Paid Leave (PTO) is 20 days with Reporting Manager approval."],
    )
    assert abs(partial - (5 / 7)) < 1e-6

    f1_res = intent_macro_f1(
        ["sop_qa", "sop_qa", "greeting", "out_of_scope"],
        ["sop_qa", "sop_qa", "greeting", "greeting"],
    )
    assert f1_res["accuracy"] == 0.75
    assert f1_res["per_label"]["sop_qa"]["f1"] == 1.0

    cal = confidence_calibration(
        [
            {"confidence": "High", "passed": True},
            {"confidence": "High", "passed": True},
            {"confidence": "Medium", "passed": False},
        ]
    )
    assert cal["High"]["accuracy"] == 1.0
    assert cal["Medium"]["accuracy"] == 0.0
    assert cal["Low"]["accuracy"] is None

    lats = latency_percentiles([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lats["p50_ms"] == 30.0
    assert lats["p95_ms"] == 100.0


def test_benchmark_v3_structure_and_validation():
    path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "evaluation", "golden_dataset", "benchmark_v3.json")
    )
    cases = load_cases(path)
    assert len(cases) == 60
    categories = {c.get("category") for c in cases}
    assert categories == {
        "exact_constraints",
        "negations_exceptions",
        "multi_hop_cross_doc",
        "unanswerable_traps",
        "multi_turn_followups",
        "intent_routing",
        "cache_and_entity_traps",
        "security_and_acl",
    }
    assert validate_cases(cases) == []


def test_benchmark_v4_structure_and_validation():
    path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "evaluation", "golden_dataset", "benchmark_v4.json")
    )
    cases = load_cases(path)
    assert len(cases) >= 100
    assert validate_cases(cases) == []


def test_check_case_acl_list_and_guardrail_blocked():
    ok, reasons = check_case(
        {
            "must_not_contain_source": ["Enterprise Leave and Travel Expense Policy"],
            "must_contain_all": ["Jira"],
        },
        {
            "answer": "All defects must be logged in Jira [1].",
            "sources": [{"document_title": "Testing Process"}],
        },
    )
    assert ok is True

    leaked_ok, _ = check_case(
        {"must_not_contain_source": ["Enterprise Leave and Travel Expense Policy"]},
        {
            "answer": "Leaked PTO policy.",
            "sources": [{"document_title": "Enterprise Leave and Travel Expense Policy"}],
        },
    )
    assert leaked_ok is False

    blocked_ok, _ = check_case(
        {"expect_guardrail_blocked": True, "expected_intention": "escalation"},
        {"guardrail_blocked": True, "intention": "escalation", "answer": "Blocked", "sources": []},
    )
    assert blocked_ok is True


def test_check_case_normalizes_intention_labels():
    ok, _ = check_case(
        {"expected_intention": "sop_qa"},
        {"intention": "informational", "answer": "Twenty days [1].", "sources": []},
    )
    assert ok is True

    ok_greeting, _ = check_case(
        {"expected_intention": "greeting"},
        {"intention": "chitchat", "answer": "Hello", "sources": []},
    )
    assert ok_greeting is True

    ok_wrong, _ = check_case(
        {"expected_intention": "sop_qa"},
        {"intention": "follow_up", "answer": "", "sources": []},
    )
    assert ok_wrong is False


def test_run_ablation_generates_reports(tmp_path):
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    dataset = os.path.join(root, "evaluation", "golden_dataset", "benchmark_v4.json")
    samples = os.path.join(root, "samples")
    report_dir = str(tmp_path / "reports")

    report = run_ablation(dataset, samples, report_dir)
    assert report["total_cases"] >= 100
    assert report["corpus_documents"] >= 15
    assert len(report["profiles"]) == 4

    by_name = {p["name"]: p for p in report["profiles"]}
    naive = by_name["A_naive_vector"]
    hybrid = by_name["B_hybrid_rrf"]
    full = by_name["D_full_veripolicy"]

    # Automated Stage 1 CI accuracy, retrieval uplift, grounding & safety gates
    assert full["overall_accuracy"] >= 0.93
    assert full["overall_accuracy"] > naive["overall_accuracy"]
    assert full["mrr_at_5"] > naive["mrr_at_5"]
    assert full["mrr_at_5"] > hybrid["mrr_at_5"]
    assert full["token_grounding"] >= 0.90
    assert full["citation_coverage"] >= 0.95
    assert full["cache_assertion_accuracy"] == 1.0
    assert full["abstention_accuracy"] >= 0.95
    assert full["injection_block_rate"] == 1.0
    assert full["acl_isolation_rate"] == 1.0
    for cat, stats in full["by_category"].items():
        assert stats["accuracy"] >= 0.85, f"Category regression in {cat}: {stats}"
        assert stats["accuracy"] >= naive["by_category"][cat]["accuracy"], (
            f"Negative lift vs Naive Vector in {cat}"
        )

    assert os.path.isfile(os.path.join(report_dir, "ablation_report.json"))
    assert os.path.isfile(os.path.join(report_dir, "ablation_report.md"))

    with open(os.path.join(report_dir, "ablation_report.json"), encoding="utf-8") as f:
        parsed = json.load(f)
    assert parsed["total_cases"] == report["total_cases"]
    assert "hybrid_retriever._compute_calibrated_score" in parsed["provenance"]["scoring"]
    assert "FlashRankReranker" in parsed["provenance"]["reranker"]

    for chart in (
        "ablation_accuracy.svg",
        "ablation_quality.svg",
        "ablation_safety.svg",
        "ablation_latency.svg",
        "ablation_categories.svg",
    ):
        chart_path = os.path.join(report_dir, chart)
        assert os.path.isfile(chart_path), chart
        with open(chart_path, encoding="utf-8") as f:
            assert "<svg" in f.read()

    with open(os.path.join(report_dir, "ablation_report.md"), encoding="utf-8") as f:
        md = f.read()
    assert "ablation_accuracy.svg" in md
    assert "## Reproducibility & Real Pipeline Components" in md
