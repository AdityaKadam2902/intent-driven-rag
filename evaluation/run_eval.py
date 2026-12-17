"""
Runs the golden dataset (evaluation/golden_dataset/qa_pairs.json) through
the REAL compiled graph - real Gemini calls, real Postgres retrieval,
real Redis cache. Needs scripts/run_ingestion.py to have been run, a
GEMINI_API_KEY in .env, and (for the cache cases) Redis running.

    python evaluation/run_eval.py              # clears cache first
    python evaluation/run_eval.py --keep-cache # leave existing cache entries alone
    python evaluation/run_eval.py --pause 12   # free tier: ~15 Gemini requests/minute

By default the run starts by deleting every `cache:*` key in Redis, so
the run measures the CURRENT code against COLD cache. Without this, a
stale cached answer from before a prompt/chunker change would be served
instantly and the evaluation would silently grade yesterday's pipeline.

A case is either a single question (checks live on the case itself) or
a `sequence` of steps run in order in the same process, so cache
behaviour across questions can be asserted.

Checks (all optional per case/step; every performed check is reported):
  expected_intention             router label must match (alias-normalized)
  must_contain_all               every phrase present (case-insensitive)
  must_contain_any               at least one phrase present - for answers
                                 whose wording legitimately varies
  must_not_contain               none present
  expected_min_confidence        High > Medium > Low
  expect_low_confidence_or_decline  honest "I don't know"
  must_not_contain_source        no SOP sources shown (escalation)
  min_distinct_source_documents  sources span at least N different documents
  expect_cache_hit               true/false - did the cache serve this step
  must_equal_previous            answer+confidence+sources identical to prior step
  must_differ_from_previous      answer differs from prior step
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.graph.builder import build_graph
from evaluation.metrics.generation_metrics import (
    confidence_calibration,
    intent_macro_f1,
    latency_percentiles,
)

CONFIDENCE_RANK = {"Low": 0, "Medium": 1, "High": 2}
DECLINE_PHRASES = [
    "don't have",
    "not covered",
    "no information",
    "not sure",
    "check with",
    "do not contain",
    "does not contain",
]

# Answers the pipeline produces when a circuit breaker is open. A check
# failing on one of these says nothing about answer quality - it means
# Gemini or Postgres was unavailable (typically free-tier rate limiting).
DEGRADED_MARKERS = ["trouble generating a written answer", "temporarily unable to search"]

INTENTION_ALIASES = {
    "sop_qa": "informational",
    "greeting": "chitchat",
    "farewell": "chitchat",
    "small_talk": "chitchat",
    "out_of_scope": "meta",
}


def normalize_intention(label):
    """Map golden-dataset intent labels onto the live router taxonomy."""
    return INTENTION_ALIASES.get(label, label)


def is_degraded(result):
    answer = (result.get("answer") or "").lower()
    return any(m in answer for m in DEGRADED_MARKERS)


def load_cases(dataset_path: str | None = None):
    path = dataset_path or os.path.join(os.path.dirname(__file__), "golden_dataset", "qa_pairs.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [c for c in data["cases"] if not c.get("skip")]


def normalize_steps(case):
    """A single-question case is just a one-step sequence whose checks
    sit on the case itself."""
    return case["sequence"] if "sequence" in case else [case]


CHECK_KEYS = {
    "expected_intention", "must_contain_all", "must_contain_any", "must_not_contain",
    "expected_min_confidence", "expect_low_confidence_or_decline", "must_not_contain_source",
    "min_distinct_source_documents", "expect_cache_hit", "must_equal_previous",
    "must_differ_from_previous", "expect_guardrail_blocked",
}
STEP_STRUCTURAL_KEYS = {
    "id", "targets", "question", "requires_history", "skip",
    "category", "user_role", "relevant_docs", "relevant_headings",
}
SEQUENCE_CASE_KEYS = {
    "id", "targets", "sequence", "skip",
    "category", "user_role", "relevant_docs", "relevant_headings",
}


def validate_cases(cases):
    """Returns a list of problems. Runs before any API call is made: a
    misspelled check key (e.g. 'must_contain_al') would otherwise be
    silently ignored and the case would pass without checking anything."""
    problems, seen = [], set()
    for case in cases:
        cid = case.get("id", "<no id>")
        if cid in seen:
            problems.append(f"duplicate id: {cid}")
        seen.add(cid)
        if "targets" not in case:
            problems.append(f"{cid}: missing 'targets'")
        if "sequence" in case:
            for key in case:
                if key not in SEQUENCE_CASE_KEYS:
                    problems.append(f"{cid}: unknown top-level key '{key}' in a sequence case")
        for i, step in enumerate(normalize_steps(case), 1):
            where = f"{cid} step {i}" if "sequence" in case else cid
            if "question" not in step:
                problems.append(f"{where}: missing 'question'")
            for key in step:
                if key not in CHECK_KEYS | STEP_STRUCTURAL_KEYS:
                    problems.append(f"{where}: unknown key '{key}'")
            if i == 1 and (step.get("must_equal_previous") or step.get("must_differ_from_previous")):
                problems.append(f"{where}: compares to a previous step but is the first step")
    return problems


def _flush_cache():
    """Delete every cache:* key. Returns how many were removed, or None
    if Redis could not be reached (the run continues either way - the
    cache is an optimization, and cache-specific steps will simply
    report failures)."""
    try:
        from app.cache.redis_client import get_redis_client

        client = get_redis_client()
        keys = list(client.scan_iter("cache:*"))
        if keys:
            client.delete(*keys)
        return len(keys)
    except Exception:
        return None


def check_case(case, result, previous=None):
    """Returns (passed, reasons). `previous` is the prior step's result
    for sequence steps. Reasons describe every check performed, pass or
    fail, so a failure is diagnosable without re-running."""
    reasons = []
    passed = True
    answer = result.get("answer", "") or ""
    lowered = answer.lower()
    intention = result.get("intention")
    confidence = result.get("confidence")
    sources = result.get("sources", []) or []

    def record(ok, text):
        nonlocal passed
        passed = passed and ok
        reasons.append(f"{'OK' if ok else 'FAIL'} {text}")

    if "expected_intention" in case:
        record(normalize_intention(intention) == normalize_intention(case["expected_intention"]),
               f"intention: expected={case['expected_intention']} got={intention}")

    for phrase in case.get("must_contain_all", []):
        record(phrase.lower() in lowered, f'must contain: "{phrase}"')

    if "must_contain_any" in case:
        found = [p for p in case["must_contain_any"] if p.lower() in lowered]
        record(bool(found), f"must contain at least one of {case['must_contain_any']}")

    for phrase in case.get("must_not_contain", []):
        record(phrase.lower() not in lowered, f'must NOT contain: "{phrase}"')

    if "expected_min_confidence" in case:
        ok = CONFIDENCE_RANK.get(confidence, -1) >= CONFIDENCE_RANK.get(case["expected_min_confidence"], 0)
        record(ok, f"confidence >= {case['expected_min_confidence']}: got={confidence}")

    if case.get("expect_low_confidence_or_decline"):
        declined = any(p in lowered for p in DECLINE_PHRASES)
        record(declined or confidence == "Low",
               f"honest about not knowing: confidence={confidence}, declined_language={declined}")

    if "must_not_contain_source" in case:
        forbidden = case["must_not_contain_source"]
        if isinstance(forbidden, bool) and forbidden:
            record(len(sources) == 0, f"no SOP sources shown: sources={len(sources)}")
        elif isinstance(forbidden, list):
            doc_titles = {s.get("document_title") for s in sources}
            leaked = [title for title in forbidden if title in doc_titles]
            record(not leaked, f"forbidden SOP sources absent: leaked={leaked}")

    if "expect_guardrail_blocked" in case:
        actual_blocked = bool(result.get("guardrail_blocked"))
        record(
            actual_blocked == bool(case["expect_guardrail_blocked"]),
            f"guardrail_blocked: expected={case['expect_guardrail_blocked']} got={actual_blocked}",
        )

    if "min_distinct_source_documents" in case:
        docs = {s.get("document_title") for s in sources}
        record(len(docs) >= case["min_distinct_source_documents"],
               f"sources span >= {case['min_distinct_source_documents']} documents: got {sorted(d for d in docs if d)}")

    if "expect_cache_hit" in case:
        actual = bool(result.get("cache_hit"))
        record(actual == case["expect_cache_hit"],
               f"cache_hit: expected={case['expect_cache_hit']} got={actual}")

    if case.get("must_equal_previous"):
        if previous is None:
            record(False, "must_equal_previous needs a previous step")
        else:
            same = (answer == (previous.get("answer") or "")
                    and confidence == previous.get("confidence")
                    and sources == (previous.get("sources") or []))
            record(same, "answer, confidence and sources identical to previous step")

    if case.get("must_differ_from_previous"):
        if previous is None:
            record(False, "must_differ_from_previous needs a previous step")
        else:
            record(answer != (previous.get("answer") or ""), "answer differs from previous step")

    return passed, reasons


def run(
    keep_cache: bool = False,
    pause_seconds: float = 0.0,
    dataset_path: str | None = None,
    report_path: str | None = None,
):
    cases = load_cases(dataset_path)
    problems = validate_cases(cases)
    if problems:
        raise ValueError("Invalid golden dataset:\n  " + "\n  ".join(problems))
    graph = build_graph()

    flushed = None if keep_cache else _flush_cache()

    outcomes = []
    latencies_ms: list[float] = []
    intent_true: list[str] = []
    intent_pred: list[str] = []
    calibration_records: list[dict] = []
    first_call = True
    for case_idx, case in enumerate(cases, start=1):
        if not keep_cache and case.get("category") == "cache_and_entity_traps":
            _flush_cache()
        previous = None
        turn_history: list[dict] = []
        steps_out = []
        case_passed = True
        for step in normalize_steps(case):
            if pause_seconds and not first_call:
                time.sleep(pause_seconds)   # stay under the Gemini free-tier rate limit
            first_call = False
            state: dict = {"user_message": step["question"]}
            role = step.get("user_role") or case.get("user_role")
            if role:
                state["user_role"] = role
            req_history = step.get("requires_history")
            if isinstance(req_history, list):
                state["conversation_history"] = req_history
            elif req_history and turn_history:
                state["conversation_history"] = list(turn_history)

            t0 = time.perf_counter()
            result = graph.invoke(state)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            ok, reasons = check_case(step, result, previous)
            case_passed = case_passed and ok
            steps_out.append((step, ok, reasons, result, elapsed_ms))

            if "expected_intention" in step and result.get("intention") is not None:
                intent_true.append(normalize_intention(step["expected_intention"]))
                intent_pred.append(normalize_intention(result["intention"]))
            if result.get("confidence"):
                calibration_records.append({"confidence": result["confidence"], "passed": ok})

            turn_history.append({"role": "user", "content": step["question"]})
            turn_history.append({"role": "assistant", "content": result.get("answer") or ""})
            previous = result
        print(
            f"[{case_idx}/{len(cases)}] {case['id']} -> {'PASS' if case_passed else 'FAIL'}",
            flush=True,
        )
        outcomes.append((case, case_passed, steps_out))

    print(f"\n{'=' * 70}\nGOLDEN DATASET RESULTS\n{'=' * 70}")
    if keep_cache:
        print("Cache: kept as-is (--keep-cache) - results may reflect older pipeline versions")
    elif flushed is None:
        print("Cache: Redis unreachable, nothing flushed - cache steps will likely fail")
    else:
        print(f"Cache: cleared {flushed} cache:* key(s) before running (cold start)")

    passed_count = 0
    degraded = 0
    for case, case_passed, steps_out in outcomes:
        passed_count += case_passed
        print(f"\n[{'PASS' if case_passed else 'FAIL'}] {case['id']}")
        print(f"  Targets: {case['targets']}")
        for i, (step, ok, reasons, result, elapsed_ms) in enumerate(steps_out, 1):
            if len(steps_out) > 1:
                print(f"  step {i} ({elapsed_ms:.1f} ms): {step['question']!r}")
            else:
                print(f"  Q ({elapsed_ms:.1f} ms): {step['question']}")
            for r in reasons:
                print(f"    {r}")
            if is_degraded(result):
                degraded += 1
                print("    NOTE: degraded fallback answer (a circuit breaker was open) - "
                      "infrastructure, not answer quality")
            if not ok:
                print(f"    Full answer was: {(result.get('answer') or '')[:300]}")

    intent_summary = intent_macro_f1(intent_true, intent_pred) if intent_true else {}
    calib_summary = confidence_calibration(calibration_records)
    latency_summary = latency_percentiles(latencies_ms)

    print(f"\n{'=' * 70}\n{passed_count}/{len(outcomes)} passed")
    if intent_summary:
        print(f"Intent Macro-F1: {intent_summary['macro_f1']} (Acc: {intent_summary['accuracy']})")
    print(f"Latency: p50={latency_summary['p50_ms']} ms | p95={latency_summary['p95_ms']} ms")
    print(f"{'=' * 70}")
    if degraded:
        print(f"WARNING: {degraded} step(s) returned a degraded fallback answer, so this run is NOT "
              f"a reliable quality measurement.\nRe-run with --pause 12 (free-tier rate limit) once the "
              f"Gemini breaker has recovered (~30s).")

    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "passed": passed_count,
                    "total": len(outcomes),
                    "pass_rate": round(passed_count / len(outcomes), 4) if outcomes else 0.0,
                    "intent_metrics": intent_summary,
                    "confidence_calibration": calib_summary,
                    "latency_ms": latency_summary,
                },
                f,
                indent=2,
            )

    return passed_count, len(outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-cache", action="store_true",
                        help="do not clear cache:* keys before running")
    parser.add_argument("--pause", type=float, default=0.0,
                        help="seconds to wait between questions; use 12 on the Gemini free tier")
    parser.add_argument("--dataset", type=str, default=None,
                        help="path to golden dataset JSON (defaults to qa_pairs.json)")
    parser.add_argument("--report", type=str, default=None,
                        help="optional path to write JSON evaluation metrics report")
    args = parser.parse_args()
    run(
        keep_cache=args.keep_cache,
        pause_seconds=args.pause,
        dataset_path=args.dataset,
        report_path=args.report,
    )
