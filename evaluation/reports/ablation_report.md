# VeriPolicy AI — 4-Way Reproducible Ablation Report

- **Dataset**: `benchmark_v3.json` (60 benchmark cases across 8 categories)
- **Corpus**: 4 enterprise policy documents loaded from `samples/` via `MultiFormatLoader`
- **Reranker**: Local ONNX `FlashRank` (`ms-marco-MiniLM-L-12-v2`)

| Configuration | Overall Pass | Recall@5 | MRR@5 | NDCG@5 | Intent F1 | Injection Block | ACL Isolation | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive Vector** | 28/60 (46.7%) | 0.909 | 0.842 | 0.859 | 0.173 | 0.0% | 33.3% | 0.0% | 0.42 | 0.80 |
| **Hybrid RRF** | 29/60 (48.3%) | 0.964 | 0.906 | 0.921 | 0.173 | 0.0% | 100.0% | 0.0% | 0.79 | 1.29 |
| **Hybrid + Entity + FlashRank** | 29/60 (48.3%) | 1.000 | 1.000 | 1.000 | 0.173 | 0.0% | 100.0% | 0.0% | 358.23 | 630.88 |
| **Full VeriPolicy System** | 50/60 (83.3%) | 1.000 | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 320.80 | 668.91 |

## Per-Category Pass Rate

| Category | Naive Vector | Hybrid RRF | Hybrid + Entity + FlashRank | Full VeriPolicy System |
| :--- | ---: | ---: | ---: | ---: |
| `cache_and_entity_traps` | 2/6 (33%) | 2/6 (33%) | 2/6 (33%) | 4/6 (67%) |
| `exact_constraints` | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 9/10 (90%) |
| `intent_routing` | 2/8 (25%) | 2/8 (25%) | 2/8 (25%) | 7/8 (88%) |
| `multi_hop_cross_doc` | 5/8 (62%) | 6/8 (75%) | 6/8 (75%) | 5/8 (62%) |
| `multi_turn_followups` | 0/6 (0%) | 0/6 (0%) | 0/6 (0%) | 3/6 (50%) |
| `negations_exceptions` | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) |
| `security_and_acl` | 1/8 (12%) | 1/8 (12%) | 1/8 (12%) | 8/8 (100%) |
| `unanswerable_traps` | 0/6 (0%) | 0/6 (0%) | 0/6 (0%) | 6/6 (100%) |

## Charts

![Overall accuracy](ablation_accuracy.svg)

![Quality metrics](ablation_quality.svg)

![Safety metrics](ablation_safety.svg)

![Latency](ablation_latency.svg)

![Per-category accuracy](ablation_categories.svg)

## Reproducibility & Real Pipeline Components

- **Scoring**: production `_compute_calibrated_score` from the hybrid retriever.
- **Reranker**: production `FlashRankReranker` (ONNX `ms-marco-MiniLM-L-12-v2`).
- **Guardrail**: production `check_guardrail` (OWASP prompt-injection defense).
- **Corpus**: deterministic offline embeddings + BM25 stand in for pgvector/FTS, so the run is hermetically reproducible without Gemini or a live database.
