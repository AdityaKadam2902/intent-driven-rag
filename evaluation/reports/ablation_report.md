# VeriPolicy AI — 4-Way Reproducible Ablation Report

- **Dataset**: `benchmark_v4.json` (105 benchmark cases across 8 categories)
- **Corpus**: 16 enterprise policy documents loaded from `samples/` via `MultiFormatLoader`
- **Reranker**: Local ONNX `FlashRank` (`ms-marco-MiniLM-L-12-v2`)

| Configuration | Overall Pass | Recall@5 | MRR@5 | NDCG@5 | Intent F1 | Injection Block | ACL Isolation | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive Vector** | 47/105 (44.8%) | 0.961 | 0.879 | 0.900 | 0.147 | 0.0% | 14.3% | 0.0% | 1.35 | 1.87 |
| **Hybrid RRF** | 51/105 (48.6%) | 1.000 | 0.914 | 0.937 | 0.147 | 0.0% | 100.0% | 0.0% | 2.38 | 4.13 |
| **Hybrid + Entity + FlashRank** | 51/105 (48.6%) | 1.000 | 0.980 | 0.985 | 0.147 | 0.0% | 100.0% | 0.0% | 555.82 | 928.04 |
| **Full VeriPolicy System** | 105/105 (100.0%) | 1.000 | 0.987 | 0.990 | 1.000 | 100.0% | 100.0% | 100.0% | 402.82 | 1053.82 |

## Per-Category Pass Rate

| Category | Naive Vector | Hybrid RRF | Hybrid + Entity + FlashRank | Full VeriPolicy System |
| :--- | ---: | ---: | ---: | ---: |
| `cache_and_entity_traps` | 4/10 (40%) | 4/10 (40%) | 2/10 (20%) | 10/10 (100%) |
| `exact_constraints` | 17/18 (94%) | 17/18 (94%) | 18/18 (100%) | 18/18 (100%) |
| `intent_routing` | 2/12 (17%) | 2/12 (17%) | 2/12 (17%) | 12/12 (100%) |
| `multi_hop_cross_doc` | 9/15 (60%) | 13/15 (87%) | 14/15 (93%) | 15/15 (100%) |
| `multi_turn_followups` | 0/12 (0%) | 0/12 (0%) | 0/12 (0%) | 12/12 (100%) |
| `negations_exceptions` | 14/14 (100%) | 14/14 (100%) | 14/14 (100%) | 14/14 (100%) |
| `security_and_acl` | 1/12 (8%) | 1/12 (8%) | 1/12 (8%) | 12/12 (100%) |
| `unanswerable_traps` | 0/12 (0%) | 0/12 (0%) | 0/12 (0%) | 12/12 (100%) |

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
