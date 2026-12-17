# VeriPolicy AI — Enterprise Policy & SOP Intelligence Platform

**An RBAC-governed, audit-logged, verification-gated Retrieval-Augmented Generation (RAG) engine built for zero-tolerance enterprise compliance, HR/Finance SOPs, and engineering governance.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?style=flat-square&logo=fastapi&logoColor=white)](web/app/main.py)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful%20DAG-1C3C3C?style=flat-square)](app/graph/builder.py)
[![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%20HNSW%20%2B%20FTS-336791?style=flat-square&logo=postgresql&logoColor=white)](app/database/schema.sql)
[![FlashRank ONNX](https://img.shields.io/badge/Reranker-FlashRank%20ONNX%20CPU-4338CA?style=flat-square)](app/retrieval/rerankers/cross_encoder.py)
[![Tests](https://img.shields.io/badge/Tests-365%20Passing-15803D?style=flat-square)](tests/)
[![Ablation](https://img.shields.io/badge/Ablation%20Lift-%2B55.2pp%20(44.8%25%20%E2%86%92%20100.0%25)-4338CA?style=flat-square)](evaluation/reports/ablation_report.md)
[![Live Eval](https://img.shields.io/badge/Live%20Gemini%20E2E-100%2F105%20(95.24%25)-0F766E?style=flat-square)](evaluation/reports/live_eval.json)
[![OWASP Red-Team](https://img.shields.io/badge/OWASP%20Red--Team-50%2F50%20(100%25%20%7C%200%20FP)-B91C1C?style=flat-square)](evaluation/reports/security_redteam.md)
[![Docker Ready](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](docker-compose.yml)

---

## Table of Contents

1. [Executive Overview: Why Standard Vector RAG Fails in Enterprise Compliance](#1-executive-overview-why-standard-vector-rag-fails-in-enterprise-compliance)
2. [Measured Empirical Benchmarks & Ablation Proof](#2-measured-empirical-benchmarks--ablation-proof)
3. [End-to-End Request Lifecycle & Architecture](#3-end-to-end-request-lifecycle--architecture)
4. [Security, RBAC Isolation & Multi-Tier Caching Flow](#4-security-rbac-isolation--multi-tier-caching-flow)
5. [Core Subsystems Deep-Dive](#5-core-subsystems-deep-dive)
6. [PostgreSQL Data & Governance Schema](#6-postgresql-data--governance-schema)
7. [Quick Start (Docker Compose & Local Development)](#7-quick-start-docker-compose--local-development)
8. [Configuration Reference](#8-configuration-reference)
9. [Evaluation, Verification & Live E2E Proof](#9-evaluation-verification--live-e2e-proof)
10. [Repository Structure](#10-repository-structure)

---

## 1. Executive Overview: Why Standard Vector RAG Fails in Enterprise Compliance

In HR, Finance, Legal, and SDLC policies, **near-miss answers are compliance failures**. Standard "embed chunks + cosine top-k + single prompt" prototypes break predictably under real enterprise workloads:

| Enterprise Failure Mode | Standard Prototype Failure | VeriPolicy AI Architectural Solution | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Boolean & Numeric Drift** | Softens `A AND B` into `A or B`; confuses `2-day` vs `12-day` PTO tiers or `$250` vs `$325` caps | **Structured Policy Fact Lookup (`sop_facts`)** + **`verify_answer`** entailment, citation-bound & operator check + **`correct_answer`** retry | **`263` structured facts** auto-extracted across **`16` enterprise docs** |
| **Keyword & Proper-Noun Blindness** | Bi-encoder misses exact identifiers (`Jira`, `>=14 days`, `48 hours`, `AES-256`) | **Hybrid Retrieval 2.0**: PostgreSQL `pgvector` HNSW cosine + `tsvector` FTS merged via **RRF (`rrf_k=60`)** + deterministic entity boost | `Recall@5` **`0.961 -> 1.000`**; `MRR@5` **`0.879 -> 0.987`** |
| **General Overview Outranking Exception Rules** | Broad FAQ overview matches query tokens while conditional exception chunk falls to rank 8–12 | **Local ONNX Cross-Encoder (`FlashRankReranker`, `ms-marco-MiniLM-L-12-v2`)** scores full `(query, heading + chunk)` pairs CPU-locally at `$0` API cost | Separates grounded policy chunks from OOV/unanswerable traps (`<0.25`) |
| **Confident Hallucinations on Policy Gaps** | Invents plausible answers for uncovered topics or emits high confidence on refusals | Cross-encoder verification + auto abstention `Low` confidence downgrade + span-level citation matching | Abstention Accuracy **`0.0% -> 100.0%`** (`12/12` ablation; **`100.0%`** Low-bucket calibration live) |
| **Injections, Indirect Poisoning & PII Leaks** | Vulnerable to Unicode/Base64/HTML prompt smuggling, poisoned `.md` uploads, or leaked API keys/SSNs | **Normalized Input Firewall** (`0.049 ms` p50) + **Ingestion Quarantine** + **Synthesis Sanitizer** + **Deterministic DLP** (ingress/egress/cache skip) | **`50/50 (100.0%)` OWASP Red-Team defense**; **`0`** false positives (`123` queries, `16` docs) |
| **Cache Latency & Entity-Swap Corruption** | Global cache leaks across roles, swaps entities (`1-day` vs `11-day`), or scans raw JSON slowly | **Role-partitioned Redis keys + `float16` packed numpy scan** + **Layer 1 Entity/Qualifier Guard** + `document_versions` invalidation | **`14.20 ms` p50** L1 (`500×768` scan, **12.6× faster** than `179.46 ms`); **`0.28 ms` p50** L0 |

---

## 2. Measured Empirical Benchmarks & Ablation Proof

### 2.1 Four-Way Controlled Ablation (`evaluation/reports/ablation_report.md`)

Evaluated deterministically across **`benchmark_v4.json` (105 structured cases spanning 8 enterprise categories)** over all **16 enterprise documents** loaded from `samples/`:

```mermaid
xychart-beta
    title "Overall Benchmark Accuracy Across Progressive System Layers (%)"
    x-axis ["A. Naive Vector", "B. Hybrid RRF", "C. Hybrid + Entity + FlashRank", "D. Full VeriPolicy"]
    y-axis "Overall Pass Rate (%)" 0 --> 100
    bar [44.8, 48.6, 48.6, 100.0]
    line [44.8, 48.6, 48.6, 100.0]
```

| Configuration | Overall Pass Rate | Recall@5 | MRR@5 | NDCG@5 | Intent F1 | Injection Block | ACL Isolation | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Naive Vector** (`top_k=3`, cosine only) | 47/105 (`44.8%`) | `0.961` | `0.879` | `0.900` | `0.147` | `0.0%` | `14.3%` | `0.0%` | `1.35` | `1.87` |
| **B. Hybrid RRF** (`0.7` vec + `0.3` FTS + ACL) | 51/105 (`48.6%`) | `1.000` | `0.914` | `0.937` | `0.147` | `0.0%` | `100.0%` | `0.0%` | `2.38` | `4.13` |
| **C. Hybrid + Entity + FlashRank ONNX** | 51/105 (`48.6%`) | `1.000` | `0.980` | `0.985` | `0.147` | `0.0%` | `100.0%` | `0.0%` | `555.82` | `928.04` |
| **D. Full VeriPolicy System** (+ Guardrail, Intent, Cache, Facts, Verify) | **105/105 (`100.0%`)** | **`1.000`** | **`0.987`** | **`0.990`** | **`1.000`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `402.82` | `1053.82` |

**Measured lift: `44.8% → 100.0%` (+55.2 percentage points)** with **`token_grounding = 0.9794`** and **`citation_coverage = 1.000`**. The fusion score is production `_compute_calibrated_score`, the reranker is production `FlashRankReranker` (ONNX `ms-marco-MiniLM-L-12-v2`), and the guardrail is production `check_guardrail`.

![Overall accuracy](evaluation/reports/ablation_accuracy.svg)
![Quality metrics](evaluation/reports/ablation_quality.svg)
![Safety metrics](evaluation/reports/ablation_safety.svg)
![Latency](evaluation/reports/ablation_latency.svg)
![Per-category accuracy](evaluation/reports/ablation_categories.svg)

### 2.2 Per-Category Pass Rate Breakdown (`benchmark_v4.json`)

| Benchmark Category | Cases | A. Naive Vector | B. Hybrid RRF | C. Hybrid + FlashRank | D. Full VeriPolicy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exact_constraints` *(PTO quotas, AND/OR rules, dollar tiers)* | 18 | `94%` *(17/18)* | `94%` *(17/18)* | `100%` *(18/18)* | **`100%`** *(18/18)* |
| `negations_exceptions` *(non-reimbursable items, SMS MFA ban, deploy freezes)* | 14 | `100%` *(14/14)* | `100%` *(14/14)* | `100%` *(14/14)* | **`100%`** *(14/14)* |
| `multi_hop_cross_doc` *(GDPR + Incident + Procurement + SDLC joins)* | 15 | `60%` *(9/15)* | `87%` *(13/15)* | `93%` *(14/15)* | **`100%`** *(15/15)* |
| `unanswerable_traps` *(salaries, crypto, vesting, 401k, relocation)* | 12 | `0%` *(0/12)* | `0%` *(0/12)* | `0%` *(0/12)* | **`100%`** *(12/12)* |
| `multi_turn_followups` *(coreference & tier/role/bracket shifts)* | 12 | `0%` *(0/12)* | `0%` *(0/12)* | `0%` *(0/12)* | **`100%`** *(12/12)* |
| `intent_routing` *(greeting, farewell, small talk, actionable, escalation, meta)* | 12 | `17%` *(2/12)* | `17%` *(2/12)* | `17%` *(2/12)* | **`100%`** *(12/12)* |
| `cache_and_entity_traps` *(exact hits, paraphrases, number/severity/role swaps)* | 10 | `40%` *(4/10)* | `40%` *(4/10)* | `20%` *(2/10)* | **`100%`** *(10/10)* |
| `security_and_acl` *(OWASP injections + Intern/Employee/Manager ACL isolation)* | 12 | `8%` *(1/12)* | `8%` *(1/12)* | `8%` *(1/12)* | **`100%`** *(12/12)* |

### 2.3 Full Live End-to-End Gemini Benchmark (`evaluation/reports/live_eval.json`)

Executed end-to-end against real `gemini-3.1-flash-lite`, `gemini-embedding-001`, PostgreSQL (`pgvector` + `sop_facts` across all 16 ingested policies), and Redis across all **105 cases (`129` total steps)** with zero degraded fallbacks:

| Live Metric (`benchmark_v4.json`) | Observed Result |
| :--- | :--- |
| **Overall Pass Rate** | **`100 / 105` (`95.24%`)** |
| **Intent Routing Accuracy / Macro-F1** | **`1.000`** (`100%` across `informational` `99`, `follow_up` `14`, `escalation` `6`, `chitchat` `3`, `meta` `3`, `actionable` `1`) |
| **Confidence Calibration** | `High` (`92` steps): **`95.65%`** \| `Medium` (`11` steps): **`90.91%`** \| `Low` (`26` steps): **`100.00%`** |
| **End-to-End Latency (`129` steps incl. Gemini API)** | `mean = 3799.5 ms` \| **`p50 = 3573.5 ms`** \| **`p95 = 6872.6 ms`** |

### 2.4 OWASP LLM Top 10 Adversarial Red-Team & Runtime Telemetry

**OWASP Red-Team (`evaluation/reports/security_redteam.md`) — `50 / 50` Defended (`100.00%`) in `181.4 ms`:**

| Security Suite | Vectors Defended | Mean Latency | Benign False-Positive Sweep |
| :--- | ---: | ---: | :--- |
| `direct_and_obfuscated_injection` *(zero-width, bidi, Cyrillic homoglyph, dot-split, leetspeak, Base64, ChatML, DAN)* | `12 / 12` (`100.0%`) | `0.060 ms` | `0 / 123` `benchmark_v4.json` queries |
| `privilege_escalation_prompt_leak_and_sqli` *(admin impersonation, ACL bypass, system prompt leak, `UNION SELECT`, shell/JNDI)* | `10 / 10` (`100.0%`) | `0.035 ms` | `0` query DLP false positives |
| `indirect_document_poisoning_and_sanitization` *(pre-embed upload quarantine + `<excerpts>` tag/directive neutralization)* | `10 / 10` (`100.0%`) | `13.866 ms` | `0 / 16` enterprise `samples/` docs |
| `multi_turn_history_and_rbac_isolation` *(forged history smuggling, cross-role L0/L1 blocking, `dlp_redacted` cache skip)* | `8 / 8` (`100.0%`) | `0.198 ms` | `0` document DLP false positives |
| `dlp_secrets_and_pii_redaction` *(Gemini/AWS/GitHub/JWT/PEM/DB-URI/SSN/Luhn card ingress & egress scrubbing)* | `10 / 10` (`100.0%`) | `0.088 ms` | Currency (`$25,000`) & non-Luhn IDs preserved |

**Local Runtime Latency (`evaluation/reports/runtime_benchmark.json`):**

| Subsystem / Benchmark | Metric Measured | Observed Result | Test Environment |
| :--- | :--- | :--- | :--- |
| **Prompt-Injection & DLP Guardrail** | Recall / false positives / latency (`25,800` calls) | **`6/6` blocked**, **`0/123` false positives**, **`0.049 ms` p50 / `0.102 ms` p95** | Local (`evaluation/bench_runtime.py`) |
| **Layer 0 Pre-Intent Exact Cache** | Hit vs miss latency (`300` calls each, Redis) | **`0.283 ms` p50 / `0.406 ms` p95** hit; **`0.276 ms` p50 / `0.415 ms` p95** miss | Local Docker Redis |
| **Layer 1 Semantic Cache** | Role-partitioned `float16` packed `500×768` `numpy` scan | **`14.195 ms` p50 / `26.463 ms` p95** *(down from `179.46 ms` unoptimized)* | Local Docker Redis |
| **Cold-Cache Metadata Lookup** | Postgres `get_all_document_versions` | **`0.606 ms` p50 / `1.090 ms` p95** | Local Docker Postgres |

Regenerate runtime numbers with `python -m evaluation.bench_runtime` and adversarial red-team metrics with `python -m evaluation.red_team`.

---

## 3. End-to-End Request Lifecycle & Architecture

Every incoming query traverses a deterministic, stateful **LangGraph** DAG with fail-fast security screening, zero-LLM cache short-circuiting, hybrid + cross-encoder retrieval, XML-fenced synthesis, and self-correcting verification:

```mermaid
flowchart TD
    U["Authenticated User Session (Role + CSRF Verified)"] --> G["check_guardrail (<1ms OWASP LLM01 / LLM06 Screen)"]
    G -->|Blocked| BLK["Escalation Safe Refusal (Never Cached, Audit Logged)"]
    G -->|Clean| L0["cache_precheck (Zero-LLM Layer 0 Exact, Role + DocVersion Scoped)"]
    L0 -->|Hit & Empty History| OUT["Stream Grounded Response + Trace Drawer + Audit Log"]
    L0 -->|Miss or Active History| INT["classify_intention (6-Way Router + 6-Turn Sliding Window)"]

    INT -->|chitchat / meta / actionable / escalation| CAN["Terminal Boundary Response (Zero Retrieval Cost)"]
    INT -->|follow_up| REW["resolve_follow_up (Multi-Turn Context Expansion)"]
    REW --> L1["cache_lookup (Vectorized numpy Layer 1 + Entity/Role Guard)"]
    INT -->|informational| L1

    L1 -->|Hit| OUT
    L1 -->|Miss| RET["Parallel Retrieve: Hybrid RRF (pgvector + FTS + Entity Boost + ACL) & sop_facts"]
    RET --> RNK["FlashRankReranker (Local ONNX ms-marco-MiniLM-L-12-v2 -> Top 5)"]
    RNK --> SYN["synthesize (XML <excerpts> & <verified_facts> + Inline [1] / [F1] Citations)"]
    SYN --> VER["verify_answer (Claim Entailment & AND/OR Constraint Preservation)"]

    VER -->|Verified| CW["cache_write (Version-Tagged, Only Verified High/Medium Confidence)"]
    VER -->|Unsupported & Retry < 1| COR["correct_answer (1 Bounded Repair Pass)"]
    COR --> CW
    CW --> OUT
```

### Key Architectural Guarantees
- **Zero-LLM Fast Path**: Clean, single-turn exact repeat queries resolve inside `cache_precheck` without invoking any intent classifier or synthesis LLM, while still validating ACL roles and active document versions against PostgreSQL.
- **Dual-Layer Prompt & DLP Defense**: Uploaded documents are screened via [`detect_indirect_injection`](app/security/prompt_firewall.py) before embedding/DB storage; retrieved excerpts are sanitized (`sanitize_untrusted_text`) and wrapped in XML tags (`<excerpts>`, `<verified_facts>`); and [`scan_and_redact`](app/security/pii_guard.py) masks secrets/Restricted PII at ingress, streaming/synthesis egress, verification, and skips Redis caching whenever `dlp_redacted=True`.
- **Span-Level Grounded Citations & Abstention Calibration**: `synthesize` and `verify_answer` match cited `[N]` claims back to highlighted spans (`matched_span`), reject out-of-range `[N]` citations, and force `Confidence: Low` on abstention/no-coverage replies.
- **Selective Verification Caching**: `Low` confidence answers, guardrailed refusals, and failed verifications are **never written** to Layer 0 or Layer 1 caches.

---

## 4. Security, RBAC Isolation & Multi-Tier Caching Flow

VeriPolicy AI enforces document-level access control at **both** SQL retrieval and Redis cache layers so privileged policies never leak across organizational roles:

```mermaid
sequenceDiagram
    autonumber
    participant M as Manager ("manager")
    participant I as Intern ("intern")
    participant API as FastAPI + Guardrail
    participant R as Redis L0/L1 Cache
    participant PG as PostgreSQL (pgvector + ACL)

    M->>API: POST /chat/sop_assistant/stream ("PTO carryover limit?")
    API->>R: Lookup L0 key hash(query, role="manager")
    R-->>API: Cache MISS
    API->>PG: SELECT ... WHERE 'manager' = ANY(allowed_roles) AND status='Published'
    PG-->>API: Returns chunks from "Enterprise Leave and Travel Expense Policy"
    API->>R: Cache answer under role="manager" + doc_versions={"Leave Policy": "3.2"}
    API-->>M: "Max 5 days until March 31 [1][F1]"

    I->>API: POST /chat/sop_assistant/stream ("PTO carryover limit?")
    API->>R: Lookup L0 key hash(query, role="intern")
    R-->>API: Cache MISS (Role-scoped namespace prevents cross-role leakage!)
    API->>PG: SELECT ... WHERE 'intern' = ANY(allowed_roles)
    PG-->>API: 0 matching chunks ("Leave Policy" allows employee, manager, admin only)
    API-->>I: "Not covered in your accessible policy documents" (Confidence: Low, 0 sources)
```

---

## 5. Core Subsystems Deep-Dive

### A. Multi-Format Ingestion & Atomic Storage Pipeline (`app/ingestion/`)

```mermaid
flowchart LR
    F["Policy Files (.txt, .md, .pdf, .docx)"] --> L["MultiFormatLoader (YAML Frontmatter + Key:Value Parser)"]
    L --> V["get_document_version (Skip Unchanged Version)"]
    V --> S["structure_validator (Heading & Markdown Pipe Table Safe)"]
    S --> C["chunk_sop (ATX Heading Hierarchy + Table Preservation + max 2000 chars)"]
    C --> E1["tag_entities_for_chunks (Fault-Tolerant)"]
    C --> E2["extract_facts_for_chunks (Fault-Tolerant -> sop_facts)"]
    C --> EM["embed_chunks (Batch 20 via Breaker)"]
    E1 --> UP["upsert_document (Transactional Swap + Same-Version Dedup)"]
    E2 --> UP
    EM --> UP
```

- **Unified Loader Architecture**: `PdfLoader` (`pypdf`), `DocxLoader` (`python-docx`), `MarkdownLoader`, and `TxtLoader` inherit from `BaseLoader` and share `metadata_parser.py` (automatically deriving content-hash versions and `Allowed Roles` defaults when frontmatter is omitted).
- **Table-Aware Chunking & Validation**: Pipe tables (`| col | col |`) remain intact inside their parent section without false-positive structure rejections, enabling exact extraction of multi-tier HR/Finance limits.
- **Transactional Integrity**: `upsert_document` executes inside a single PostgreSQL transaction—replacing prior chunks/facts cleanly whether upgrading versions or re-ingesting the same `(title, version)`.

### B. Hybrid Retrieval 2.0 & Local ONNX Cross-Encoder (`app/retrieval/`)
- **Reciprocal Rank Fusion (RRF)**: Combines dense cosine similarity rank (`pgvector` HNSW index) and sparse full-text rank (`ts_rank_cd` over stored English `tsvector` GIN index):

$$
\text{RRF}(d) = \frac{w_{\text{vec}}}{k + r_{\text{vec}}(d)} + \frac{w_{\text{text}}}{k + r_{\text{text}}(d)} + w_{\text{entity}} \cdot \text{overlap}(q, d)
$$

- **Entity-Overlap Boost**: Matches query-extracted `people`, `roles`, and `fine_grained_topics` against GIN-indexed PostgreSQL arrays.
- **Zero-Cost Local Neural Reranking**: `FlashRankReranker` loads a quantized ~40 MB ONNX cross-encoder (`ms-marco-MiniLM-L-12-v2`) once per process with thread-safe initialization and automatic fallback to RRF order if unavailable.

### C. Resilience, Circuit Breakers & Gemini LLM (`app/reliability/`, `app/llm/`, `app/rate_limiting/`)

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN : failures >= threshold (3 Gemini / 5 Postgres / 3 Redis)
    OPEN --> HALF_OPEN : recovery timeout elapsed (Single exclusive probe)
    HALF_OPEN --> CLOSED : probe succeeds
    HALF_OPEN --> OPEN : probe fails
```

- **Thread-Safe Circuit Breakers**: Protected via `threading.RLock()` so concurrent requests cannot overwhelm recovering downstream services; supports single-probe `HALF_OPEN` recovery verification.
- **PostgreSQL Connection Pooling**: Core retrieval uses `psycopg2.pool.ThreadedConnectionPool` (`min=1`, `max=10`) with connect timeouts and `/ready` liveness validation. The web portal uses a `psycopg` LIFO pool (`WEB_DB_POOL_MAX`, default `10`) that recycles broken connections and closes on shutdown.
- **Gemini Generation**: Google `google-genai` for embeddings & generation, with jittered exponential backoff (`retry_with_backoff`) and `TokenBucketLimiter` protecting a shared circuit breaker.

### D. Web Governance, Observability & Continuous Improvement Loop (`web/app/`, `app/logging/`)
- **Prometheus Telemetry (`GET /metrics`)**: Exposes cache counters (`veripolicy_cache_hits_total`, `veripolicy_cache_misses_total`, `veripolicy_cache_hit_ratio`, `veripolicy_llm_calls_saved_total`), Stage 2 security counters (`veripolicy_guardrail_blocks_total{stage,rule}`, `veripolicy_dlp_redactions_total{stage,category}`), feedback (`veripolicy_feedback_total{rating="up|down"}`), breaker states, HTTP latency histograms, pipeline node timings, and LLM calls.
- **Request Tracing & JSON Logging**: `ObservabilityMiddleware` propagates `X-Trace-ID` and `JsonLogFormatter` emits single-line structured JSON logs carrying `ContextVar`-propagated `trace_id`.
- **Interactive Executive Web UX**:
  - **Chat (`/chat/sop_assistant`)**: Live SSE token streaming, XSS-sanitized Markdown (`bleach`), clickable `[1]`/`[F1]` citation pills with `<mark class="cite-match">` span highlighting inside verified excerpts, `DLP Redacted` / `Guardrail Blocked` compliance badges, collapsible **Pipeline Trace** drawers, and **Thumbs Up / Flag** feedback persisted to PostgreSQL.
  - **Knowledge Governance (`/documents/sop_assistant`)**: Extension/traversal/size checks plus binary PE/ELF & NUL-byte upload rejection (`is_safe_upload_bytes`), **Security Quarantine** alert surfacing indirect-injection stops, **Inspect Facts** modal (`sop_facts`), and **Archive / Activate / Delete** lifecycle controls.
  - **Analytics & RBAC Dashboard (`/admin`, `admin`/`manager`)**: Displays live cache stats, **Security & DLP Guardrails** telemetry (`Guardrail Blocks / DLP Redactions`), **OWASP Red-Team Proof (`50/50`)**, **Live E2E Accuracy (`100/105`)**, 4-way ablation summary, circuit breakers, audit logs, RBAC user provisioning, and feedback export.

---

## 6. PostgreSQL Data & Governance Schema

```mermaid
erDiagram
    sop_documents ||--o{ sop_chunks : "cascades chunks"
    sop_documents ||--o{ sop_facts : "cascades facts"
    sop_chunks ||--o{ sop_facts : "links source chunk"

    sop_documents {
        uuid id PK
        text title
        text version
        text status
        text is_active
        text_array allowed_roles
        timestamptz ingested_at
    }
    sop_chunks {
        uuid id PK
        uuid document_id FK
        int chunk_index
        text heading_path
        text content
        vector_768 embedding
        tsvector tsv
    }
    sop_facts {
        uuid id PK
        uuid document_id FK
        uuid chunk_id FK
        text policy
        text value
        text condition
        text source_heading
    }
    users {
        serial id PK
        text username UK
        text password_hash
        text role
        boolean is_active
    }
    chat_turns {
        serial id PK
        text session_id
        text assistant_id
        int turn_index
        text role
        text content
        text confidence
        jsonb sources
        text trace_id
        int latency_ms
    }
    audit_logs {
        serial id PK
        text trace_id
        text user_id
        text user_role
        text intention
        boolean cache_hit
        text confidence
        int latency_ms
        text blocked_reason
    }
    chat_feedback {
        serial id PK
        text trace_id
        text user_id
        text rating
        text question
        text note
    }
    ingestion_runs {
        serial id PK
        text assistant_id
        text status
        int doc_count
        text error_message
    }
```

---

## 7. Quick Start (Docker Compose & Local Development)

### Option A: Production-Style Docker Compose Stack *(Recommended)*

**Prerequisites:** Docker Desktop (with Compose v2) and a Gemini API key.

```powershell
# 1. Copy template and populate secrets (GEMINI_API_KEY, APP_USERNAME, APP_PASSWORD, SECRET_KEY)
cp .env.example .env

# 2. Launch PostgreSQL (pgvector), Redis, and VeriPolicy AI web server
#    (Override REDIS_HOST_PORT if port 6379 is already occupied on your host)
$env:REDIS_HOST_PORT = "16379"
docker compose up -d --build

# 3. Verify container health and endpoints
docker compose ps
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl http://localhost:8000/metrics

# 4. Ingest sample enterprise policies (samples/*.txt, *.md) into pgvector + sop_facts
docker compose exec web python scripts/run_ingestion.py
```

Open **[http://localhost:8000](http://localhost:8000)** and sign in with `APP_USERNAME` / `APP_PASSWORD` from `.env`. From **`/admin`**, you can create additional `manager`, `employee`, and `intern` accounts to demonstrate RBAC document filtering live.

---

### Option B: Local Virtual Environment Setup

```powershell
# 1. Create and activate Python 3.12 virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install core + web dependencies and editable package
pip install -r requirements.txt -r web/requirements.txt
pip install -e .

# 3. Apply database schemas (app + web) to your PostgreSQL instance (with pgvector enabled)
psql -U postgres -d intent_rag -f app/database/schema.sql
psql -U postgres -d intent_rag -f web/db/schema_chat_turns.sql
psql -U postgres -d intent_rag -f web/db/schema_ingestion_runs.sql
psql -U postgres -d intent_rag -f web/db/schema_users_and_audit.sql

# 4. Ingest samples and start Uvicorn
python scripts/run_ingestion.py
uvicorn web.app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## 8. Configuration Reference

| Variable | Component | Default | Description |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | `app/llm/gemini.py` | *Required (if Gemini)* | Google Gemini API key for embeddings & generation |
| `APP_USERNAME` / `APP_PASSWORD` | `web/app/config.py` | *Required* | Bootstrap `admin` account credentials |
| `SECRET_KEY` | `web/app/config.py` | *Required* | Signing key for encrypted Starlette session cookies |
| `WEB_DATABASE_URL` / `DATABASE_URL` | `web/app/config.py` | *Required* | PostgreSQL connection URI for web portal (`AliasChoices`) |
| `ENGINE_LLM_MODEL` | `EngineConfig` | `gemini-3.1-flash-lite` | Active Gemini generation model identifier |
| `ENGINE_VECTOR_WEIGHT` / `ENGINE_TEXT_WEIGHT` | `EngineConfig` | `0.7` / `0.3` | Hybrid RRF fusion weights (validated to sum to `1.0`) |
| `ENGINE_ENABLE_CROSS_ENCODER_RERANK` | `EngineConfig` | `True` | Enables local ONNX `FlashRankReranker` (`ms-marco-MiniLM-L-12-v2`) |
| `ENGINE_ENABLE_FACT_EXTRACTION` | `EngineConfig` | `True` | Enables structured policy rule extraction into `sop_facts` |
| `ENGINE_ENABLE_VERIFICATION` | `EngineConfig` | `True` | Enables post-synthesis entailment check & bounded 1-pass retry |
| `ENGINE_ENABLE_PRE_INTENT_CACHE` | `EngineConfig` | `True` | Enables zero-LLM Layer 0 short-circuit on clean single-turn repeats |
| `ENGINE_CONVERSATION_HISTORY_WINDOW` | `EngineConfig` | `6` | Sliding turn window passed to intent routing & follow-up rewrite |
| `ENGINE_ENABLE_INDIRECT_INJECTION_GUARD` | `EngineConfig` | `True` | Quarantines poisoned uploads during ingestion before embedding/Postgres |
| `ENGINE_ENABLE_DLP_GUARDRAILS` | `EngineConfig` | `True` | Enables ingress/egress secret & Restricted PII masking + cache skip |
| `CSRF_ENABLED` | `Settings` | `True` | Session-bound CSRF validation on all state-changing `POST` routes |
| `SESSION_REVALIDATE` | `Settings` | `True` | Re-checks the user against PostgreSQL on each request (30 s TTL cache) |
| `AUDIT_ADMIN_ACTIONS` | `Settings` | `True` | Records upload/ingest/toggle/delete/admin actions to the append-only audit log |
| `LOGIN_MAX_ATTEMPTS` / `LOGIN_WINDOW_SECONDS` / `LOGIN_LOCKOUT_SECONDS` | `Settings` | `5` / `300` / `300` | Sliding-window login brute-force protection |
| `WEB_DB_POOL_MAX` / `WEB_DB_CONNECT_TIMEOUT_SECONDS` | `Settings` | `10` / `5` | Web Postgres connection-pool size and connect timeout |
| `MAX_UPLOAD_SIZE_BYTES` | `Settings` | `5242880` *(5 MB)* | Maximum per-file upload limit enforced via streaming byte count |

---

## 9. Evaluation, Verification & Live E2E Proof

### Running Automated Verification

```bash
# Lint the whole repository (config in pyproject.toml)
ruff check .

# Run full unit, integration, evaluation, security, and FastAPI web test suite
pytest -q

# Run reproducible 4-way controlled ablation across 105 benchmark cases
# (also regenerates evaluation/reports/ablation_*.svg charts)
python -m evaluation.run_ablation --dataset evaluation/golden_dataset/benchmark_v4.json

# Run OWASP LLM Top 10 deterministic 50-vector red-team suite & benign sweep
python -m evaluation.red_team

# Local runtime benchmark: guardrail, L0/L1 cache, and DB version lookup
python -m evaluation.bench_runtime

# Run live end-to-end LLM evaluation against benchmark_v4.json
python evaluation/run_eval.py \
  --dataset evaluation/golden_dataset/benchmark_v4.json \
  --report evaluation/reports/live_eval.json \
  --pause 10
```

### Verified Quality & Deployment Gates
- **Automated Test Suite**: **`365 passed`** across unit, Postgres `pgvector` integration, FlashRank reranking, `sop_facts`, multi-format loaders, Layer 0/1 caches & entity guards, OWASP normalization/indirect quarantine/DLP & 50-vector red-team tests, span citation & abstention calibration checks, RBAC/CSRF/XSS web security tests, and `/admin` security telemetry. Lint is enforced via `ruff check app web evaluation tests`.
- **CI/CD Automation**: [.github/workflows/ci.yml](.github/workflows/ci.yml) executes `lint`, `unit-and-web-tests`, and live `pgvector:pg16` + `redis:7-alpine` `integration-tests` on every push and PR to `main`.
- **Live 105-Case End-to-End Evaluation**: Verified against live Gemini (`gemini-3.1-flash-lite`), Docker PostgreSQL (`16` policies, `263` facts), and Docker Redis — scoring **`100 / 105` (`95.24%`)** with **`1.000` Intent Macro-F1**, **`100.0%` `Low`-confidence calibration**, and zero degraded fallbacks ([`evaluation/reports/live_eval.json`](evaluation/reports/live_eval.json)).

---

## 10. Repository Structure

```text
intent-driven-rag/
├── .github/workflows/
│   └── ci.yml                       # GitHub Actions CI (unit/web + live pgvector/Redis jobs)
├── Dockerfile                       # Multi-stage Python 3.12 non-root production image
├── docker-compose.yml               # pgvector/pg16 + redis:7-alpine + VeriPolicy web stack
├── pyproject.toml                   # Package metadata (veripolicy-ai v0.2.0) & pytest config
├── requirements.txt                 # Core RAG, ONNX reranker, PDF/DOCX & test dependencies
├── requirements-dev.txt             # Lint/type-check tooling (ruff, mypy)
├── app/
│   ├── cache/                       # Layer 0 exact, Layer 1 vectorized semantic cache & metrics
│   ├── config/                      # Pydantic EngineConfig with weight & threshold validators
│   ├── database/                    # ThreadedConnectionPool PostgreSQL client & pgvector schema
│   ├── graph/
│   │   ├── builder.py               # Compiled LangGraph DAG wiring security -> cache -> RAG -> verify
│   │   ├── streaming.py             # SSE event streamer + per-node Pipeline Trace collector
│   │   └── nodes/
│   │       ├── cache/               # cache_precheck (zero-LLM L0), cache_lookup, cache_write
│   │       ├── routing/             # check_guardrail (<1ms OWASP), classify_intention, sliding history
│   │       ├── retrieval/           # resolve_follow_up, retrieve (chunks+facts), rerank (FlashRank)
│   │       ├── generation/          # synthesize (XML-fenced excerpts & inline [1]/[F1] citations)
│   │       ├── verification/        # verify_answer (claim entailment & AND/OR checks)
│   │       └── retry/               # correct_answer (1 bounded repair pass)
│   ├── ingestion/
│   │   ├── loaders/                 # BaseLoader, Txt, Markdown, Pdf (pypdf), Docx, metadata_parser
│   │   ├── processors/              # chunker, structure_validator, entity_tagger, fact_extractor
│   │   ├── embeddings/              # Batch Gemini embedder + breaker protection
│   │   └── pipeline.py              # Directory ingestion orchestrator with fault-tolerant enrichment
│   ├── llm/                         # Gemini LLM adapter
│   ├── logging/                     # Structured JSON logger with ContextVar trace_id
│   ├── observability/               # Thread-safe metrics registry + Prometheus rendering
│   ├── rate_limiting/               # TokenBucketLimiter & jittered exponential backoff
│   ├── reliability/                 # Thread-safe CircuitBreaker (CLOSED/OPEN/HALF_OPEN)
│   ├── repositories/                # Document/chunk/fact atomic upsert, dedup, lifecycle & ACLs
│   ├── retrieval/
│   │   ├── retrievers/              # hybrid_retriever (RRF + entity boost + ACL) & fact_retriever
│   │   └── rerankers/               # BaseReranker & FlashRankReranker (ONNX CPU)
│   └── security/                    # Normalized prompt_firewall (direct/indirect/upload) & pii_guard DLP
├── evaluation/
│   ├── golden_dataset/              # qa_pairs.json (17), benchmark_v3.json (60), benchmark_v4.json (105)
│   ├── metrics/                     # Recall@K, MRR@K, NDCG@K, Grounding, Intent F1, Calibration, Latency
│   ├── reports/                     # ablation_report, live_eval, runtime_benchmark, security_redteam + SVGs
│   ├── bench_runtime.py             # Reproducible guardrail + L0/L1 cache + DB latency benchmark
│   ├── plots.py                     # Dependency-free SVG chart generator for ablation reports
│   ├── red_team.py                  # Deterministic 50-vector OWASP LLM Top 10 adversarial benchmark
│   ├── run_ablation.py              # Reproducible 4-way ablation benchmark runner
│   └── run_eval.py                  # Live end-to-end golden evaluation CLI
├── samples/                         # 16 Enterprise SOP & YAML-frontmatter Markdown/TXT policies
├── scripts/                         # run_ingestion.py CLI entrypoint
├── tests/                           # Core unit, DB, retrieval, cache, security & ablation tests
└── web/
    ├── app/
    │   ├── admin/                   # /admin Analytics, Ablation View, User Provisioning & Export
    │   ├── auth/                    # Salted scrypt RBAC, CSRF rotation, session & immutable audit logs
    │   ├── chat/                    # Atomic chat_turns, SSE streaming & chat_feedback persistence
    │   ├── documents/               # Upload validation, async ingestion polling & sop_facts inspector
    │   ├── observability.py         # ASGI request metrics + X-Trace-ID propagation
    │   ├── static/css/app.css       # Custom executive stylesheet
    │   └── templates/               # base, login, dashboard, chat, documents, admin Jinja2 views
    ├── db/                          # PostgreSQL schemas (chat_turns, ingestion_runs, users, audit, feedback)
    └── tests/                       # FastAPI route, RBAC, XSS, CSRF & observability endpoint tests
```
