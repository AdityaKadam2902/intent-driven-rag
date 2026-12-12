<div align="center">

# Intent-Driven RAG

### Grounded answers from policy and SOP documents, with citations, confidence labels, live streaming and failure handling built in.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-pipeline-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-portal-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-cache-DC382D?logo=redis&logoColor=white)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![Tests](https://img.shields.io/badge/tests-200%2B%20passing-brightgreen)

[Why](#why-this-exists) · [Architecture](#architecture) · [Design decisions](#key-design-decisions) · [Quick start](#quick-start) · [Configuration](#configuration) · [Testing](#testing-and-evaluation) · [Limitations](#known-limitations)

</div>

---

## What it is

A retrieval-augmented question-answering system for **company policies and SOPs**. Employees ask in plain language ("who approves WFH requests?", "what about interns?") and get an answer **taken only from the published documents**, with the exact sections it came from and an honest confidence label.

It is built as an **explicit LangGraph pipeline, not a free-roaming agent**. An LLM is called inside specific steps (classify, rewrite, write), but every routing decision, cache rule and fallback is ordinary, testable code.

> **Illustrative example** (from the sample WFH policy; names generalized)
>
> **You:** Who approves WFH requests?
> **Assistant:** WFH requests must be reviewed by the **Team Lead** *and* approved by the **Department Head** before the employee can work from home.
> `Confidence: High` · `informational` · **Sources:** Work From Home (WFH) Policy: General WFH Policy - FAQ (v1.0)
>
> **You:** What about for interns? *(a follow-up, resolved against the previous turn)*
> **Assistant:** Interns are not allowed to work from home. The only exception is a sick intern with a project dependency whom the company requires to work remotely, and then only with management approval.

---

## Why this exists

Policy documents are an unforgiving place for RAG. A system that is "usually right" is dangerous when the wrong answer is *"either person can approve"* instead of *"both must"*.

| Failure in typical RAG | What this project does about it |
|---|---|
| An exact rule gets paraphrased into something softer ("A **and** B" becomes "A or B") | Rule-unit chunking keeps a rule with its exceptions and bullets; the synthesis prompt forbids softening exact requirements; a golden-dataset case guards the "and, not or" behavior |
| A rule is edited and the bot keeps answering from the old version | Documents carry a version. Updates are swapped in **atomically**, and cache keys include document versions, so stale answers cannot be served |
| Two near-identical questions have different correct answers | The semantic cache only returns a hit if vector similarity **and** the question's entities (people, roles, topics) match |
| The topic is not in the documents, but the model answers anyway | Low retrieval confidence plus an explicit "I don't have information on this" path; such answers are never cached |
| The LLM or database is down and the user sees a stack trace | Independent circuit breakers per dependency, and distinct, honest fallback messages |
| Messy, flattened text silently produces bad chunks | A structure validator flags documents it cannot chunk reliably instead of ingesting them |
| The user stares at a frozen page | Server-sent events stream progress and answer text live |

---

## Highlights

- **Six-way intent routing.** Greetings, questions about the bot, real policy questions, follow-ups, action requests and sensitive topics each take a different path. Chit-chat never touches the database, and escalations never show SOP content.
- **Hybrid retrieval.** Vector similarity (pgvector, cosine) combined with PostgreSQL full-text search in a single query, weighted 0.7 / 0.3 and configurable.
- **Two-layer cache.** Layer 0 is an exact match on normalized text and document versions. Layer 1 is a semantic match behind an **entity guard**. See [the cache design](#two-layer-cache-with-an-entity-guard).
- **Three independent circuit breakers** (Gemini, PostgreSQL, Redis), each with its own thresholds. A failure in one cannot make another look broken.
- **Live streaming UI.** Progress messages, then the answer typed out as it is generated, with the input locked while a question is in flight.
- **Atomic versioned ingestion.** New chunks are written and the old version removed in **one transaction**. A failure leaves the previous version fully intact.
- **Everything tunable, nothing hardcoded.** Every threshold, limit and timeout lives in one validated settings class, overridable by environment variable. A test proves each setting changes behavior.
- **A real evaluation harness.** A golden dataset of 17 hand-written cases, including multi-step cache-correctness cases, with a runner that clears the cache first so results reflect the current code.

---

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph Browser["Browser"]
        UI["Chat UI<br/>live streaming"]
    end

    subgraph Web["FastAPI portal"]
        AUTH["Session auth"]
        SSE["Streaming endpoint<br/>Server-Sent Events"]
        DOCS["Document upload<br/>and ingestion status"]
    end

    subgraph Core["RAG core: LangGraph pipeline"]
        ROUTER["Intent router"]
        CACHE["Two-layer cache"]
        RETR["Hybrid retrieval"]
        SYN["Grounded synthesis"]
    end

    subgraph Stores["Data stores"]
        PG[("PostgreSQL<br/>pgvector")]
        RD[("Redis")]
    end

    GEM["Gemini API<br/>LLM and embeddings"]

    UI --> AUTH
    UI --> SSE
    UI --> DOCS
    SSE --> ROUTER
    ROUTER --> CACHE
    CACHE --> RD
    CACHE --> RETR
    RETR --> PG
    RETR --> SYN
    SYN --> GEM
    ROUTER --> GEM
    DOCS --> PG
```

The pipeline package (`app/`) knows nothing about the web layer. The portal (`web/`) calls two entry points, `stream_answer()` and `ingest_directory()`, so the same core can sit behind a different UI or an API.

### Query pipeline

```mermaid
flowchart TD
    Q(["User question"]) --> C["classify_intention<br/>1 LLM call, temperature 0"]

    C -->|chitchat| A1["Direct reply<br/>no database call"]
    C -->|meta| A2["Direct reply<br/>no database call"]
    C -->|actionable| A3["Explains the process<br/>never pretends to act"]
    C -->|escalation| A4["Routes to a human<br/>no SOP retrieval"]
    C -->|informational| L["cache_lookup"]
    C -->|follow_up| F["resolve_follow_up<br/>rewrite using previous turn"]
    F --> L

    L -->|hit| H(["Cached answer<br/>skips retrieval and the LLM"])
    L -->|miss| R["retrieve<br/>hybrid search, top 20"]
    R --> RR["rerank<br/>top 5"]
    RR --> S["synthesize<br/>grounded answer, citations, confidence"]
    S --> W["cache_write<br/>High or Medium confidence only"]
    W --> DONE(["Answer, sources, confidence"])
```

The router function that picks the next node reads state and returns a string. It makes no LLM call and has no side effects. All LLM work happens inside nodes.

### Ingestion pipeline

```mermaid
flowchart LR
    T["SOP .txt file<br/>metadata block and body"] --> LD["TxtLoader<br/>behind a BaseLoader interface"]
    LD --> V{"Same version<br/>already stored?"}
    V -->|yes| SK["Skip<br/>no API cost"]
    V -->|no| SV{"Structure<br/>validator"}
    SV -->|flattened text| FL["Flagged for review<br/>never silently mis-chunked"]
    SV -->|ok| CH["Rule-unit chunker"]
    CH --> TG["Entity tagger<br/>fixed topic vocabulary"]
    TG --> EM["Embedder<br/>768 dimensions"]
    EM --> TX["One transaction<br/>new chunks in, old version out"]
    TX --> DB[("PostgreSQL<br/>pgvector")]
```

Input files are plain text: a `Key: Value` metadata block, a blank line, then the body.

```text
Title: Work From Home (WFH) Policy
Category: HR
Sub Category: WFH
Version: 1.0
Status: Published
Is Active: Active

Intern WFH Policy - FAQ

1. Are interns allowed to work from home?
No.
```

Only documents that are `Published` **and** `Active` are ever searchable.

### Streaming a chat turn

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant W as FastAPI
    participant G as LangGraph pipeline
    participant R as Redis
    participant P as PostgreSQL
    participant L as Gemini

    B->>W: POST chat stream with the message
    W->>P: load history, save the user turn
    W->>G: stream_answer(message, history)
    G->>L: classify the intent
    G->>R: Layer 0 and Layer 1 lookup
    alt cache hit
        R-->>G: cached answer
    else cache miss
        G->>P: hybrid search
        G->>L: stream the grounded answer
        L-->>B: tokens, relayed as events
    end
    G-->>W: final event
    W->>P: save the assistant turn
    W-->>B: final event with sanitized HTML, sources, confidence
```

`stream_answer()` yields plain dictionaries (`status`, `token`, `final`, `error`), and the generator **never raises**, so a streaming HTTP response cannot die half-way. The finished answer is stored from the `final` event, which keeps follow-up questions working.

### Two-layer cache with an entity guard

```mermaid
flowchart TD
    Q["Question"] --> K0{"Layer 0<br/>same normalized text<br/>and same document versions?"}
    K0 -->|yes| H0(["Hit<br/>instant, no false-positive risk"])
    K0 -->|no| K1{"Layer 1<br/>cosine similarity at or above 0.88?"}
    K1 -->|no| M(["Miss<br/>run the full pipeline"])
    K1 -->|yes| EG{"Entity guard<br/>people, roles and topics identical?"}
    EG -->|no| M
    EG -->|yes| VG{"Same document versions?"}
    VG -->|no| M
    VG -->|yes| H1(["Hit<br/>semantic"])
```

A plain semantic cache is risky for policies. *"Who approves a Team Lead's leave?"* and *"Who approves an employee's leave?"* embed almost identically but have different answers. Here, similarity only nominates a candidate. It becomes a hit only when the entity tags extracted from the question match the cached question's tags exactly. A test reproduces this scenario.

What is **never** cached:

- Low-confidence answers. This covers "I don't have information", weak retrieval, and the Gemini-outage fallback, which would otherwise be served for hours after the outage ends.
- Answers produced while PostgreSQL was unavailable.

Invalidation is automatic: document versions are part of every key, so editing a document makes old entries unreachable. TTL (default 24 h) is only a backstop.

### Reliability: circuit breakers

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: N consecutive failures
    Open --> HalfOpen: cooldown elapsed
    HalfOpen --> Closed: probe call succeeds
    HalfOpen --> Open: probe call fails
```

| Dependency | Trips after | Cooldown | When it is open |
|---|---|---|---|
| Gemini | 3 failures | 30 s | Intent falls back to "informational"; answers fall back to the retrieved **sources list**, clearly labelled, confidence Low |
| PostgreSQL | 5 failures | 20 s | A distinct message: *"temporarily unable to search"*, never confused with "the SOPs don't cover this" |
| Redis | 3 failures | 15 s | Cache is skipped silently; the pipeline runs normally |

Each dependency has **its own** breaker instance. State is held in-process, never in Redis, so a cache outage cannot disable the mechanism that protects against outages. Every threshold is configurable.

### Data model

```mermaid
erDiagram
    sop_documents ||--o{ sop_chunks : "has, cascade delete"
    sop_documents ||--o{ sop_facts : "has, cascade delete"
    sop_chunks ||--o{ sop_facts : "source of"

    sop_documents {
        uuid id PK
        text title
        text category
        text sub_category
        text version
        text status
        text is_active
        timestamptz ingested_at
    }
    sop_chunks {
        uuid id PK
        uuid document_id FK
        text document_version
        int chunk_index
        text heading_path
        text content
        textarray people
        textarray roles
        textarray fine_grained_topics
        vector embedding "768 dimensions, ivfflat cosine"
        tsvector tsv "generated, GIN indexed"
    }
    sop_facts {
        uuid id PK
        uuid document_id FK
        uuid chunk_id FK
        text policy
        text value
        text condition
    }
```

The web portal adds `chat_turns` (conversation history per session and assistant) and `ingestion_runs` (background ingestion status).

---

## Key design decisions

<details>
<summary><b>Pipeline, not agent</b></summary>

The query path is a fixed LangGraph state graph. Policy answers need predictable behavior and testable guarantees (for example, "greetings never touch the database", which a test enforces). An agent that decides its own steps would make those guarantees much harder to prove. The LLM is still used where language understanding is needed.
</details>

<details>
<summary><b>Rule-unit chunking, with no LLM</b></summary>

Chunk boundaries come from document structure (headings, bullet lists, numbered FAQ items), never from fixed token windows. A lead-in sentence stays with its bullets, and a question stays with its answer. Chunking is deterministic, free and instant. The known trade-off is documented: ambiguous 3-level heading nesting in unindented plain text produces a flatter heading label, but content boundaries stay correct.
</details>

<details>
<summary><b>Fail safely, visibly</b></summary>

When the structure validator sees headings glued onto paragraphs, it flags the file instead of guessing where the structure used to be. The same principle runs through the project: a guess that looks confident is worse than an honest limitation.
</details>

<details>
<summary><b>Fixed-vocabulary entity tags</b></summary>

An early version let the model invent topic tags and drifted (casing, near-duplicates). Now `category` and `sub_category` come straight from document metadata (no AI), and the model may only choose topics from a fixed list, with casing normalized and off-list values dropped in code.
</details>

<details>
<summary><b>Embedding model and task types</b></summary>

`gemini-embedding-001` (stable) was chosen over a preview multimodal model: no multimodal need, a lower price, and no risk of a preview being withdrawn. Documents are embedded with `RETRIEVAL_DOCUMENT` and queries with `RETRIEVAL_QUERY`, a pairing that fails silently if mixed up, so tests pin it.
</details>

<details>
<summary><b>Model names live in one place</b></summary>

Google retired a Gemini model earlier than announced during development. Model identifiers are isolated in `app/llm/gemini.py` and `app/ingestion/embeddings/embedder.py` so a swap is a one-line change.
</details>

<details>
<summary><b>Fact extraction is built but deliberately paused</b></summary>

A structured fact extractor (policy, value, condition) exists, is tested, and was verified live. It is not wired into the pipeline while the core loop is proven first. Rationale: [`docs/decisions/001-pause-fact-extraction.md`](docs/decisions/001-pause-fact-extraction.md).
</details>

---

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (explicit state graph, conditional edges, custom stream events) |
| LLM and embeddings | Google Gemini via `google-genai` |
| Vector and keyword search | PostgreSQL with pgvector (ivfflat, cosine) and built-in full-text search |
| Cache | Redis |
| Web portal | FastAPI, Jinja2, Bootstrap 5, Server-Sent Events, session auth |
| Settings | pydantic-settings |
| Tests | pytest, fakeredis, real PostgreSQL for integration tests |

---

## Quick start

**Prerequisites:** Python 3.12, PostgreSQL 16+ with the [pgvector](https://github.com/pgvector/pgvector) extension, Docker (for Redis), and a [Gemini API key](https://aistudio.google.com/).

### 1. Clone and install

```bash
git clone https://github.com/AdityaKadam2902/intent-driven-rag.git
cd intent-driven-rag

python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt -r web/requirements.txt
pip install -e .
```

### 2. Configure

```bash
cp .env.example .env               # Windows PowerShell: Copy-Item .env.example .env
```

Fill in your Gemini key, database password, and a login for the portal. Never commit `.env`.

### 3. Database

```bash
createdb intent_rag
psql -d intent_rag -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql -d intent_rag -f app/database/schema.sql
for f in web/db/*.sql; do psql -d intent_rag -f "$f"; done     # portal tables
```

### 4. Redis

```bash
docker run -d --name intent-rag-redis -p 6379:6379 redis:7
```

Redis is optional at runtime. If it is down, the cache is skipped and everything else works.

### 5. Ingest documents and run

```bash
python scripts/run_ingestion.py                                  # processes every .txt in samples/
python -m uvicorn web.app.main:app --reload --port 8000
```

Open <http://localhost:8000/login>, sign in with `APP_USERNAME` and `APP_PASSWORD`, and open the SOP Assistant from the dashboard. New documents can also be uploaded from the portal's documents page.

Ingestion is idempotent: running it twice skips unchanged documents (same version), so it costs nothing the second time.

### 6. Verify

```bash
python -m pytest tests/ -v
```

---

## Usage as a library

```python
from app.graph.builder import build_graph

result = build_graph().invoke({
    "user_message": "who approves WFH requests?",
    "conversation_history": [],          # [{"role": "assistant", "content": "..."}]
})
result["answer"], result["confidence"], result["sources"], result["intention"]
```

Streaming, as used by the web portal:

```python
from app.graph.streaming import stream_answer

for event in stream_answer("what about for interns?", history):
    if event["type"] == "status":   print(f"\n[{event['message']}]")
    elif event["type"] == "token":  print(event["text"], end="", flush=True)
    elif event["type"] == "final":  save(event["answer"], event["confidence"], event["sources"])
    elif event["type"] == "error":  show(event["message"])
```

Ingestion:

```python
from app.ingestion.pipeline import ingest_directory

ingest_directory("samples/")
# {'inserted': 0, 'updated': 0, 'skipped_unchanged': 3, 'flagged_structure': 0, 'errors': []}
```

### Web endpoints

| Method and path | Purpose |
|---|---|
| `GET/POST /login`, `POST /logout` | Session authentication |
| `GET /` | Dashboard of available assistants |
| `GET /chat/{assistant_id}` | Chat page |
| `POST /chat/{assistant_id}/stream` | Streaming answer (Server-Sent Events) |
| `POST /chat/{assistant_id}` | Plain form post, the no-JavaScript fallback |
| `POST /chat/{assistant_id}/clear` | Clear the conversation |
| `GET /documents/{assistant_id}` | Documents, ingestion status |
| `POST /documents/{assistant_id}/upload` | Stage `.txt` files |
| `POST /documents/{assistant_id}/ingest` | Run ingestion in the background |

---

## Configuration

Secrets come from `.env` and have **no defaults**; the app refuses to start without them.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini access |
| `POSTGRES_HOST` `POSTGRES_PORT` `POSTGRES_DB` `POSTGRES_USER` `POSTGRES_PASSWORD` | Database connection for the pipeline |
| `APP_USERNAME` `APP_PASSWORD` `SECRET_KEY` `DATABASE_URL` | Web portal login, session signing, portal database |

Engine behavior is controlled by `ENGINE_*` variables. Each is optional; the defaults below are what the project was developed and tested with.

| Variable | Default | Controls |
|---|---|---|
| `ENGINE_RETRIEVE_TOP_N` | `20` | Chunks returned by first-pass hybrid search |
| `ENGINE_RERANK_TOP_N` | `5` | Chunks passed to answer synthesis |
| `ENGINE_VECTOR_WEIGHT` / `ENGINE_TEXT_WEIGHT` | `0.7` / `0.3` | Hybrid search scoring weights |
| `ENGINE_HIGH_CONFIDENCE_THRESHOLD` | `0.6` | Combined score for a **High** label |
| `ENGINE_MEDIUM_CONFIDENCE_THRESHOLD` | `0.4` | Combined score for a **Medium** label |
| `ENGINE_GEMINI_BREAKER_FAILURE_THRESHOLD` / `..._RECOVERY_TIMEOUT_SECONDS` | `3` / `30` | Gemini circuit breaker |
| `ENGINE_POSTGRES_BREAKER_FAILURE_THRESHOLD` / `..._RECOVERY_TIMEOUT_SECONDS` | `5` / `20` | PostgreSQL circuit breaker |
| `ENGINE_REDIS_BREAKER_FAILURE_THRESHOLD` / `..._RECOVERY_TIMEOUT_SECONDS` | `3` / `15` | Redis circuit breaker |
| `ENGINE_CACHE_TTL_SECONDS` | `86400` | Backstop expiry for cache entries |
| `ENGINE_CACHE_SEMANTIC_SIMILARITY_THRESHOLD` | `0.88` | Layer 1 candidate threshold |
| `ENGINE_REDIS_HOST` `ENGINE_REDIS_PORT` `ENGINE_REDIS_DB` | `localhost` `6379` `0` | Redis location |
| `ENGINE_INGESTION_CALL_PACING_SECONDS` | `4.5` | Delay between API calls during ingestion (free-tier rate limit) |

---

## Testing and evaluation

```bash
python -m pytest tests/ -v            # pipeline: 200+ tests
python -m pytest web/tests/ -v        # web portal
```

| Layer | What it proves | How |
|---|---|---|
| Unit | Chunking rules, tagging, embedding task types, routing, breaker state machine, config wiring | Mocked LLM calls, no credentials needed |
| Integration | Atomic version swap, servability filter (`Published` + `Active`), hybrid scoring, array and vector round-trips | **Real PostgreSQL**, because transactions and vector types are exactly what mocks hide |
| Cache | Layer 0 and Layer 1, **the entity guard**, version invalidation, Redis-down behavior | fakeredis, and the same code verified against a real Redis server |
| Whole graph | Cache hit skips retrieval and the LLM; low-confidence and outage answers are not cached; streaming order and failure modes | The real compiled graph with only external services patched |
| Web | Streaming endpoint, history persistence, HTML sanitization, error paths | FastAPI test client |

A fresh virtual environment built from `requirements.txt` passes the full pipeline suite.

### Golden dataset

`evaluation/golden_dataset/qa_pairs.json` holds 17 hand-written cases, each aimed at a specific weak spot rather than generic questions:

- exact-requirement precision ("both, not either")
- negation and exceptions
- multi-hop and **cross-document** questions
- a topic that is *not* in the documents (the system must decline, not invent)
- follow-up resolution, action requests, escalation
- **cache correctness**: a repeated question must be served from cache with an identical response, and a similar question about a different role must *not* receive the other role's cached answer

```bash
python evaluation/run_eval.py --pause 12     # --pause keeps a free-tier Gemini key under its rate limit
```

The runner clears the cache first, checks every case with explicit, printed assertions, and warns if any answer was a degraded fallback, since such a run says nothing about answer quality.

---

## Project structure

```text
.
├── app/                         RAG core (no web dependencies)
│   ├── graph/                   LangGraph pipeline
│   │   ├── builder.py           graph wiring and routing
│   │   ├── streaming.py         stream_answer(): status, token, final, error events
│   │   ├── state.py             shared state schema
│   │   └── nodes/               routing / cache / retrieval / generation nodes
│   ├── ingestion/               loaders, chunker, entity tagger, embedder, validator, pipeline
│   ├── retrieval/retrievers/    hybrid vector + keyword search
│   ├── cache/                   Redis client, Layer 0 (exact), Layer 1 (entity-guarded semantic)
│   ├── reliability/             circuit breaker
│   ├── repositories/            document writes (atomic swap) and version reads
│   ├── database/                connection handling and schema.sql
│   ├── config/engine_config.py  every tunable setting, in one place
│   └── llm/gemini.py            Gemini client, breaker-protected, streaming
├── web/                         FastAPI portal (auth, dashboard, streaming chat, documents)
├── evaluation/                  golden dataset and runner
├── scripts/                     ingestion and live-verification scripts
├── samples/                     example SOP documents
├── docs/decisions/              architecture decision records
└── tests/                       mirrors app/
```

---

## Security and privacy notes

- Secrets are read from environment variables only. The settings class has no fallback values for them.
- Model output is rendered through a Markdown renderer plus an **allow-list HTML sanitizer** (`bleach`), and a test confirms script tags, event handlers and `javascript:` links cannot survive. The browser only inserts sanitized HTML; user messages are inserted as text.
- User input is always passed as query parameters and never interpolated into SQL.
- Only `Published` and `Active` documents are searchable; unpublishing removes a document from answers immediately.
- Authentication is a single configured user with a signed session cookie, suitable for a personal or internal tool, not for multi-tenant use.

---

## Known limitations

Stated plainly, because they matter more than the features:

- **Rerank is a slice, not a model.** The top 5 of the hybrid-search ordering are used as-is. A cross-encoder reranker is the obvious upgrade and has a named seam (`app/graph/nodes/retrieval/rerank.py`).
- **Confidence labels are a heuristic.** High, Medium and Low come from retrieval score thresholds chosen from observed score ranges, not calibrated against a large labelled set.
- **No post-answer verification step yet.** The answer is grounded by prompt and checked by the golden dataset, but an automatic second-pass check against the sources is not built.
- **Cache invalidation is coarse.** Any document change invalidates every cached answer. That is correct and simple, but it lowers the hit rate during active editing.
- **Layer 1 scans linearly** over at most 500 recent entries, which is right for hundreds of cached questions, not millions.
- **A cache miss costs more than before the cache existed.** It adds an entity-extraction call and an embedding, run in parallel and reused by retrieval, but they are not free. The intent classifier also still runs before the cache is checked.
- **Plain text input only.** Documents must follow the metadata-plus-body `.txt` format; messy exports are flagged rather than repaired.
- **Gemini only**, and the free tier's rate limit shapes ingestion speed (configurable pacing).
- **One assistant** is registered today. The portal and registry are built for several, but a second pipeline has not been added.

## Roadmap

- [ ] Cross-encoder reranking
- [ ] Automatic answer verification against retrieved sources
- [ ] Wire in structured fact extraction (built and tested, currently paused)
- [ ] Cache hit-rate metrics and post-update cache pre-warming
- [ ] Check the cache before intent classification so repeated questions skip one LLM call
- [ ] Continuous integration running the test suite on every push
- [ ] A second assistant to exercise the multi-assistant portal

---

## Engineering notes

Real defects found while building this, kept because they shaped the design:

- **Cosine similarity ignores magnitude.** A test fixture meant to be "less similar" used a scaled-down copy of the same vector, which has identical cosine similarity. The fixture was rebuilt with vectors that genuinely differ in direction, and its math is checked.
- **Positional SQL placeholders.** Adding an optional filter clause shifted parameter order and produced a type error. Parameters are now built in the exact order they appear in the query text.
- **A cached outage message.** An early cache design would have stored the "trouble generating an answer" fallback and served it for a day. Caching is now limited to High and Medium confidence answers, with tests for both failure paths.
- **Dead configuration.** An audit found settings that existed in the config class but were not read anywhere. They are now wired in, and a test per setting proves each one changes behavior.
- **A health check that lied.** A degraded-answer run could look like a quality failure. The evaluation runner now detects fallback answers and says the run is not trustworthy.
- **Flattened exports.** Real text exports sometimes arrive with headings glued onto paragraphs. The structure validator detects the specific signature (heading-shaped lines mid-block) instead of relying on weaker proxies, which were tried first and did not catch the real case.

---

## Author

Built by **Aditya Kadam** · [GitHub](https://github.com/AdityaKadam2902) · [LinkedIn](https://linkedin.com/in/aditya-kadam-268304252)
