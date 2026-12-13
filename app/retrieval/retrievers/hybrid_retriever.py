"""
Hybrid retrieval 2.0 - combines pgvector cosine similarity + PostgreSQL
full-text search via Reciprocal Rank Fusion (RRF), boosted by query-to-chunk
entity overlap and enforced document-level ACLs (`allowed_roles`).
"""
from dataclasses import dataclass

from app.config.engine_config import get_engine_config
from app.database.postgres import get_connection, with_db_breaker
from app.ingestion.embeddings.embedder import embed_query


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_title: str
    document_version: str
    heading_path: str
    content: str
    category: str | None
    sub_category: str | None
    people: list[str]
    roles: list[str]
    fine_grained_topics: list[str]
    vector_score: float
    text_score: float
    combined_score: float
    rrf_score: float = 0.0
    entity_score: float = 0.0
    rerank_score: float | None = None


def _run_query(
    query_vector,
    query_text,
    vector_weight,
    text_weight,
    limit,
    filter_document_title,
    rrf_k: int = 60,
    query_people: list[str] | None = None,
    query_roles: list[str] | None = None,
    query_topics: list[str] | None = None,
    entity_boost_weight: float = 0.15,
    user_role: str | None = None,
):
    """Executes RRF + entity-overlap + ACL-filtered hybrid search."""
    filter_clauses: list[str] = []
    filter_params: list = []

    if filter_document_title is not None:
        filter_clauses.append("AND d.title = %s")
        filter_params.append(filter_document_title)
    if user_role:
        filter_clauses.append("AND %s = ANY(d.allowed_roles)")
        filter_params.append(user_role.strip().lower())

    extra_filters_sql = "\n                    ".join(filter_clauses)

    people_arr = query_people or []
    roles_arr = query_roles or []
    topics_arr = query_topics or []

    candidate_limit = max(limit * 5, 50)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                WITH vector_candidates AS (
                    SELECT c.id
                    FROM sop_chunks c
                    JOIN sop_documents d ON d.id = c.document_id
                    WHERE d.status = 'Published' AND d.is_active = 'Active'
                    {extra_filters_sql}
                    ORDER BY c.embedding <=> %s::vector
                    LIMIT %s
                ),
                text_candidates AS (
                    SELECT c.id
                    FROM sop_chunks c
                    JOIN sop_documents d ON d.id = c.document_id
                    WHERE d.status = 'Published' AND d.is_active = 'Active'
                    {extra_filters_sql}
                      AND c.tsv @@ websearch_to_tsquery('english', %s)
                    ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s)) DESC
                    LIMIT %s
                ),
                candidate_ids AS (
                    SELECT id FROM vector_candidates
                    UNION
                    SELECT id FROM text_candidates
                ),
                scored AS (
                    SELECT
                        c.id,
                        c.document_id,
                        d.title,
                        c.document_version,
                        c.heading_path,
                        c.content,
                        c.category,
                        c.sub_category,
                        c.people,
                        c.roles,
                        c.fine_grained_topics,
                        COALESCE(1 - (c.embedding <=> %s::vector), 0) AS vector_score,
                        COALESCE(ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s)), 0) AS text_score
                    FROM sop_chunks c
                    JOIN sop_documents d ON d.id = c.document_id
                    WHERE c.id IN (SELECT id FROM candidate_ids)
                ),
                ranked AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (ORDER BY vector_score DESC) AS vector_rank,
                        ROW_NUMBER() OVER (ORDER BY text_score DESC, vector_score DESC) AS text_rank,
                        (
                            CASE WHEN COALESCE(array_length(%s::text[], 1), 0) > 0
                                 AND people && %s::text[] THEN 1 ELSE 0 END
                            + CASE WHEN COALESCE(array_length(%s::text[], 1), 0) > 0
                                 AND roles && %s::text[] THEN 1 ELSE 0 END
                            + CASE WHEN COALESCE(array_length(%s::text[], 1), 0) > 0
                                 AND fine_grained_topics && %s::text[] THEN 1 ELSE 0 END
                        ) AS entity_matches
                    FROM scored
                )
                SELECT
                    id, document_id, title, document_version, heading_path,
                    content, category, sub_category, people, roles,
                    fine_grained_topics, vector_score, text_score,
                    vector_rank, text_rank, entity_matches,
                    (
                        (%s / (%s + vector_rank)::float)
                        + (%s / (%s + text_rank)::float)
                        + (%s * LEAST(1.0, entity_matches / 2.0) * 0.01)
                    ) AS rank_order
                FROM ranked
                ORDER BY rank_order DESC, vector_score DESC
                LIMIT %s
                """,
                tuple(
                    [
                        *filter_params, query_vector, candidate_limit,
                        *filter_params, query_text, query_text, candidate_limit,
                        query_vector, query_text,
                        people_arr, people_arr,
                        roles_arr, roles_arr,
                        topics_arr, topics_arr,
                        vector_weight, rrf_k,
                        text_weight, rrf_k,
                        entity_boost_weight,
                        limit,
                    ]
                ),
            )
            return cur.fetchall()
    finally:
        conn.close()


def _compute_calibrated_score(
    vector_score: float,
    text_score: float,
    vector_weight: float,
    text_weight: float,
    vector_rank: int,
    text_rank: int,
    rrf_k: int,
    entity_matches: int,
    entity_boost_weight: float,
) -> tuple[float, float, float]:
    norm_text = text_score / (1.0 + text_score) if text_score > 0 else 0.0
    base_rel = vector_weight * max(0.0, vector_score) + text_weight * norm_text

    max_rrf = (vector_weight + text_weight) / (rrf_k + 1)
    raw_rrf = (vector_weight / (rrf_k + vector_rank)) + (text_weight / (rrf_k + text_rank))
    rrf_norm = min(1.0, raw_rrf / max_rrf) if max_rrf > 0 else 0.0

    entity_score = min(1.0, entity_matches / 2.0) if entity_matches > 0 else 0.0
    entity_bonus = entity_boost_weight * entity_score if base_rel > 0.25 else 0.0

    combined = min(1.0, 0.75 * base_rel + 0.25 * rrf_norm * max(0.0, base_rel) + entity_bonus)
    return float(combined), float(rrf_norm), float(entity_score)


def hybrid_search(
    query_text: str,
    limit: int = 20,
    vector_weight: float | None = None,
    text_weight: float | None = None,
    _filter_document_title: str | None = None,
    query_vector: list[float] | None = None,
    query_entities: dict | None = None,
    user_role: str | None = None,
) -> list[RetrievedChunk]:
    """Runs RRF + entity-boosted + ACL-filtered hybrid search."""
    config = get_engine_config()
    vector_weight = config.vector_weight if vector_weight is None else vector_weight
    text_weight = config.text_weight if text_weight is None else text_weight
    if query_vector is None:
        query_vector = embed_query(query_text)

    entities = query_entities or {}
    kwargs: dict = {
        "rrf_k": config.rrf_k,
        "query_people": entities.get("people") or [],
        "query_roles": entities.get("roles") or [],
        "query_topics": entities.get("topics") or [],
        "entity_boost_weight": config.entity_boost_weight,
    }
    if user_role:
        kwargs["user_role"] = user_role

    rows = with_db_breaker(
        _run_query,
        query_vector,
        query_text,
        vector_weight,
        text_weight,
        limit,
        _filter_document_title,
        **kwargs,
    )

    results = []
    for row in rows:
        (
            chunk_id, document_id, title, version, heading_path, content,
            category, sub_category, people, roles, topics,
            vector_score, text_score, vector_rank, text_rank, entity_matches, _rank_order,
        ) = row
        combined, rrf_norm, entity_score = _compute_calibrated_score(
            float(vector_score),
            float(text_score),
            vector_weight,
            text_weight,
            int(vector_rank),
            int(text_rank),
            config.rrf_k,
            int(entity_matches),
            config.entity_boost_weight,
        )
        results.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                document_id=str(document_id),
                document_title=title,
                document_version=version,
                heading_path=heading_path,
                content=content,
                category=category,
                sub_category=sub_category,
                people=people or [],
                roles=roles or [],
                fine_grained_topics=topics or [],
                vector_score=float(vector_score),
                text_score=float(text_score),
                combined_score=combined,
                rrf_score=rrf_norm,
                entity_score=entity_score,
            )
        )
    # The SQL ranks by its own `rank_order`, but the calibrated score returned
    # to callers (combined_score) is computed here and applies the entity boost
    # with different weighting. Re-sort so the list order always matches the
    # score callers see and downstream reranking relies on.
    results.sort(key=lambda chunk: chunk.combined_score, reverse=True)
    return results
