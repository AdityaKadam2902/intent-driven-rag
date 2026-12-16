"""
Structured fact retriever - queries `sop_facts` with Published + Active
and optional document-level ACL (`allowed_roles`) enforcement.
"""
from dataclasses import dataclass

from app.config.engine_config import get_engine_config
from app.database.postgres import get_connection, with_db_breaker


@dataclass
class RetrievedFact:
    fact_id: str
    document_id: str
    document_title: str
    document_version: str
    policy: str
    value: str
    condition: str | None
    source_heading: str | None
    score: float


def _run_fact_query(query_text: str, limit: int, user_role: str | None = None):
    role_filter = ""
    params: list = [query_text, query_text]
    if user_role:
        role_filter = "AND %s = ANY(d.allowed_roles)"
        params.append(user_role.strip().lower())
    params.append(limit)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                WITH q AS (
                    SELECT
                        websearch_to_tsquery('english', %s) AS tsq_and,
                        NULLIF(
                            replace(plainto_tsquery('english', %s)::text, ' & ', ' | '),
                            ''
                        )::tsquery AS tsq_or
                ),
                doc_facts AS (
                    SELECT
                        f.id,
                        f.document_id,
                        d.title,
                        f.document_version,
                        f.policy,
                        f.value,
                        f.condition,
                        f.source_heading,
                        to_tsvector(
                            'english',
                            replace(f.policy, '_', ' ') || ' ' || f.value || ' ' ||
                            COALESCE(f.condition, '') || ' ' || COALESCE(f.source_heading, '')
                        ) AS tsv
                    FROM sop_facts f
                    JOIN sop_documents d ON d.id = f.document_id
                    WHERE d.status = 'Published'
                      AND d.is_active = 'Active'
                      {role_filter}
                )
                SELECT
                    df.id,
                    df.document_id,
                    df.title,
                    df.document_version,
                    df.policy,
                    df.value,
                    df.condition,
                    df.source_heading,
                    (
                        2.0 * COALESCE(ts_rank_cd(df.tsv, q.tsq_and), 0.0)
                        + COALESCE(ts_rank_cd(df.tsv, q.tsq_or), 0.0)
                    ) AS rank_score
                FROM doc_facts df
                CROSS JOIN q
                WHERE q.tsq_or IS NOT NULL
                  AND df.tsv @@ q.tsq_or
                ORDER BY rank_score DESC
                LIMIT %s
                """,
                tuple(params),
            )
            return cur.fetchall()
    finally:
        conn.close()


def search_facts(
    query_text: str,
    limit: int | None = None,
    user_role: str | None = None,
) -> list[RetrievedFact]:
    if not query_text or not query_text.strip():
        return []
    lim = get_engine_config().fact_retrieve_top_n if limit is None else limit
    rows = with_db_breaker(_run_fact_query, query_text, lim, user_role)
    return [
        RetrievedFact(
            fact_id=str(r[0]),
            document_id=str(r[1]),
            document_title=r[2],
            document_version=r[3],
            policy=r[4],
            value=r[5],
            condition=r[6],
            source_heading=r[7],
            score=float(r[8]),
        )
        for r in rows
    ]
