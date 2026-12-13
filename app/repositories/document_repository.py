"""
Document repository - the ONLY place that writes to sop_documents,
sop_chunks, and sop_facts.
"""
from dataclasses import dataclass

from app.database.postgres import get_connection
from app.ingestion.loaders.metadata_parser import parse_allowed_roles


@dataclass
class ChunkRecord:
    chunk_index: int
    heading_path: str
    content: str
    category: str | None
    sub_category: str | None
    people: list[str]
    roles: list[str]
    fine_grained_topics: list[str]
    embedding: list[float]


@dataclass
class FactRecord:
    chunk_index: int | None
    policy: str
    value: str
    condition: str | None
    source_heading: str | None


def get_document_version(title: str) -> str | None:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT version FROM sop_documents WHERE title = %s "
                "ORDER BY ingested_at DESC LIMIT 1",
                (title,),
            )
            row = cur.fetchone()
            return row[0] if row else None
    finally:
        conn.close()


def upsert_document(
    metadata: dict,
    chunks: list[ChunkRecord],
    facts: list[FactRecord] | None = None,
) -> str:
    """Atomically writes a document, its chunks, and optional structured
    facts, replacing any prior version in the same transaction."""
    allowed_roles = parse_allowed_roles(metadata.get("Allowed Roles"))

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM sop_documents WHERE title = %s "
                    "ORDER BY ingested_at DESC LIMIT 1",
                    (metadata.get("Title"),),
                )
                existing = cur.fetchone()
                old_document_id = existing[0] if existing else None

                cur.execute(
                    """
                    INSERT INTO sop_documents
                        (title, category, sub_category, version, status,
                         is_active, allowed_roles, created_by, created_date,
                         updated_by, updated_date, source_ref)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (title, version) DO UPDATE
                        SET status = EXCLUDED.status,
                            is_active = EXCLUDED.is_active,
                            allowed_roles = EXCLUDED.allowed_roles
                    RETURNING id
                    """,
                    (
                        metadata.get("Title"),
                        metadata.get("Category"),
                        metadata.get("Sub Category"),
                        metadata.get("Version"),
                        metadata.get("Status"),
                        metadata.get("Is Active"),
                        allowed_roles,
                        metadata.get("Created By"),
                        metadata.get("Created Date"),
                        metadata.get("Updated By"),
                        metadata.get("Updated Date"),
                        metadata.get("source_ref"),
                    ),
                )
                new_document_id = cur.fetchone()[0]

                if old_document_id and old_document_id == new_document_id:
                    cur.execute("DELETE FROM sop_facts WHERE document_id = %s", (new_document_id,))
                    cur.execute("DELETE FROM sop_chunks WHERE document_id = %s", (new_document_id,))

                chunk_id_by_index: dict[int, str] = {}
                for c in chunks:
                    cur.execute(
                        """
                        INSERT INTO sop_chunks
                            (document_id, document_version, chunk_index,
                             heading_path, content, category, sub_category,
                             people, roles, fine_grained_topics, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (
                            new_document_id,
                            metadata.get("Version"),
                            c.chunk_index,
                            c.heading_path,
                            c.content,
                            c.category,
                            c.sub_category,
                            c.people,
                            c.roles,
                            c.fine_grained_topics,
                            c.embedding,
                        ),
                    )
                    chunk_id_by_index[c.chunk_index] = cur.fetchone()[0]

                for f in facts or []:
                    chunk_id = (
                        chunk_id_by_index.get(f.chunk_index)
                        if f.chunk_index is not None
                        else None
                    )
                    cur.execute(
                        """
                        INSERT INTO sop_facts
                            (document_id, document_version, chunk_id,
                             policy, value, condition, source_heading)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            new_document_id,
                            metadata.get("Version"),
                            chunk_id,
                            f.policy,
                            f.value,
                            f.condition,
                            f.source_heading,
                        ),
                    )

                if old_document_id and old_document_id != new_document_id:
                    cur.execute(
                        "DELETE FROM sop_documents WHERE id = %s", (old_document_id,)
                    )

                return str(new_document_id)
    finally:
        conn.close()


def set_document_status(
    title: str,
    status: str,
    is_active: str,
    allowed_roles: list[str] | None = None,
) -> bool:
    """Updates publish/active lifecycle state (and optionally ACL roles) for a document."""
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                if allowed_roles is not None:
                    cur.execute(
                        "UPDATE sop_documents SET status = %s, is_active = %s, allowed_roles = %s WHERE title = %s",
                        (status, is_active, parse_allowed_roles(allowed_roles), title),
                    )
                else:
                    cur.execute(
                        "UPDATE sop_documents SET status = %s, is_active = %s WHERE title = %s",
                        (status, is_active, title),
                    )
                return cur.rowcount > 0
    finally:
        conn.close()


def delete_document(title: str) -> bool:
    """Deletes a document and cascades its chunks and structured facts."""
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM sop_documents WHERE title = %s", (title,))
                return cur.rowcount > 0
    finally:
        conn.close()


def get_servable_chunk_count() -> int:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) FROM sop_chunks c
                JOIN sop_documents d ON d.id = c.document_id
                WHERE d.status = 'Published' AND d.is_active = 'Active'
                """
            )
            return cur.fetchone()[0]
    finally:
        conn.close()


def get_ingested_documents(user_role: str | None = None) -> list[dict]:
    """Returns one row per currently-stored document for the web portal.

    When `user_role` is supplied, only documents whose `allowed_roles`
    include that role are returned. This mirrors the retrieval-time ACL so
    the governance UI cannot expose documents a user is not allowed to read.
    """
    role = _normalize_role(user_role)
    role_filter = "WHERE %s = ANY(d.allowed_roles)" if role is not None else ""
    params: tuple = (role,) if role is not None else ()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT d.title, d.category, d.sub_category, d.version,
                       d.status, d.is_active, d.allowed_roles, d.ingested_at,
                       COUNT(c.id) AS chunk_count
                FROM sop_documents d
                LEFT JOIN sop_chunks c ON c.document_id = d.id
                {role_filter}
                GROUP BY d.id
                ORDER BY d.ingested_at DESC
                """,
                params,
            )
            rows = cur.fetchall()
            return [
                {
                    "title": r[0],
                    "category": r[1],
                    "sub_category": r[2],
                    "version": r[3],
                    "status": r[4],
                    "is_active": r[5],
                    "allowed_roles": r[6] or [],
                    "ingested_at": r[7],
                    "chunk_count": r[8],
                }
                for r in rows
            ]
    finally:
        conn.close()


def get_facts_for_document(title: str, user_role: str | None = None) -> list[dict]:
    """Returns structured facts for a document, optionally ACL-filtered by role."""
    role = _normalize_role(user_role)
    role_filter = "AND %s = ANY(d.allowed_roles)" if role is not None else ""
    params: tuple = (title, role) if role is not None else (title,)
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT f.policy, f.value, f.condition, f.source_heading, f.document_version
                FROM sop_facts f
                JOIN sop_documents d ON d.id = f.document_id
                WHERE d.title = %s
                {role_filter}
                ORDER BY f.id
                """,
                params,
            )
            return [
                {
                    "policy": r[0],
                    "value": r[1],
                    "condition": r[2],
                    "source_heading": r[3],
                    "document_version": r[4],
                }
                for r in cur.fetchall()
            ]
    finally:
        conn.close()


def is_document_visible(title: str, user_role: str) -> bool:
    """True when `user_role` is permitted to read the named document."""
    role = _normalize_role(user_role)
    if role is None:
        return False
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM sop_documents "
                "WHERE title = %s AND %s = ANY(allowed_roles) LIMIT 1",
                (title, role),
            )
            return cur.fetchone() is not None
    finally:
        conn.close()


def _normalize_role(user_role: str | None) -> str | None:
    if not user_role:
        return None
    role = user_role.strip().lower()
    return role or None
