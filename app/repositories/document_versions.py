"""
Read-only helper for the cache layer: which documents are currently
servable (optionally scoped by user_role ACL), and at what version.
"""
from app.database.postgres import get_connection, with_db_breaker


def _query_versions(user_role: str | None = None):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if user_role:
                cur.execute(
                    "SELECT title, version FROM sop_documents "
                    "WHERE status = 'Published' AND is_active = 'Active' "
                    "AND %s = ANY(allowed_roles)",
                    (user_role.strip().lower(),),
                )
            else:
                cur.execute(
                    "SELECT title, version FROM sop_documents "
                    "WHERE status = 'Published' AND is_active = 'Active'"
                )
            return cur.fetchall()
    finally:
        conn.close()


def get_all_document_versions(user_role: str | None = None) -> dict[str, str]:
    """Returns {title: version} for Published + Active documents visible to `user_role`."""
    rows = (
        with_db_breaker(_query_versions, user_role)
        if user_role
        else with_db_breaker(_query_versions)
    )
    return {title: version for title, version in rows}
