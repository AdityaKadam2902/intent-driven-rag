"""
Immutable enterprise audit logger for query turns and guardrail blocks, plus
helpers for recording administrative/governance actions.
"""
import json
import logging
import uuid

from web.app.config import get_settings
from web.app.db import get_connection

logger = logging.getLogger(__name__)


def record_audit_event(
    *,
    trace_id: str,
    user_id: str,
    user_role: str,
    session_id: str | None = None,
    assistant_id: str | None = None,
    query_preview: str | None = None,
    intention: str | None = None,
    cache_hit: bool | None = None,
    confidence: str | None = None,
    doc_versions: dict | None = None,
    latency_ms: int | None = None,
    blocked_reason: str | None = None,
) -> None:
    """Best-effort audit record writer. Logs warning rather than failing the
    user response if the audit table is unreachable."""
    try:
        preview = (query_preview or "")[:200]
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs
                    (trace_id, user_id, user_role, session_id, assistant_id,
                     query_preview, intention, cache_hit, confidence,
                     doc_versions, latency_ms, blocked_reason)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    trace_id,
                    user_id,
                    user_role,
                    session_id,
                    assistant_id,
                    preview,
                    intention,
                    cache_hit,
                    confidence,
                    json.dumps(doc_versions) if doc_versions is not None else None,
                    latency_ms,
                    blocked_reason,
                ),
            )
    except Exception as exc:
        logger.debug("Audit log write skipped: %s", exc)


def record_admin_action(
    *,
    user_id: str,
    user_role: str,
    action: str,
    assistant_id: str | None = None,
    target: str | None = None,
    session_id: str | None = None,
) -> None:
    """Records a privileged action (upload/ingest/toggle/delete/user upsert).

    Gated by AUDIT_ADMIN_ACTIONS so deployments (and unit tests) can opt out.
    """
    if not get_settings().AUDIT_ADMIN_ACTIONS:
        return
    preview = f"{action}: {target}" if target else action
    record_audit_event(
        trace_id=str(uuid.uuid4()),
        user_id=user_id,
        user_role=user_role,
        session_id=session_id,
        assistant_id=assistant_id,
        query_preview=preview,
        intention=action,
    )


def get_recent_audit_logs(limit: int = 50) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT trace_id, user_id, user_role, assistant_id, query_preview,
                   intention, cache_hit, confidence, latency_ms, blocked_reason, created_at
            FROM audit_logs
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
