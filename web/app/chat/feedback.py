"""
User answer feedback repository + export to golden benchmark JSON format.
"""
import logging

from web.app.db import get_connection

logger = logging.getLogger(__name__)


def record_feedback(
    *,
    trace_id: str | None,
    session_id: str | None,
    assistant_id: str,
    user_id: str,
    rating: str,
    question: str | None = None,
    answer_preview: str | None = None,
    note: str | None = None,
) -> int:
    normalized = (rating or "").strip().lower()
    if normalized not in ("up", "down"):
        raise ValueError("rating must be 'up' or 'down'")

    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO chat_feedback
                (trace_id, session_id, assistant_id, user_id, rating,
                 question, answer_preview, note)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                trace_id,
                session_id,
                assistant_id,
                user_id,
                normalized,
                (question or "")[:500] if question else None,
                (answer_preview or "")[:500] if answer_preview else None,
                (note or "")[:500] if note else None,
            ),
        ).fetchone()
    return int(row["id"])


def list_feedback(limit: int = 50) -> list[dict]:
    try:
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, trace_id, assistant_id, user_id, rating,
                       question, answer_preview, note, created_at
                FROM chat_feedback
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception as exc:
        logger.debug("list_feedback skipped: %s", exc)
        return []


def feedback_summary() -> dict:
    try:
        with get_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE rating = 'up') AS up_count,
                    COUNT(*) FILTER (WHERE rating = 'down') AS down_count,
                    COUNT(*) AS total
                FROM chat_feedback
                """
            ).fetchone()
        return {
            "up": int(row["up_count"] or 0),
            "down": int(row["down_count"] or 0),
            "total": int(row["total"] or 0),
        }
    except Exception as exc:
        logger.debug("feedback_summary skipped: %s", exc)
        return {"up": 0, "down": 0, "total": 0}


def export_feedback_golden(limit: int = 100) -> dict:
    """Exports negative feedback (`rating = 'down'`) as starter golden benchmark cases
    ready for curation into `evaluation/golden_dataset/`."""
    cases: list[dict] = []
    for item in list_feedback(limit=limit):
        if item.get("rating") != "down" or not item.get("question"):
            continue
        cases.append(
            {
                "id": f"feedback_{item['id']}",
                "category": "exact_constraints",
                "targets": item.get("note") or "Flagged by user feedback for review",
                "question": item["question"],
                "expected_intention": "sop_qa",
            }
        )
    return {"version": "feedback_export", "cases": cases}
