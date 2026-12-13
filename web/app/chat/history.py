"""
Owns the chat_turns table with trace/user/latency attribution.
"""
import json

from web.app.db import get_connection


def get_conversation_history(session_id: str, assistant_id: str) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM chat_turns
            WHERE session_id = %s AND assistant_id = %s
            ORDER BY turn_index ASC
            """,
            (session_id, assistant_id),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def get_display_turns(session_id: str, assistant_id: str) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content, confidence, sources, intention, trace_id, latency_ms, created_at
            FROM chat_turns
            WHERE session_id = %s AND assistant_id = %s
            ORDER BY turn_index ASC
            """,
            (session_id, assistant_id),
        ).fetchall()
    return list(rows)


def _acquire_turn_lock(conn, session_id: str, assistant_id: str) -> None:
    conn.execute(
        "SELECT pg_advisory_xact_lock(hashtext(%s))",
        (f"{session_id}:{assistant_id}",),
    )


def append_user_turn(
    session_id: str,
    assistant_id: str,
    content: str,
    user_id: str | None = None,
    trace_id: str | None = None,
) -> None:
    with get_connection() as conn:
        _acquire_turn_lock(conn, session_id, assistant_id)
        conn.execute(
            """
            INSERT INTO chat_turns
                (session_id, assistant_id, turn_index, role, content, user_id, trace_id)
            SELECT %s, %s, COALESCE(MAX(turn_index), -1) + 1, 'user', %s, %s, %s
            FROM chat_turns
            WHERE session_id = %s AND assistant_id = %s
            """,
            (session_id, assistant_id, content, user_id, trace_id, session_id, assistant_id),
        )


def append_assistant_turn(
    session_id: str,
    assistant_id: str,
    content: str,
    confidence: str | None,
    sources: list | None,
    intention: str | None,
    user_id: str | None = None,
    trace_id: str | None = None,
    latency_ms: int | None = None,
) -> None:
    with get_connection() as conn:
        _acquire_turn_lock(conn, session_id, assistant_id)
        conn.execute(
            """
            INSERT INTO chat_turns
                (session_id, assistant_id, turn_index, role, content,
                 confidence, sources, intention, user_id, trace_id, latency_ms)
            SELECT %s, %s, COALESCE(MAX(turn_index), -1) + 1, 'assistant', %s,
                   %s, %s, %s, %s, %s, %s
            FROM chat_turns
            WHERE session_id = %s AND assistant_id = %s
            """,
            (
                session_id,
                assistant_id,
                content,
                confidence,
                json.dumps(sources) if sources is not None else None,
                intention,
                user_id,
                trace_id,
                latency_ms,
                session_id,
                assistant_id,
            ),
        )


def clear_history(session_id: str, assistant_id: str) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            DELETE FROM chat_turns
            WHERE session_id = %s AND assistant_id = %s
            """,
            (session_id, assistant_id),
        )
