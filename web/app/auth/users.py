"""
Postgres-backed RBAC user repository (`users` table).
"""
import logging

from web.app.auth.passwords import hash_password, verify_password
from web.app.db import get_connection

logger = logging.getLogger(__name__)
VALID_ROLES = ("admin", "manager", "employee", "intern")


def create_user(username: str, password: str, role: str = "employee") -> dict:
    clean_role = role.strip().lower()
    if clean_role not in VALID_ROLES:
        raise ValueError(f"Invalid role: {role}")
    pw_hash = hash_password(password)
    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO users (username, password_hash, role)
            VALUES (%s, %s, %s)
            ON CONFLICT (username) DO UPDATE
                SET password_hash = EXCLUDED.password_hash,
                    role = EXCLUDED.role,
                    is_active = TRUE
            RETURNING id, username, role, is_active
            """,
            (username.strip(), pw_hash, clean_role),
        ).fetchone()
    return dict(row)


def get_user_record(username: str) -> dict | None:
    """Lightweight lookup used to revalidate a session each request."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT username, role, is_active FROM users WHERE username = %s",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def authenticate_user(username: str, password: str) -> dict | None:
    """Verifies username + password against `users`. Returns user dict
    with role on success, None if invalid or user missing."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, username, password_hash, role, is_active
            FROM users
            WHERE username = %s
            """,
            (username.strip(),),
        ).fetchone()
    if not row or not row["is_active"]:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return {"id": row["id"], "username": row["username"], "role": row["role"]}


def list_users() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, username, role, is_active, created_at FROM users ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def ensure_seed_admin(username: str, password: str) -> None:
    """Seeds the configured APP_USERNAME as an admin if not present yet."""
    try:
        with get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = %s", (username,)
            ).fetchone()
        if not existing:
            create_user(username=username, password=password, role="admin")
    except Exception as exc:
        logger.debug("ensure_seed_admin skipped: %s", exc)
