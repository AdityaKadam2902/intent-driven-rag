import time

from fastapi import HTTPException, Request
from starlette.exceptions import HTTPException as StarletteHTTPException

from web.app.auth.session import (
    ROLE_KEY,
    current_role,
    current_user,
    is_authenticated,
    log_out,
)
from web.app.auth.users import get_user_record
from web.app.config import get_settings

# Revalidating against the users table on every request is authoritative but
# chatty against an unpooled/remote database, so role/active-state is cached
# briefly per process. Trade-off: a deactivation or demotion propagates within
# this window (default 30s) rather than instantly.
_USER_CACHE_TTL_SECONDS = 30
_user_cache: dict[str, tuple[float, dict | None]] = {}


class RedirectToLogin(StarletteHTTPException):
    """Raised by require_login; handled by an exception handler in main.py."""

    def __init__(self):
        super().__init__(status_code=303)


def reset_user_cache() -> None:
    _user_cache.clear()


def _get_user_record_cached(username: str) -> dict | None:
    now = time.monotonic()
    cached = _user_cache.get(username)
    if cached is not None and now - cached[0] < _USER_CACHE_TTL_SECONDS:
        return cached[1]
    record = get_user_record(username)
    _user_cache[username] = (now, record)
    return record


def _revalidate_session(request: Request) -> None:
    """Refreshes role and enforces deactivation from the users table.

    Disabled when SESSION_REVALIDATE=false (unit tests). If the database is
    unreachable we keep the session (availability over hard-failing). Unknown
    usernames are left untouched so the documented bootstrap-admin fallback
    keeps working.
    """
    if not get_settings().SESSION_REVALIDATE:
        return
    user_id = current_user(request)
    if not user_id:
        return
    try:
        record = _get_user_record_cached(user_id)
    except Exception:
        return
    if record is None:
        return
    if not record.get("is_active", True):
        log_out(request)
        raise RedirectToLogin()
    role = record.get("role")
    if role and role != request.session.get(ROLE_KEY):
        request.session[ROLE_KEY] = role


def require_login(request: Request) -> str:
    if not is_authenticated(request):
        raise RedirectToLogin()
    _revalidate_session(request)
    return current_user(request)


def require_role(*allowed_roles: str):
    """Dependency enforcing RBAC role membership on privileged routes."""
    normalized = {r.strip().lower() for r in allowed_roles}

    def _checker(request: Request) -> str:
        user_id = require_login(request)
        role = current_role(request).strip().lower()
        if role not in normalized:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{role}' is not permitted to perform this action.",
            )
        return user_id

    return _checker
