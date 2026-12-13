"""
Session-bound CSRF protection for HTML forms and AJAX POST endpoints.
"""
import secrets

from fastapi import HTTPException, Request

from web.app.config import get_settings

CSRF_SESSION_KEY = "csrf_token"


def get_csrf_token(request: Request) -> str:
    token = request.session.get(CSRF_SESSION_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        request.session[CSRF_SESSION_KEY] = token
    return token


async def verify_csrf(request: Request) -> None:
    """Validates CSRF token from X-CSRF-Token header or form `csrf_token`
    against the signed session token when settings.CSRF_ENABLED is True."""
    if not get_settings().CSRF_ENABLED:
        return

    expected = request.session.get(CSRF_SESSION_KEY)
    submitted = request.headers.get("X-CSRF-Token")
    if not submitted:
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
            form = await request.form()
            raw = form.get("csrf_token")
            submitted = raw if isinstance(raw, str) else None

    if not expected or not submitted or not secrets.compare_digest(expected, submitted):
        raise HTTPException(status_code=403, detail="CSRF verification failed.")
