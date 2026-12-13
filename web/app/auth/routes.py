import logging
import secrets

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse

from web.app.auth.csrf import verify_csrf
from web.app.auth.rate_limit import is_locked, login_key, register_failure, reset
from web.app.auth.session import is_authenticated, log_in, log_out
from web.app.auth.users import authenticate_user
from web.app.config import Settings, get_settings
from web.app.db import get_connection
from web.app.templating import templates

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/login")
def login_form(request: Request):
    if is_authenticated(request):
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(request, "login.html", {"error": None})


@router.post("/login")
def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    settings: Settings = Depends(get_settings),
):
    key = login_key(request.client.host if request.client else None, username)
    locked, retry_after = is_locked(key)
    if locked:
        return templates.TemplateResponse(
            request,
            "login.html",
            {"error": f"Too many failed attempts. Please try again in {retry_after} seconds."},
            status_code=429,
        )

    # 1. Try Postgres-backed RBAC users table first
    db_user_exists = False
    try:
        with get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = %s", (username.strip(),)
            ).fetchone()
            db_user_exists = existing is not None
        if db_user_exists:
            user = authenticate_user(username, password)
            if user:
                reset(key)
                log_in(request, user_id=user["username"], user_role=user["role"])
                return RedirectResponse(url="/", status_code=303)
            register_failure(key)
            return templates.TemplateResponse(
                request,
                "login.html",
                {"error": "Invalid username or password."},
                status_code=401,
            )
    except Exception as exc:
        logger.debug("DB auth unavailable, checking bootstrap admin credentials: %s", exc)

    # 2. Bootstrap / unit-test fallback for configured APP_USERNAME (admin role)
    user_ok = secrets.compare_digest(username.encode("utf-8"), settings.APP_USERNAME.encode("utf-8"))
    pass_ok = secrets.compare_digest(password.encode("utf-8"), settings.APP_PASSWORD.encode("utf-8"))
    if user_ok and pass_ok:
        reset(key)
        log_in(request, user_id=username, user_role="admin")
        return RedirectResponse(url="/", status_code=303)

    register_failure(key)
    return templates.TemplateResponse(
        request,
        "login.html",
        {"error": "Invalid username or password."},
        status_code=401,
    )


@router.post("/logout", dependencies=[Depends(verify_csrf)])
def logout(request: Request):
    log_out(request)
    return RedirectResponse(url="/login", status_code=303)
