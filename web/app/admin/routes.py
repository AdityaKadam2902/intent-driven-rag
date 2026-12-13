"""
Executive Analytics & Governance Dashboard (/admin) for admins and managers.
"""
import json
import os

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import JSONResponse, RedirectResponse

from app.cache.metrics import get_cache_metrics
from app.cache.redis_client import get_redis_breaker_state
from app.database.postgres import get_db_breaker_state
from app.llm.gemini import get_breaker_state as get_gemini_breaker_state
from web.app.auth.audit import get_recent_audit_logs, record_admin_action
from web.app.auth.csrf import verify_csrf
from web.app.auth.session import current_role
from web.app.auth.users import create_user, list_users
from web.app.chat.feedback import (
    export_feedback_golden,
    feedback_summary,
    list_feedback,
)
from web.app.dependencies import require_role
from web.app.templating import templates

router = APIRouter(prefix="/admin")

_ABLATION_REPORT_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "evaluation",
        "reports",
        "ablation_report.json",
    )
)


def _load_ablation_report() -> dict | None:
    if not os.path.isfile(_ABLATION_REPORT_PATH):
        return None
    try:
        with open(_ABLATION_REPORT_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@router.get("")
def admin_dashboard(
    request: Request,
    _user_id: str = Depends(require_role("admin", "manager")),
):
    cache_stats = get_cache_metrics().snapshot()
    breakers = {
        "gemini": get_gemini_breaker_state(),
        "postgres": get_db_breaker_state(),
        "redis": get_redis_breaker_state(),
    }
    try:
        audit_logs = get_recent_audit_logs(limit=25)
    except Exception:
        audit_logs = []
    try:
        users = list_users()
    except Exception:
        users = []

    fb_summary = feedback_summary()
    recent_feedback = list_feedback(limit=25)
    ablation = _load_ablation_report()

    return templates.TemplateResponse(
        request,
        "admin.html",
        {
            "cache_stats": cache_stats,
            "breakers": breakers,
            "audit_logs": audit_logs,
            "users": users,
            "fb_summary": fb_summary,
            "recent_feedback": recent_feedback,
            "ablation": ablation,
        },
    )


@router.post("/users", dependencies=[Depends(verify_csrf)])
def upsert_rbac_user(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    role: str = Form("employee"),
    user_id: str = Depends(require_role("admin")),
):
    if username.strip() and password:
        create_user(username=username, password=password, role=role)
        record_admin_action(
            user_id=user_id,
            user_role=current_role(request),
            action="admin.user.upsert",
            target=f"{username.strip()} ({role})",
        )
    return RedirectResponse(url="/admin", status_code=303)


@router.get("/feedback/export")
def export_negative_feedback(
    _user_id: str = Depends(require_role("admin", "manager")),
):
    payload = export_feedback_golden(limit=200)
    return JSONResponse(
        payload,
        headers={
            "Content-Disposition": 'attachment; filename="feedback_golden_candidates.json"'
        },
    )
