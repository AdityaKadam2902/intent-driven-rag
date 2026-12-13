from fastapi import APIRouter, Depends, Request

from web.app.assistants.registry import ASSISTANT_REGISTRY
from web.app.dependencies import require_login
from web.app.templating import templates

router = APIRouter()


@router.get("/")
def dashboard(request: Request, user_id: str = Depends(require_login)):
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "user_id": user_id,
            "assistants": list(ASSISTANT_REGISTRY.values()),
        },
    )
