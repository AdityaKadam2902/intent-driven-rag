import logging
import os
import re
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, Form, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, RedirectResponse

from app.repositories.document_repository import (
    delete_document,
    get_facts_for_document,
    is_document_visible,
    set_document_status,
)
from app.security.prompt_firewall import is_safe_upload_bytes as _is_safe_upload_bytes
from web.app.assistants.registry import get_assistant
from web.app.auth.audit import record_admin_action
from web.app.auth.csrf import verify_csrf
from web.app.auth.session import current_role
from web.app.config import get_settings
from web.app.dependencies import require_login, require_role
from web.app.documents.ingestion_status import (
    get_latest_run,
    mark_failed,
    mark_success,
    start_run,
)
from web.app.templating import templates

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents")

_SAFE_FILENAME_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._ -]*\.(txt|md|markdown|pdf|docx)$",
    re.IGNORECASE,
)


def _staging_dir(assistant_id: str) -> str:
    settings = get_settings()
    path = os.path.abspath(os.path.join(settings.UPLOAD_STAGING_DIR, assistant_id))
    os.makedirs(path, exist_ok=True)
    return path


def _sanitize_upload_filename(raw_filename: str | None) -> str | None:
    if not raw_filename:
        return None
    if "/" in raw_filename or "\\" in raw_filename or ".." in raw_filename:
        return None
    name = os.path.basename(raw_filename).strip()
    if not name or not _SAFE_FILENAME_RE.match(name):
        return None
    return name


def _run_ingestion(assistant_id: str, run_id: int) -> None:
    assistant = get_assistant(assistant_id)
    try:
        summary = assistant.ingest_directory(_staging_dir(assistant_id))
        processed = summary.get("inserted", 0) + summary.get("updated", 0)
        errors = summary.get("errors") or []
        if errors:
            mark_failed(run_id, "; ".join(errors))
        else:
            mark_success(run_id, processed)
    except Exception as exc:
        mark_failed(run_id, str(exc))


@router.get("/{assistant_id}")
def documents_page(
    request: Request,
    assistant_id: str,
    rejected: str | None = None,
    user_id: str = Depends(require_login),
):
    try:
        assistant = get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    user_role = current_role(request)
    latest_run = get_latest_run(assistant_id)
    documents = assistant.list_documents(user_role=user_role)
    staged_files = sorted(os.listdir(_staging_dir(assistant_id)))
    error_msg = f"Rejected unsafe or invalid upload(s): {rejected}" if rejected else None

    return templates.TemplateResponse(
        request,
        "documents.html",
        {
            "assistant": assistant,
            "documents": documents,
            "staged_files": staged_files,
            "latest_run": latest_run,
            "error": error_msg,
        },
    )


@router.post("/{assistant_id}/upload", dependencies=[Depends(verify_csrf)])
def upload_documents(
    request: Request,
    assistant_id: str,
    files: list[UploadFile],
    user_id: str = Depends(require_role("admin", "manager")),
):
    try:
        get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    settings = get_settings()
    staging = _staging_dir(assistant_id)
    max_bytes = settings.MAX_UPLOAD_SIZE_BYTES

    rejected: list[str] = []
    for f in files:
        safe_name = _sanitize_upload_filename(f.filename)
        if not safe_name:
            if f.filename:
                rejected.append(os.path.basename(f.filename))
            continue

        dest = os.path.abspath(os.path.join(staging, safe_name))
        if os.path.commonpath([staging, dest]) != staging:
            rejected.append(safe_name)
            continue

        written = 0
        too_large = False
        unsafe_binary = False
        first_chunk = True
        with open(dest, "wb") as out:
            while True:
                chunk = f.file.read(65536)
                if not chunk:
                    break
                if first_chunk:
                    first_chunk = False
                    if not _is_safe_upload_bytes(chunk[:64], safe_name):
                        unsafe_binary = True
                        break
                if safe_name.lower().endswith((".txt", ".md", ".markdown")) and b"\x00" in chunk:
                    unsafe_binary = True
                    break
                written += len(chunk)
                if written > max_bytes:
                    too_large = True
                    break
                out.write(chunk)
        if too_large or unsafe_binary:
            rejected.append(safe_name)
            if os.path.exists(dest):
                os.remove(dest)

    staged = sorted(os.listdir(staging))
    record_admin_action(
        user_id=user_id,
        user_role=current_role(request),
        action="document.upload",
        assistant_id=assistant_id,
        target=", ".join(staged[:10]) if staged else "none",
    )

    redirect_url = f"/documents/{assistant_id}"
    if rejected:
        redirect_url += f"?rejected={quote(', '.join(rejected[:5]))}"
    return RedirectResponse(url=redirect_url, status_code=303)


@router.post("/{assistant_id}/ingest", dependencies=[Depends(verify_csrf)])
def trigger_ingestion(
    request: Request,
    assistant_id: str,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(require_role("admin", "manager")),
):
    try:
        get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    run_id = start_run(assistant_id)
    background_tasks.add_task(_run_ingestion, assistant_id, run_id)
    record_admin_action(
        user_id=user_id,
        user_role=current_role(request),
        action="document.ingest",
        assistant_id=assistant_id,
        target=f"run_id={run_id}",
    )

    return RedirectResponse(url=f"/documents/{assistant_id}", status_code=303)


@router.post("/{assistant_id}/toggle", dependencies=[Depends(verify_csrf)])
def toggle_document_status(
    request: Request,
    assistant_id: str,
    title: str = Form(...),
    status: str = Form(...),
    is_active: str = Form(...),
    user_id: str = Depends(require_role("admin", "manager")),
):
    try:
        get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    new_active = "Inactive" if is_active == "Active" else "Active"
    set_document_status(title=title, status=status, is_active=new_active)
    record_admin_action(
        user_id=user_id,
        user_role=current_role(request),
        action="document.toggle",
        assistant_id=assistant_id,
        target=f"{title} -> {new_active}",
    )
    return RedirectResponse(url=f"/documents/{assistant_id}", status_code=303)


@router.post("/{assistant_id}/delete", dependencies=[Depends(verify_csrf)])
def remove_document(
    request: Request,
    assistant_id: str,
    title: str = Form(...),
    user_id: str = Depends(require_role("admin")),
):
    try:
        get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    delete_document(title=title)
    record_admin_action(
        user_id=user_id,
        user_role=current_role(request),
        action="document.delete",
        assistant_id=assistant_id,
        target=title,
    )
    return RedirectResponse(url=f"/documents/{assistant_id}", status_code=303)


@router.get("/{assistant_id}/status")
def ingestion_status_json(
    assistant_id: str,
    _user_id: str = Depends(require_login),
):
    try:
        get_assistant(assistant_id)
    except ValueError:
        return JSONResponse({"error": "Unknown assistant."}, status_code=404)
    latest = get_latest_run(assistant_id)
    return JSONResponse({"latest_run": jsonable_encoder(latest)})


@router.get("/{assistant_id}/facts")
def document_facts_json(
    request: Request,
    assistant_id: str,
    title: str,
    user_id: str = Depends(require_login),
):
    try:
        get_assistant(assistant_id)
    except ValueError:
        return JSONResponse({"error": "Unknown assistant."}, status_code=404)

    user_role = current_role(request)
    try:
        if not is_document_visible(title, user_role):
            return JSONResponse(
                {"error": "You do not have access to this document."},
                status_code=403,
            )
        facts = get_facts_for_document(title, user_role=user_role)
    except Exception:
        logger.exception("Failed to load structured facts for document %r", title)
        return JSONResponse(
            {"error": "Could not load structured facts. Please try again."},
            status_code=503,
        )
    return JSONResponse({"title": title, "facts": facts})
