import io
import os
import shutil

import pytest

from web.app.assistants import registry
import web.app.documents.routes as documents_routes
from web.app.config import get_settings


class _FakeRunStore:
    def __init__(self):
        self.runs = {}  # assistant_id -> dict
        self._next_id = 1
        self.documents = [
            {
                "title": "Work From Home (WFH) Policy",
                "category": "HR",
                "sub_category": "WFH",
                "version": "1.0",
                "status": "Published",
                "is_active": "Active",
                "allowed_roles": ["admin", "manager", "employee", "intern"],
                "chunk_count": 9,
                "ingested_at": None,
            }
        ]

    def start_run(self, assistant_id):
        run_id = self._next_id
        self._next_id += 1
        self.runs[assistant_id] = {
            "id": run_id,
            "status": "running",
            "doc_count": None,
            "error_message": None,
        }
        return run_id

    def mark_success(self, run_id, doc_count):
        for run in self.runs.values():
            if run["id"] == run_id:
                run["status"] = "success"
                run["doc_count"] = doc_count

    def mark_failed(self, run_id, error_message):
        for run in self.runs.values():
            if run["id"] == run_id:
                run["status"] = "failed"
                run["error_message"] = error_message

    def get_latest_run(self, assistant_id):
        return self.runs.get(assistant_id)


@pytest.fixture
def fake_run_store(monkeypatch):
    store = _FakeRunStore()
    monkeypatch.setattr(documents_routes, "start_run", store.start_run)
    monkeypatch.setattr(documents_routes, "mark_success", store.mark_success)
    monkeypatch.setattr(documents_routes, "mark_failed", store.mark_failed)
    monkeypatch.setattr(documents_routes, "get_latest_run", store.get_latest_run)
    monkeypatch.setitem(
        registry.ASSISTANT_REGISTRY,
        "sop_assistant",
        registry.AssistantConfig(
            id="sop_assistant",
            name="Policy & SOP Assistant",
            description="test",
            build_graph=lambda: None,
            ingest_directory=lambda d: {"inserted": 1, "updated": 0, "errors": []},
            list_documents=lambda user_role=None: [
                d
                for d in store.documents
                if not user_role or user_role.lower() in d.get("allowed_roles", [])
            ],
        ),
    )
    return store


@pytest.fixture(autouse=True)
def clean_staging_dir():
    settings = get_settings()
    yield
    if os.path.isdir(settings.UPLOAD_STAGING_DIR):
        shutil.rmtree(settings.UPLOAD_STAGING_DIR)


def test_documents_page_requires_login(client, fake_run_store):
    resp = client.get("/documents/sop_assistant", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/login"


def test_documents_page_unknown_assistant_redirects_home(logged_in_client, fake_run_store):
    resp = logged_in_client.get("/documents/does_not_exist", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"


def test_documents_page_renders_ingested_list(logged_in_client, fake_run_store):
    resp = logged_in_client.get("/documents/sop_assistant")
    assert resp.status_code == 200
    assert "Work From Home (WFH) Policy" in resp.text
    assert "No files staged yet" in resp.text


def test_upload_stages_multi_format_files(logged_in_client, fake_run_store):
    for fname in ("policy.txt", "guide.md", "handbook.pdf", "sop.docx"):
        upload = {"files": (fname, io.BytesIO(b"some SOP content"), "application/octet-stream")}
        resp = logged_in_client.post(
            "/documents/sop_assistant/upload", files=upload, follow_redirects=False
        )
        assert resp.status_code == 303

    resp = logged_in_client.get("/documents/sop_assistant")
    for fname in ("policy.txt", "guide.md", "handbook.pdf", "sop.docx"):
        assert fname in resp.text


def test_upload_ignores_unsupported_files(logged_in_client, fake_run_store):
    upload = {"files": ("payload.exe", io.BytesIO(b"binary junk"), "application/octet-stream")}
    logged_in_client.post("/documents/sop_assistant/upload", files=upload)

    resp = logged_in_client.get("/documents/sop_assistant")
    assert "payload.exe" not in resp.text
    assert "No files staged yet" in resp.text


def test_upload_rejects_path_traversal_filenames(logged_in_client, fake_run_store):
    for bad_name in ("../../evil.txt", "..\\evil.txt", ".hidden.txt"):
        upload = {"files": (bad_name, io.BytesIO(b"bad"), "text/plain")}
        logged_in_client.post("/documents/sop_assistant/upload", files=upload)

    resp = logged_in_client.get("/documents/sop_assistant")
    assert "evil.txt" not in resp.text
    assert ".hidden.txt" not in resp.text
    assert "No files staged yet" in resp.text


def test_upload_rejects_oversized_file(logged_in_client, fake_run_store, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_BYTES", 10)
    upload = {"files": ("big.txt", io.BytesIO(b"0123456789ABCDEF"), "text/plain")}
    logged_in_client.post("/documents/sop_assistant/upload", files=upload)

    resp = logged_in_client.get("/documents/sop_assistant")
    assert "big.txt" not in resp.text
    assert "No files staged yet" in resp.text


def test_ingest_triggers_background_task_and_shows_running_status(
    logged_in_client, fake_run_store
):
    upload = {"files": ("policy.txt", io.BytesIO(b"content"), "text/plain")}
    logged_in_client.post("/documents/sop_assistant/upload", files=upload)

    resp = logged_in_client.post(
        "/documents/sop_assistant/ingest", follow_redirects=False
    )
    assert resp.status_code == 303

    resp = logged_in_client.get("/documents/sop_assistant")
    assert "success" in resp.text
    assert "1 documents processed" in resp.text
    assert 'data-running="false"' in resp.text


def test_documents_page_hides_documents_the_role_cannot_read(
    client_with_role, fake_run_store
):
    fake_run_store.documents.append(
        {
            "title": "Executive Bonus (Admin Only)",
            "category": "HR",
            "sub_category": "Compensation",
            "version": "1.0",
            "status": "Published",
            "is_active": "Active",
            "allowed_roles": ["admin", "manager"],
            "chunk_count": 1,
            "ingested_at": None,
        }
    )

    intern = client_with_role("intern")
    resp = intern.get("/documents/sop_assistant")
    assert resp.status_code == 200
    assert "Executive Bonus (Admin Only)" not in resp.text
    assert "Work From Home (WFH) Policy" in resp.text

    admin = client_with_role("admin")
    admin_resp = admin.get("/documents/sop_assistant")
    assert "Executive Bonus (Admin Only)" in admin_resp.text


def test_facts_endpoint_forbidden_when_role_lacks_access(
    client_with_role, fake_run_store, monkeypatch
):
    monkeypatch.setattr(documents_routes, "is_document_visible", lambda title, role: False)
    intern = client_with_role("intern")
    resp = intern.get(
        "/documents/sop_assistant/facts", params={"title": "Executive Bonus"}
    )
    assert resp.status_code == 403
    assert "do not have access" in resp.json()["error"]


def test_facts_endpoint_returns_facts_when_visible(
    client_with_role, fake_run_store, monkeypatch
):
    monkeypatch.setattr(documents_routes, "is_document_visible", lambda title, role: True)
    monkeypatch.setattr(
        documents_routes,
        "get_facts_for_document",
        lambda title, user_role=None: [{"policy": "holiday_cap", "value": "12 days"}],
    )
    employee = client_with_role("employee")
    resp = employee.get("/documents/sop_assistant/facts", params={"title": "WFH"})
    assert resp.status_code == 200
    assert resp.json()["facts"] == [{"policy": "holiday_cap", "value": "12 days"}]


def test_admin_delete_is_audited(client_with_role, monkeypatch):
    calls = {}
    monkeypatch.setattr(documents_routes, "delete_document", lambda title: True)
    monkeypatch.setattr(
        documents_routes, "record_admin_action", lambda **kwargs: calls.update(kwargs)
    )
    admin = client_with_role("admin")
    resp = admin.post(
        "/documents/sop_assistant/delete",
        data={"title": "Secret Policy"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert calls["action"] == "document.delete"
    assert calls["target"] == "Secret Policy"
    assert calls["user_role"] == "admin"


def test_upload_rejects_disguised_executable_and_nul_markdown(logged_in_client, fake_run_store):
    for fname, payload in (
        ("malware.pdf", b"MZ\x90\x00binary"),
        ("elf.docx", b"\x7fELF\x02\x01\x01\x00binary"),
        ("poison.md", b"# Policy\x00binary"),
    ):
        resp = logged_in_client.post(
            "/documents/sop_assistant/upload",
            files={"files": (fname, io.BytesIO(payload), "application/octet-stream")},
            follow_redirects=False,
        )
        assert resp.status_code == 303

    page = logged_in_client.get("/documents/sop_assistant")
    assert "No files staged yet" in page.text


def test_documents_page_displays_quarantine_and_rejected_upload_alerts(logged_in_client, fake_run_store, monkeypatch):
    bad_upload = logged_in_client.post(
        "/documents/sop_assistant/upload",
        files={"files": ("payload.md", io.BytesIO(b"# Bad\x00bytes"), "text/markdown")},
        follow_redirects=False,
    )
    assert bad_upload.status_code == 303
    assert "rejected=payload.md" in bad_upload.headers["location"]

    page = logged_in_client.get(bad_upload.headers["location"])
    assert "Rejected unsafe or invalid upload(s): payload.md" in page.text

    monkeypatch.setattr(
        documents_routes,
        "get_latest_run",
        lambda _aid: {"status": "failed", "doc_count": 0, "error_message": "Evil Doc: quarantined due to suspected indirect prompt injection"},
    )
    q_page = logged_in_client.get("/documents/sop_assistant")
    assert "Security Quarantine" in q_page.text
