import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.database.postgres import get_connection
from app.repositories.document_repository import (
    ChunkRecord,
    FactRecord,
    delete_document,
    get_facts_for_document,
    get_ingested_documents,
    is_document_visible,
    set_document_status,
    upsert_document,
)
from app.repositories.document_versions import get_all_document_versions
from app.retrieval.retrievers.fact_retriever import search_facts
from app.retrieval.retrievers.hybrid_retriever import hybrid_search

ADMIN_DOC = "TEST_ACL_ADMIN_ONLY"
PUBLIC_DOC = "TEST_ACL_ALL_STAFF"


def _cleanup():
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM sop_documents WHERE title IN (%s, %s)",
                    (ADMIN_DOC, PUBLIC_DOC),
                )
    finally:
        conn.close()


def test_acl_filters_chunks_facts_and_versions_by_user_role():
    _cleanup()
    try:
        vec = [0.2] * 768
        upsert_document(
            {
                "Title": ADMIN_DOC,
                "Category": "HR",
                "Sub Category": "Compensation",
                "Version": "1.0",
                "Status": "Published",
                "Is Active": "Active",
                "Allowed Roles": ["admin", "manager"],
            },
            [
                ChunkRecord(
                    0,
                    "Executive Bonus",
                    "Executive bonus guidelines and compensation caps.",
                    "HR",
                    "Compensation",
                    [],
                    ["Manager"],
                    ["approval"],
                    vec,
                )
            ],
            facts=[
                FactRecord(
                    chunk_index=0,
                    policy="executive_bonus_cap",
                    value="25 percent of base salary",
                    condition="Applies to executive leadership only",
                    source_heading="Executive Bonus",
                )
            ],
        )
        upsert_document(
            {
                "Title": PUBLIC_DOC,
                "Category": "HR",
                "Sub Category": "General",
                "Version": "1.0",
                "Status": "Published",
                "Is Active": "Active",
                "Allowed Roles": ["admin", "manager", "employee", "intern"],
            },
            [
                ChunkRecord(
                    0,
                    "Holiday Policy",
                    "Public holiday guidelines for all staff.",
                    "HR",
                    "General",
                    [],
                    ["Intern"],
                    ["eligibility"],
                    vec,
                )
            ],
            facts=[
                FactRecord(
                    chunk_index=0,
                    policy="public_holiday_eligibility",
                    value="All staff receive 12 public holidays",
                    condition=None,
                    source_heading="Holiday Policy",
                )
            ],
        )

        # Versions check
        intern_versions = get_all_document_versions(user_role="intern")
        admin_versions = get_all_document_versions(user_role="admin")
        assert ADMIN_DOC not in intern_versions
        assert PUBLIC_DOC in intern_versions
        assert ADMIN_DOC in admin_versions and PUBLIC_DOC in admin_versions

        # Hybrid search check
        with patch("app.retrieval.retrievers.hybrid_retriever.embed_query", return_value=vec):
            intern_chunks = hybrid_search("guidelines", limit=20, user_role="intern")
            admin_chunks = hybrid_search("guidelines", limit=20, user_role="admin")

        assert not any(c.document_title == ADMIN_DOC for c in intern_chunks)
        assert any(c.document_title == PUBLIC_DOC for c in intern_chunks)
        assert any(c.document_title == ADMIN_DOC for c in admin_chunks)

        # Structured fact search check
        intern_facts = search_facts("executive bonus cap", user_role="intern")
        admin_facts = search_facts("executive bonus cap", user_role="admin")
        assert not any(f.document_title == ADMIN_DOC for f in intern_facts)
        assert any(f.document_title == ADMIN_DOC for f in admin_facts)

        # Governance UI data path must enforce the same ACL as retrieval
        intern_docs = {d["title"] for d in get_ingested_documents(user_role="intern")}
        admin_docs = {d["title"] for d in get_ingested_documents(user_role="admin")}
        assert ADMIN_DOC not in intern_docs
        assert PUBLIC_DOC in intern_docs
        assert ADMIN_DOC in admin_docs and PUBLIC_DOC in admin_docs

        assert is_document_visible(ADMIN_DOC, "intern") is False
        assert is_document_visible(ADMIN_DOC, "admin") is True
        assert get_facts_for_document(ADMIN_DOC, user_role="intern") == []
        assert get_facts_for_document(ADMIN_DOC, user_role="admin")

        # Lifecycle toggle + delete check
        assert set_document_status(PUBLIC_DOC, "Published", "Inactive") is True
        assert PUBLIC_DOC not in get_all_document_versions(user_role="intern")
        assert delete_document(ADMIN_DOC) is True
        assert ADMIN_DOC not in get_all_document_versions(user_role="admin")
    finally:
        _cleanup()
