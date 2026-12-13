import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.database.postgres import get_connection
from app.repositories.document_repository import (
    ChunkRecord,
    FactRecord,
    get_facts_for_document,
    upsert_document,
)
from app.retrieval.retrievers.fact_retriever import search_facts

TEST_TITLE = "TEST_FACTS_DOC"


def _cleanup():
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM sop_documents WHERE title = %s", (TEST_TITLE,))
    finally:
        conn.close()


def test_upsert_and_search_facts_round_trip_and_cascade_on_update():
    _cleanup()
    try:
        chunks = [
            ChunkRecord(
                chunk_index=0,
                heading_path="Approvals",
                content="WFH requires review by Team Lead and approval by Vikas Sir.",
                category="HR",
                sub_category="WFH",
                people=["Vikas Sir"],
                roles=["Team Lead"],
                fine_grained_topics=["approval"],
                embedding=[0.1] * 768,
            )
        ]
        facts_v1 = [
            FactRecord(
                chunk_index=0,
                policy="wfh_approver_rule",
                value="Team Lead AND Vikas Sir",
                condition="Both must approve before employee works from home",
                source_heading="Approvals",
            )
        ]
        upsert_document(
            {
                "Title": TEST_TITLE,
                "Category": "HR",
                "Sub Category": "WFH",
                "Version": "1.0",
                "Status": "Published",
                "Is Active": "Active",
            },
            chunks,
            facts=facts_v1,
        )

        stored = get_facts_for_document(TEST_TITLE)
        assert len(stored) == 1
        assert stored[0]["value"] == "Team Lead AND Vikas Sir"

        hits = search_facts("who approves WFH")
        matching = [h for h in hits if h.document_title == TEST_TITLE]
        assert len(matching) == 1
        assert matching[0].value == "Team Lead AND Vikas Sir"

        # Update to v2.0 with a new rule: v1 fact must cascade away
        facts_v2 = [
            FactRecord(
                chunk_index=0,
                policy="wfh_approver_rule",
                value="Department Head AND HR",
                condition="Updated approval chain",
                source_heading="Approvals",
            )
        ]
        upsert_document(
            {
                "Title": TEST_TITLE,
                "Category": "HR",
                "Sub Category": "WFH",
                "Version": "2.0",
                "Status": "Published",
                "Is Active": "Active",
            },
            chunks,
            facts=facts_v2,
        )
        stored_v2 = get_facts_for_document(TEST_TITLE)
        assert len(stored_v2) == 1
        assert stored_v2[0]["value"] == "Department Head AND HR"
        assert stored_v2[0]["document_version"] == "2.0"
    finally:
        _cleanup()
