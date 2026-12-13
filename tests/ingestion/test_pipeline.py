"""
Tests the pipeline orchestrator's logic (skip unchanged / insert new /
update changed / persist facts) using a REAL local Postgres but MOCKED
Gemini calls.
"""
import os
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.database.postgres import get_connection
from app.ingestion.pipeline import ingest_directory
from app.ingestion.processors.fact_extractor import ExtractedFact
from app.repositories.document_repository import get_document_version, get_facts_for_document

SAMPLE_TXT = """Title: TEST_PIPELINE_DOC
Category: HR
Sub Category: WFH
Version: 1.0
Status: Published
Is Active: Active

Purpose
This is a test document for pipeline integration testing.

Approval Process
Requests must be approved by the Team Lead.
"""

SAMPLE_TXT_V2 = SAMPLE_TXT.replace("Version: 1.0", "Version: 2.0").replace(
    "Requests must be approved by the Team Lead.",
    "Requests must be approved by the Team Lead and Vikas Sir.",
)


def _cleanup():
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM sop_documents WHERE title = 'TEST_PIPELINE_DOC'")
    finally:
        conn.close()


def _mock_gemini_calls(facts_by_index=None):
    from app.ingestion.processors.entity_tagger import EntityTags

    tag_patch = patch(
        "app.ingestion.pipeline.tag_entities_for_chunks",
        return_value={
            0: EntityTags(people=[], roles=[], fine_grained_topics=[], category="HR", sub_category="WFH"),
            1: EntityTags(people=["Vikas Sir"], roles=["Team Lead"], fine_grained_topics=["approval"], category="HR", sub_category="WFH"),
        },
    )
    embed_patch = patch(
        "app.ingestion.pipeline.embed_chunks",
        return_value={0: [0.1] * 768, 1: [0.2] * 768},
    )
    fact_patch = patch(
        "app.ingestion.pipeline.extract_facts_for_chunks",
        return_value=facts_by_index or {},
    )
    return tag_patch, embed_patch, fact_patch


def test_first_ingest_inserts_new_document():
    _cleanup()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "test.txt"), "w") as f:
                f.write(SAMPLE_TXT)

            tag_patch, embed_patch, fact_patch = _mock_gemini_calls(
                facts_by_index={
                    1: [
                        ExtractedFact(
                            policy="wfh_approver",
                            value="Team Lead",
                            condition="Initial approval",
                            source_heading="Approval Process",
                        )
                    ]
                }
            )
            with tag_patch, embed_patch, fact_patch:
                summary = ingest_directory(tmpdir, verbose=False)

            assert summary["inserted"] == 1
            assert summary["updated"] == 0
            assert summary["facts_extracted"] == 1
            assert summary["errors"] == []
            assert len(get_facts_for_document("TEST_PIPELINE_DOC")) == 1
    finally:
        _cleanup()


def test_second_ingest_of_same_version_is_skipped():
    _cleanup()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "test.txt"), "w") as f:
                f.write(SAMPLE_TXT)

            tag_patch, embed_patch, fact_patch = _mock_gemini_calls()
            with tag_patch, embed_patch, fact_patch:
                ingest_directory(tmpdir, verbose=False)
                with patch("app.ingestion.pipeline.tag_entities_for_chunks") as mock_tag:
                    summary = ingest_directory(tmpdir, verbose=False)
                    mock_tag.assert_not_called()

            assert summary["skipped_unchanged"] == 1
            assert summary["inserted"] == 0
    finally:
        _cleanup()


def test_flagged_structure_file_is_skipped_not_ingested():
    _cleanup()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            messy_txt = """Title: TEST_PIPELINE_DOC
Category: HR
Sub Category: WFH
Version: 1.0
Status: Published
Is Active: Active

Purpose
This is a test document. Entry Criteria Before testing begins many things must be checked and confirmed by the team including access and environment readiness across the board for every single release cycle without exception."""
            with open(os.path.join(tmpdir, "messy.txt"), "w") as f:
                f.write(messy_txt)

            tag_patch, embed_patch, fact_patch = _mock_gemini_calls()
            with tag_patch, embed_patch, fact_patch:
                summary = ingest_directory(tmpdir, verbose=False)

            assert summary["flagged_structure"] == 1
            assert summary["inserted"] == 0
            assert get_document_version("TEST_PIPELINE_DOC") is None
    finally:
        _cleanup()


def test_update_swaps_old_version_for_new_atomically():
    _cleanup()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.txt")

            with open(path, "w") as f:
                f.write(SAMPLE_TXT)
            tag_patch, embed_patch, fact_patch = _mock_gemini_calls()
            with tag_patch, embed_patch, fact_patch:
                ingest_directory(tmpdir, verbose=False)

            with open(path, "w") as f:
                f.write(SAMPLE_TXT_V2)
            with tag_patch, embed_patch, fact_patch:
                summary = ingest_directory(tmpdir, verbose=False)

            assert summary["updated"] == 1

            conn = get_connection()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT version FROM sop_documents WHERE title = 'TEST_PIPELINE_DOC'"
                )
                assert cur.fetchone()[0] == "2.0"

                cur.execute(
                    "SELECT content FROM sop_chunks c "
                    "JOIN sop_documents d ON d.id = c.document_id "
                    "WHERE d.title = 'TEST_PIPELINE_DOC' AND c.heading_path LIKE '%Approval%'"
                )
                content = cur.fetchone()[0]
                assert "Vikas Sir" in content
            conn.close()
    finally:
        _cleanup()
