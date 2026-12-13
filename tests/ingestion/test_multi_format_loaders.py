import os
import tempfile

from docx import Document as DocxDocument
from pypdf import PdfWriter

from app.ingestion.loaders.docx_loader import DocxLoader
from app.ingestion.loaders.factory import MultiFormatLoader
from app.ingestion.loaders.markdown_loader import MarkdownLoader
from app.ingestion.loaders.pdf_loader import PdfLoader
from app.ingestion.processors.chunker import chunk_sop
from app.ingestion.processors.structure_validator import assess_structure_quality


def test_markdown_loader_parses_frontmatter_and_headings_chunk_cleanly():
    md_text = """---
Title: Remote Expense Policy
Category: Finance
Version: 2.1
---

# Expense Policy

## Travel Reimbursement
Employees must submit receipts within 7 days.

### Approval Matrix
| Role | Limit | Approver |
| --- | --- | --- |
| Employee | $500 | Team Lead and Finance |
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "expense.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(md_text)

        doc = MarkdownLoader().load(path)
        assert doc.metadata["Title"] == "Remote Expense Policy"
        assert doc.metadata["Version"] == "2.1"
        assert doc.metadata["Status"] == "Published"

        report = assess_structure_quality(doc.body)
        assert report.is_reliable is True

        chunks = chunk_sop(doc.body, doc_title=doc.metadata["Title"])
        assert len(chunks) == 2
        assert chunks[0].heading_path == "Expense Policy > Travel Reimbursement"
        assert chunks[1].heading_path == "Expense Policy > Travel Reimbursement > Approval Matrix"
        assert "| Employee | $500 | Team Lead and Finance |" in chunks[1].content


def test_docx_loader_extracts_headings_paragraphs_and_tables():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "onboarding_sop.docx")
        doc = DocxDocument()
        doc.core_properties.title = "Onboarding SOP"
        doc.add_heading("Access Setup", level=1)
        doc.add_paragraph("IT provisions accounts on Day 1.")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "System"
        table.cell(0, 1).text = "Owner"
        table.cell(1, 0).text = "GitHub"
        table.cell(1, 1).text = "Tech Lead"
        doc.save(path)

        parsed = DocxLoader().load(path)
        assert parsed.metadata["Title"] == "Onboarding SOP"
        assert parsed.metadata["Version"].startswith("auto-")
        assert "# Access Setup" in parsed.body
        assert "| System | Owner |" in parsed.body
        assert "| GitHub | Tech Lead |" in parsed.body


def test_pdf_loader_reads_metadata_and_defaults():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "security_handbook.pdf")
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.add_metadata({"/Title": "Security Handbook", "/Author": "SecOps"})
        with open(path, "wb") as f:
            writer.write(f)

        parsed = PdfLoader().load(path)
        assert parsed.metadata["Title"] == "Security Handbook"
        assert parsed.metadata["Created By"] == "SecOps"
        assert parsed.metadata["Status"] == "Published"
        assert parsed.metadata["Is Active"] == "Active"


def test_multi_format_loader_dispatches_all_supported_types():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "a.txt"), "w", encoding="utf-8") as f:
            f.write("Title: Doc A\nVersion: 1.0\n\nBody A")
        with open(os.path.join(tmpdir, "b.md"), "w", encoding="utf-8") as f:
            f.write("# Heading B\n\nBody B")
        docx = DocxDocument()
        docx.add_paragraph("Body C")
        docx.save(os.path.join(tmpdir, "c.docx"))

        docs = MultiFormatLoader().load_all(tmpdir)
        assert len(docs) == 3
        titles = [d.metadata["Title"] for d in docs]
        assert "Doc A" in titles
        assert "B" in titles
        assert "C" in titles


def test_chunker_splits_oversized_block_with_overlap():
    long_text = "Purpose\n" + ("Policy clause sentence one. " * 120)
    chunks = chunk_sop(long_text, doc_title="Long Doc", max_chunk_chars=500, chunk_overlap_chars=50)
    assert len(chunks) > 3
    assert all(len(c.content) <= 500 for c in chunks)
    assert all(c.heading_path == "Purpose" for c in chunks)
