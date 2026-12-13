"""
Microsoft Word (.docx) document loader built on python-docx.

Preserves document reading order across paragraphs and tables:
  - Heading styles (Heading 1..3) are emitted as Markdown `#` headings
  - Tables are emitted as Markdown pipe tables so rule tables stay intact
  - Core properties (title, author) and optional Key: Value headers
    are extracted into ParsedDocument.metadata
"""
import os

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.loaders.base import BaseLoader, ParsedDocument
from app.ingestion.loaders.metadata_parser import (
    apply_default_metadata,
    extract_key_value_header,
)


def _iter_block_items(doc: DocxDocument):
    """Yields Paragraph and Table objects in exact document body order."""
    parent_elm = doc.element.body
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _format_table_markdown(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    header = "| " + " | ".join(rows[0]) + " |"
    separator = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([header, separator, *body])


class DocxLoader(BaseLoader):
    def load(self, source: str) -> ParsedDocument:
        doc = DocxDocument(source)
        blocks: list[str] = []

        for item in _iter_block_items(doc):
            if isinstance(item, Paragraph):
                text = item.text.strip()
                if not text:
                    continue
                style_name = (item.style.name or "") if item.style else ""
                if style_name.startswith("Heading "):
                    try:
                        level = max(1, min(4, int(style_name.split()[-1])))
                    except ValueError:
                        level = 2
                    blocks.append(f"{'#' * level} {text}")
                else:
                    blocks.append(text)
            elif isinstance(item, Table):
                table_md = _format_table_markdown(item)
                if table_md:
                    blocks.append(table_md)

        raw_text = "\n\n".join(blocks)
        metadata, body = extract_key_value_header(raw_text)

        props = doc.core_properties
        if not metadata.get("Title") and props.title:
            metadata["Title"] = props.title.strip()
        if not metadata.get("Created By") and props.author:
            metadata["Created By"] = props.author.strip()

        metadata = apply_default_metadata(metadata, body, source)
        return ParsedDocument(metadata=metadata, body=body, source_ref=source)

    def load_all(self, source_dir: str) -> list[ParsedDocument]:
        docs = []
        for filename in sorted(os.listdir(source_dir)):
            if filename.lower().endswith(".docx"):
                docs.append(self.load(os.path.join(source_dir, filename)))
        return docs
