"""
PDF (.pdf) document loader built on pypdf.

Extracts text page by page, preserves blank-line paragraph structure,
and honors either leading Key: Value metadata on page 1 or PDF document
properties (title, author), filling enterprise defaults otherwise.
"""
import os
import re

from pypdf import PdfReader

from app.ingestion.loaders.base import BaseLoader, ParsedDocument
from app.ingestion.loaders.metadata_parser import (
    apply_default_metadata,
    extract_key_value_header,
)


def _clean_page_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class PdfLoader(BaseLoader):
    def load(self, source: str) -> ParsedDocument:
        reader = PdfReader(source)
        pages = [_clean_page_text(page.extract_text() or "") for page in reader.pages]
        raw_text = "\n\n".join(p for p in pages if p)

        metadata, body = extract_key_value_header(raw_text)
        pdf_meta = reader.metadata or {}
        if not metadata.get("Title") and getattr(pdf_meta, "title", None):
            metadata["Title"] = str(pdf_meta.title).strip()
        if not metadata.get("Created By") and getattr(pdf_meta, "author", None):
            metadata["Created By"] = str(pdf_meta.author).strip()

        metadata = apply_default_metadata(metadata, body, source)
        return ParsedDocument(metadata=metadata, body=body, source_ref=source)

    def load_all(self, source_dir: str) -> list[ParsedDocument]:
        docs = []
        for filename in sorted(os.listdir(source_dir)):
            if filename.lower().endswith(".pdf"):
                docs.append(self.load(os.path.join(source_dir, filename)))
        return docs
