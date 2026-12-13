"""
Markdown (.md / .markdown) loader supporting YAML frontmatter or
Key: Value headers with enterprise defaults.
"""
import os

from app.ingestion.loaders.base import BaseLoader, ParsedDocument
from app.ingestion.loaders.metadata_parser import (
    apply_default_metadata,
    extract_frontmatter_or_header,
)


class MarkdownLoader(BaseLoader):
    EXTENSIONS = (".md", ".markdown")

    def load(self, source: str) -> ParsedDocument:
        with open(source, "r", encoding="utf-8") as f:
            raw = f.read()
        return self._parse(raw, source_ref=source)

    def load_all(self, source_dir: str) -> list[ParsedDocument]:
        docs = []
        for filename in sorted(os.listdir(source_dir)):
            if filename.lower().endswith(self.EXTENSIONS):
                docs.append(self.load(os.path.join(source_dir, filename)))
        return docs

    @staticmethod
    def _parse(raw: str, source_ref: str) -> ParsedDocument:
        metadata, body = extract_frontmatter_or_header(raw)
        metadata = apply_default_metadata(metadata, body, source_ref)
        return ParsedDocument(metadata=metadata, body=body, source_ref=source_ref)
