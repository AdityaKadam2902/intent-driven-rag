"""
Plain-text SOP loader: reads .txt files with an optional leading
Key: Value metadata block followed by a blank line and body content.
"""
import os

from app.ingestion.loaders.base import BaseLoader, ParsedDocument
from app.ingestion.loaders.metadata_parser import extract_key_value_header


class TxtLoader(BaseLoader):
    def load(self, source: str) -> ParsedDocument:
        with open(source, "r", encoding="utf-8") as f:
            raw = f.read()
        return self._parse(raw, source_ref=source)

    def load_all(self, source_dir: str) -> list[ParsedDocument]:
        docs = []
        for filename in sorted(os.listdir(source_dir)):
            if filename.endswith(".txt"):
                path = os.path.join(source_dir, filename)
                docs.append(self.load(path))
        return docs

    @staticmethod
    def _parse(raw: str, source_ref: str) -> ParsedDocument:
        metadata, body = extract_key_value_header(raw)
        return ParsedDocument(metadata=metadata, body=body, source_ref=source_ref)
