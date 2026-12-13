"""
Unified multi-format document loader dispatching by file extension.

Supported formats: .txt, .md, .markdown, .pdf, .docx
"""
import os

from app.ingestion.loaders.base import BaseLoader, ParsedDocument
from app.ingestion.loaders.docx_loader import DocxLoader
from app.ingestion.loaders.markdown_loader import MarkdownLoader
from app.ingestion.loaders.pdf_loader import PdfLoader
from app.ingestion.loaders.txt_loader import TxtLoader

_LOADER_REGISTRY: dict[str, BaseLoader] = {
    ".txt": TxtLoader(),
    ".md": MarkdownLoader(),
    ".markdown": MarkdownLoader(),
    ".pdf": PdfLoader(),
    ".docx": DocxLoader(),
}

SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(_LOADER_REGISTRY.keys())


class MultiFormatLoader(BaseLoader):
    def load(self, source: str) -> ParsedDocument:
        ext = os.path.splitext(source)[1].lower()
        loader = _LOADER_REGISTRY.get(ext)
        if loader is None:
            raise ValueError(f"Unsupported document format: {ext or '<none>'}")
        return loader.load(source)

    def load_all(self, source_dir: str) -> list[ParsedDocument]:
        docs: list[ParsedDocument] = []
        for filename in sorted(os.listdir(source_dir)):
            ext = os.path.splitext(filename)[1].lower()
            if ext in _LOADER_REGISTRY:
                docs.append(self.load(os.path.join(source_dir, filename)))
        return docs
