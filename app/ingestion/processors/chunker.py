"""
Splits a parsed SOP/policy body into rule-safe chunks.

Core invariants:
  - Never split a heading's bullet list away from its lead-in sentence.
  - Never split a numbered FAQ item's question away from its answer.
  - Preserve Markdown ATX heading hierarchies (`# H1 > ## H2`) and
    Markdown pipe tables (`| ... |`).
  - Cap oversized prose chunks cleanly at `max_chunk_chars` with
    sentence/line overlap without altering normal rule-unit chunks.
"""
import re
from dataclasses import dataclass

from app.config.engine_config import get_engine_config


@dataclass
class Chunk:
    heading_path: str      # e.g. "Test Planning > Test Plan Preparation"
    content: str
    chunk_index: int = 0


HEADING_LINE = re.compile(r"^[A-Z][A-Za-z0-9 /()\-]{2,60}$")
MD_HEADING_LINE = re.compile(r"^(#{1,4})\s+(.+)$")
NUMBERED_ITEM = re.compile(r"^\d+\.\s+.+")
BULLET_LINE = re.compile(r"^[\-\*]\s+.+")
LEADIN_SENTENCE = re.compile(r".+:\s*$")


def _is_heading(line: str, next_line: str) -> bool:
    """A plain-text line is treated as a heading if it's short,
    title-cased-ish, has no ending punctuation, and is NOT a bullet or
    numbered item."""
    line = line.strip()
    if not line or BULLET_LINE.match(line) or NUMBERED_ITEM.match(line) or MD_HEADING_LINE.match(line):
        return False
    if line.startswith("|"):
        return False
    if line.endswith((".", ",", ":", "?")):
        return False
    if len(line.split()) > 8:
        return False
    return bool(HEADING_LINE.match(line))


def _split_into_blocks(body: str) -> list[str]:
    """Split on blank lines into raw blocks first."""
    raw_blocks = re.split(r"\n\s*\n", body.strip())
    return [b.strip() for b in raw_blocks if b.strip()]


def chunk_document(body: str, doc_title: str = "") -> list[Chunk]:
    blocks = _split_into_blocks(body)
    chunks: list[Chunk] = []
    pending_parent: str | None = None
    md_stack: list[tuple[int, str]] = []

    i = 0
    while i < len(blocks):
        block = blocks[i]
        lines = block.split("\n")
        first_line = lines[0].strip()

        # Markdown ATX heading (# / ## / ### / ####)
        md_match = MD_HEADING_LINE.match(first_line)
        if md_match:
            level = len(md_match.group(1))
            heading_text = md_match.group(2).strip()
            while md_stack and md_stack[-1][0] >= level:
                md_stack.pop()
            md_stack.append((level, heading_text))
            path = " > ".join(h for _, h in md_stack)
            pending_parent = path
            rest = "\n".join(lines[1:]).strip()
            if rest:
                chunks.append(Chunk(heading_path=path, content=f"{heading_text}\n{rest}"))
            i += 1
            continue

        # Case 1: a lone plain-text heading line on its own - candidate parent
        if len(lines) == 1 and _is_heading(first_line, ""):
            pending_parent = first_line
            md_stack.clear()
            i += 1
            continue

        # Case 2: plain-text heading + its own content in the same block
        if _is_heading(first_line, lines[1] if len(lines) > 1 else ""):
            heading = first_line
            rest = "\n".join(lines[1:]).strip()
            if pending_parent:
                path = f"{pending_parent} > {heading}"
                pending_parent = None
            else:
                path = heading
            if rest:
                chunks.append(Chunk(heading_path=path, content=f"{heading}\n{rest}"))
            i += 1
            continue

        # Case 3: numbered FAQ items - keep parent label across the run
        if NUMBERED_ITEM.match(first_line):
            path = pending_parent or doc_title
            chunks.append(Chunk(heading_path=path, content=block))
            i += 1
            continue

        # Case 4: bare paragraph / table / bullet block
        path = pending_parent or doc_title
        chunks.append(Chunk(heading_path=path, content=block))
        if not md_stack:
            pending_parent = None
        i += 1

    for idx, c in enumerate(chunks):
        c.chunk_index = idx

    return chunks


def _merge_orphan_leadins(chunks: list[Chunk]) -> list[Chunk]:
    """Safety net: if a chunk's content ends with a lead-in sentence like
    '...containing:' and has no bullets after it, merge it forward into
    the next chunk."""
    merged: list[Chunk] = []
    i = 0
    while i < len(chunks):
        c = chunks[i]
        last_line = c.content.strip().split("\n")[-1]
        if LEADIN_SENTENCE.match(last_line) and i + 1 < len(chunks):
            nxt = chunks[i + 1]
            combined = Chunk(
                heading_path=c.heading_path,
                content=c.content + "\n" + nxt.content,
            )
            merged.append(combined)
            i += 2
            continue
        merged.append(c)
        i += 1
    for idx, c in enumerate(merged):
        c.chunk_index = idx
    return merged


def _split_oversized_chunks(
    chunks: list[Chunk], max_chars: int, overlap_chars: int
) -> list[Chunk]:
    """Splits any chunk exceeding `max_chars` at line/sentence boundaries
    while preserving heading_path and small overlap. Leaves normal
    rule-unit chunks untouched."""
    if max_chars <= 0:
        return chunks

    bounded: list[Chunk] = []
    for c in chunks:
        if len(c.content) <= max_chars:
            bounded.append(c)
            continue

        text = c.content
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                # Prefer splitting on newline or sentence boundary
                split_at = max(
                    text.rfind("\n", start, end),
                    text.rfind(". ", start, end),
                )
                if split_at > start + (max_chars // 3):
                    end = split_at + 1
            piece = text[start:end].strip()
            if piece:
                bounded.append(Chunk(heading_path=c.heading_path, content=piece))
            if end >= len(text):
                break
            start = max(end - overlap_chars, start + 1)

    for idx, c in enumerate(bounded):
        c.chunk_index = idx
    return bounded


def chunk_sop(
    body: str,
    doc_title: str = "",
    max_chunk_chars: int | None = None,
    chunk_overlap_chars: int | None = None,
) -> list[Chunk]:
    """Public entry point: parsed SOP body in, rule-safe chunks out."""
    config = get_engine_config()
    max_chars = config.max_chunk_chars if max_chunk_chars is None else max_chunk_chars
    overlap = config.chunk_overlap_chars if chunk_overlap_chars is None else chunk_overlap_chars

    chunks = chunk_document(body, doc_title)
    chunks = _merge_orphan_leadins(chunks)
    chunks = _split_oversized_chunks(chunks, max_chars=max_chars, overlap_chars=overlap)
    return chunks
