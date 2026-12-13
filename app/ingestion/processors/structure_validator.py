"""
Structure-quality validation - runs BEFORE chunking, not instead of it.

Detects when heading-shaped lines appear glued mid-block in plain-text
exports, or when substantial prose lacks any structural markers (blank
lines, bullets, numbering, Markdown headings, or tables).
"""
import re
from dataclasses import dataclass

BULLET_LINE = re.compile(r"^[\-\*]\s+.+", re.MULTILINE)
NUMBERED_ITEM = re.compile(r"^\d+\.\s+.+", re.MULTILINE)
MD_HEADING = re.compile(r"^#{1,4}\s+.+", re.MULTILINE)
MD_TABLE_ROW = re.compile(r"^\|.+\|\s*$", re.MULTILINE)

HEADING_SHAPED_LINE = re.compile(r"^[A-Z][A-Za-z0-9 /()\-]{2,60}$")


@dataclass
class StructureQualityReport:
    is_reliable: bool
    blank_line_ratio: float          # blank lines / total lines
    has_bullets_or_numbering: bool
    longest_block_word_count: int
    mid_block_heading_count: int     # headings found glued mid-block, not at a block's start
    warnings: list[str]


def _count_mid_block_headings(body: str) -> int:
    blocks = re.split(r"\n\s*\n", body.strip())
    count = 0
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        for line in lines[1:]:
            is_structured = (
                BULLET_LINE.match(line)
                or NUMBERED_ITEM.match(line)
                or MD_HEADING.match(line)
                or line.startswith("|")
            )
            if not is_structured and HEADING_SHAPED_LINE.match(line):
                count += 1
    return count


def assess_structure_quality(
    body: str,
    min_blank_line_ratio: float = 0.05,
    max_reasonable_block_words: int = 150,
    max_mid_block_headings: int = 0,
) -> StructureQualityReport:
    warnings = []

    lines = body.split("\n")
    total_lines = len(lines) or 1
    blank_lines = sum(1 for line in lines if line.strip() == "")
    blank_line_ratio = blank_lines / total_lines

    has_bullets = bool(BULLET_LINE.search(body))
    has_numbers = bool(NUMBERED_ITEM.search(body))
    has_md_structure = bool(MD_HEADING.search(body) or MD_TABLE_ROW.search(body))
    has_bullets_or_numbering = has_bullets or has_numbers or has_md_structure

    blocks = re.split(r"\n\s*\n", body.strip())
    word_counts: list[int] = []
    for b in blocks:
        if not b.strip():
            continue
        b_lines = [ln.strip() for ln in b.split("\n") if ln.strip()]
        if b_lines and all(ln.startswith("|") for ln in b_lines):
            continue
        word_counts.append(len(b.split()))
    longest_block_word_count = max(word_counts) if word_counts else 0

    mid_block_heading_count = _count_mid_block_headings(body)

    if mid_block_heading_count > max_mid_block_headings:
        warnings.append(
            f"Found {mid_block_heading_count} heading-shaped line(s) "
            f"appearing in the middle of a block instead of starting "
            f"their own block - this means a heading got glued onto "
            f"the end of the previous section with no blank line "
            f"before it. The chunker will likely swallow this heading "
            f"into the wrong section."
        )

    if blank_line_ratio < min_blank_line_ratio:
        warnings.append(
            f"Very few blank lines ({blank_line_ratio:.1%} of lines) - "
            f"headings and sections may be flattened together without "
            f"separation."
        )

    if not has_bullets_or_numbering and len(body.split()) > 100:
        warnings.append(
            "No bullet points, numbered items, or Markdown structure detected in a "
            "substantial document - list items may be flattened into "
            "run-on sentences, making it hard to tell where one item "
            "ends and the next begins."
        )

    if longest_block_word_count > max_reasonable_block_words:
        warnings.append(
            f"At least one block between blank lines is unusually long "
            f"({longest_block_word_count} words) - likely multiple "
            f"headings/sections got merged into a single block with no "
            f"separator between them."
        )

    is_reliable = len(warnings) == 0

    return StructureQualityReport(
        is_reliable=is_reliable,
        blank_line_ratio=blank_line_ratio,
        has_bullets_or_numbering=has_bullets_or_numbering,
        longest_block_word_count=longest_block_word_count,
        mid_block_heading_count=mid_block_heading_count,
        warnings=warnings,
    )
