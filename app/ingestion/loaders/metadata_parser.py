"""
Shared metadata extraction helpers for document loaders (.txt, .md, .pdf, .docx).

Supports:
  1. Key: Value header blocks at the top of a file (original SOP format)
  2. YAML-style --- frontmatter --- blocks (for Markdown files)
  3. Sensible enterprise defaults (filename-derived Title, deterministic
     content-hash Version if none is explicitly supplied, Published/Active)
"""
import hashlib
import os
import re

METADATA_LINE = re.compile(r"^([A-Za-z][A-Za-z ]{1,30}):\s*(.+)$")


def extract_key_value_header(raw: str) -> tuple[dict, str]:
    """Splits an optional leading `Key: Value` metadata block from body text."""
    lines = raw.replace("\r\n", "\n").split("\n")
    metadata: dict = {}
    body_start_idx = 0

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "":
            if metadata:
                body_start_idx = i + 1
                break
            continue

        match = METADATA_LINE.match(stripped)
        if match:
            key, value = match.group(1).strip(), match.group(2).strip()
            metadata[key] = value
            body_start_idx = i + 1
        else:
            body_start_idx = i
            break

    body = "\n".join(lines[body_start_idx:]).strip()
    return metadata, body


def extract_frontmatter_or_header(raw: str) -> tuple[dict, str]:
    """Supports `---` YAML frontmatter first, falling back to Key: Value header."""
    normalized = raw.replace("\r\n", "\n").lstrip("\ufeff")
    if normalized.startswith("---\n"):
        end_idx = normalized.find("\n---", 4)
        if end_idx != -1:
            fm_block = normalized[4:end_idx]
            body = normalized[end_idx + 4 :].lstrip("\n").strip()
            metadata: dict = {}
            for line in fm_block.split("\n"):
                match = METADATA_LINE.match(line.strip())
                if match:
                    metadata[match.group(1).strip()] = match.group(2).strip()
            if metadata:
                return metadata, body
    return extract_key_value_header(normalized)


VALID_ROLES = ("admin", "manager", "employee", "intern")


def parse_allowed_roles(raw_value: str | list[str] | None) -> list[str]:
    """Parses a comma-separated or list role specification.

    - Omitted/empty input -> all standard enterprise roles (public document).
    - Explicit input containing any unknown role -> fail closed with a clear
      error instead of silently granting access to everyone (previous behavior).
    """
    if not raw_value:
        return list(VALID_ROLES)
    items = raw_value.split(",") if isinstance(raw_value, str) else list(raw_value)
    cleaned = [r.strip().lower() for r in items if r and r.strip()]
    if not cleaned:
        raise ValueError("Allowed Roles was provided but contained no usable values.")
    invalid = sorted({r for r in cleaned if r not in VALID_ROLES})
    if invalid:
        raise ValueError(
            "Invalid Allowed Roles value(s): "
            + ", ".join(invalid)
            + f". Valid roles are: {', '.join(VALID_ROLES)}."
        )
    return list(dict.fromkeys(cleaned))


def apply_default_metadata(metadata: dict, body: str, source_ref: str) -> dict:
    """Fills missing Title / Version / Status / Is Active for general
    enterprise documents (PDF, DOCX, Markdown) without an explicit header.
    Uses a deterministic content hash for Version when omitted so edits
    automatically trigger re-ingestion while unchanged re-runs skip."""
    enriched = dict(metadata)
    if not enriched.get("Title"):
        stem = os.path.splitext(os.path.basename(source_ref))[0]
        enriched["Title"] = stem.replace("_", " ").replace("-", " ").strip().title() or "Untitled Document"
    if not enriched.get("Version"):
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
        enriched["Version"] = f"auto-{digest}"
    enriched.setdefault("Status", "Published")
    enriched.setdefault("Is Active", "Active")
    enriched.setdefault("Category", "General")
    enriched["Allowed Roles"] = parse_allowed_roles(enriched.get("Allowed Roles"))
    return enriched
