"""
The ingestion pipeline - processes every supported SOP/policy file
(.txt, .md, .markdown, .pdf, .docx) in a directory through:
  load -> version check -> structure check -> chunk -> tag entities
  -> extract structured facts (configurable) -> batch embed -> atomic upsert.
"""
import logging

from app.config.engine_config import get_engine_config
from app.ingestion.embeddings.embedder import embed_chunks
from app.ingestion.loaders.factory import MultiFormatLoader
from app.ingestion.processors.chunker import chunk_sop
from app.ingestion.processors.entity_tagger import tag_entities_for_chunks
from app.ingestion.processors.fact_extractor import extract_facts_for_chunks
from app.ingestion.processors.structure_validator import assess_structure_quality
from app.observability.metrics import record_guardrail_block
from app.repositories.document_repository import (
    ChunkRecord,
    FactRecord,
    get_document_version,
    upsert_document,
)
from app.security.prompt_firewall import (
    detect_indirect_injection,
    scan_document_chunks,
)

logger = logging.getLogger(__name__)


def _record_quarantine(
    summary: dict,
    *,
    title: str,
    version: str,
    rule: str,
    verbose: bool,
) -> None:
    """Records telemetry and audit errors when a document is quarantined."""
    summary["flagged_injection"] += 1
    record_guardrail_block(stage="ingestion_quarantine", rule=rule)
    logger.warning(
        "Quarantined document '%s' (v%s) due to indirect prompt injection rule=%s",
        title,
        version,
        rule,
    )
    summary["errors"].append(
        f"{title}: quarantined due to suspected indirect prompt injection ({rule})"
    )
    if verbose:
        print(f"QUARANTINED (indirect injection={rule}): {title}")


def ingest_directory(source_dir: str, verbose: bool = True) -> dict:
    """Processes every supported file in source_dir and returns a summary dict."""
    loader = MultiFormatLoader()
    docs = loader.load_all(source_dir)
    config = get_engine_config()

    summary = {
        "inserted": 0, "updated": 0, "skipped_unchanged": 0,
        "flagged_structure": 0, "flagged_injection": 0,
        "facts_extracted": 0, "errors": [],
    }

    for doc in docs:
        title = doc.metadata.get("Title")
        incoming_version = doc.metadata.get("Version")

        if not title or not incoming_version:
            summary["errors"].append(f"{doc.source_ref}: missing Title or Version in metadata")
            continue

        try:
            existing_version = get_document_version(title)

            if existing_version == incoming_version:
                summary["skipped_unchanged"] += 1
                if verbose:
                    print(f"SKIP (unchanged, v{incoming_version}): {title}")
                continue

            if config.enable_indirect_injection_guard:
                poison_rule = detect_indirect_injection(doc.body)
                if poison_rule:
                    _record_quarantine(
                        summary,
                        title=title,
                        version=incoming_version,
                        rule=poison_rule,
                        verbose=verbose,
                    )
                    continue

            quality = assess_structure_quality(doc.body)
            if not quality.is_reliable:
                summary["flagged_structure"] += 1
                if verbose:
                    print(f"FLAGGED (structure quality, v{incoming_version}): {title}")
                    for w in quality.warnings:
                        print(f"    - {w}")
                continue

            chunks = chunk_sop(doc.body, doc_title=title)
            if not chunks:
                summary["errors"].append(f"{title}: produced 0 chunks")
                continue

            if config.enable_indirect_injection_guard:
                chunk_findings = scan_document_chunks(chunks)
                if chunk_findings:
                    _record_quarantine(
                        summary,
                        title=title,
                        version=incoming_version,
                        rule=chunk_findings[0][1],
                        verbose=verbose,
                    )
                    continue

            category = doc.metadata.get("Category")
            sub_category = doc.metadata.get("Sub Category")

            try:
                tags_by_index = tag_entities_for_chunks(
                    chunks, doc_title=title, category=category, sub_category=sub_category
                )
            except Exception as tag_exc:
                logger.warning("Entity tagging skipped for %s: %s", title, tag_exc)
                tags_by_index = {}

            embeddings_by_index = embed_chunks(chunks)

            fact_records: list[FactRecord] = []
            if config.enable_fact_extraction:
                try:
                    facts_by_index = extract_facts_for_chunks(chunks, doc_title=title)
                    for idx, extracted_list in facts_by_index.items():
                        for ef in extracted_list:
                            fact_records.append(
                                FactRecord(
                                    chunk_index=idx,
                                    policy=ef.policy,
                                    value=ef.value,
                                    condition=ef.condition,
                                    source_heading=ef.source_heading,
                                )
                            )
                except Exception as fact_exc:
                    # Fact extraction is a precision enhancement; log and proceed
                    # with chunk ingestion rather than dropping the whole document.
                    logger.warning("Fact extraction skipped for %s: %s", title, fact_exc)

            chunk_records = []
            for chunk in chunks:
                tags = tags_by_index.get(chunk.chunk_index)
                embedding = embeddings_by_index.get(chunk.chunk_index)
                chunk_records.append(
                    ChunkRecord(
                        chunk_index=chunk.chunk_index,
                        heading_path=chunk.heading_path,
                        content=chunk.content,
                        category=tags.category if tags else category,
                        sub_category=tags.sub_category if tags else sub_category,
                        people=tags.people if tags else [],
                        roles=tags.roles if tags else [],
                        fine_grained_topics=tags.fine_grained_topics if tags else [],
                        embedding=embedding,
                    )
                )

            metadata_with_source = {**doc.metadata, "source_ref": doc.source_ref}
            upsert_document(metadata_with_source, chunk_records, facts=fact_records)
            summary["facts_extracted"] += len(fact_records)

            if existing_version is None:
                summary["inserted"] += 1
                if verbose:
                    print(
                        f"INSERT (new, v{incoming_version}): {title} "
                        f"- {len(chunks)} chunks, {len(fact_records)} facts"
                    )
            else:
                summary["updated"] += 1
                if verbose:
                    print(
                        f"UPDATE (v{existing_version} -> v{incoming_version}): "
                        f"{title} - {len(chunks)} chunks, {len(fact_records)} facts"
                    )

        except Exception as e:
            summary["errors"].append(f"{title}: {e}")
            if verbose:
                print(f"ERROR: {title}: {e}")

    return summary
