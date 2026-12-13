-- VeriPolicy AI (Intent-Driven RAG) - core schema

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sop_documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title           TEXT NOT NULL,
    category        TEXT,
    sub_category    TEXT,
    version         TEXT NOT NULL,          -- Document version string, e.g. "1.0"
    status          TEXT NOT NULL,          -- must be 'Published' to be servable
    is_active       TEXT NOT NULL,          -- must be 'Active' to be servable
    allowed_roles   TEXT[] NOT NULL DEFAULT ARRAY['admin', 'manager', 'employee', 'intern'],
    created_by      TEXT,
    created_date    TEXT,
    updated_by      TEXT,
    updated_date    TEXT,
    source_ref      TEXT,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Idempotent migration for existing Phase 1-3 databases
ALTER TABLE sop_documents
    ADD COLUMN IF NOT EXISTS allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['admin', 'manager', 'employee', 'intern'];

CREATE UNIQUE INDEX IF NOT EXISTS idx_sop_documents_title_version
    ON sop_documents (title, version);

CREATE INDEX IF NOT EXISTS idx_sop_documents_servable
    ON sop_documents (status, is_active);

CREATE INDEX IF NOT EXISTS idx_sop_documents_allowed_roles
    ON sop_documents USING GIN (allowed_roles);

-- Servability domains: guard against typos/invalid states that would silently
-- make documents unservable (or servable when they shouldn't be).
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_sop_documents_status'
    ) THEN
        ALTER TABLE sop_documents
            ADD CONSTRAINT chk_sop_documents_status
            CHECK (status IN ('Published', 'Draft', 'Archived'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_sop_documents_is_active'
    ) THEN
        ALTER TABLE sop_documents
            ADD CONSTRAINT chk_sop_documents_is_active
            CHECK (is_active IN ('Active', 'Inactive'));
    END IF;
END $$;


CREATE TABLE IF NOT EXISTS sop_chunks (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         UUID NOT NULL REFERENCES sop_documents(id) ON DELETE CASCADE,
    document_version    TEXT NOT NULL,
    chunk_index         INT NOT NULL,
    heading_path        TEXT,
    content             TEXT NOT NULL,

    category            TEXT,
    sub_category        TEXT,
    people              TEXT[],
    roles               TEXT[],
    fine_grained_topics TEXT[],

    embedding           vector(768),
    tsv                 tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX IF NOT EXISTS idx_sop_chunks_document_id ON sop_chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_sop_chunks_tsv ON sop_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_sop_chunks_people ON sop_chunks USING GIN (people);
CREATE INDEX IF NOT EXISTS idx_sop_chunks_roles ON sop_chunks USING GIN (roles);
CREATE INDEX IF NOT EXISTS idx_sop_chunks_topics ON sop_chunks USING GIN (fine_grained_topics);
CREATE INDEX IF NOT EXISTS idx_sop_chunks_embedding
    ON sop_chunks USING hnsw (embedding vector_cosine_ops);


CREATE TABLE IF NOT EXISTS sop_facts (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         UUID NOT NULL REFERENCES sop_documents(id) ON DELETE CASCADE,
    document_version    TEXT NOT NULL,
    chunk_id            UUID REFERENCES sop_chunks(id) ON DELETE CASCADE,
    policy              TEXT NOT NULL,
    value               TEXT NOT NULL,
    condition           TEXT,
    source_heading      TEXT
);

CREATE INDEX IF NOT EXISTS idx_sop_facts_document_id ON sop_facts (document_id);
CREATE INDEX IF NOT EXISTS idx_sop_facts_policy ON sop_facts (policy);
