-- Run against intent_rag. Owned by the web layer, not the RAG core.
CREATE TABLE IF NOT EXISTS chat_turns (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    assistant_id TEXT NOT NULL,
    turn_index INT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    confidence TEXT CHECK (confidence IN ('High', 'Medium', 'Low') OR confidence IS NULL),
    sources JSONB,
    intention TEXT,
    user_id TEXT,
    trace_id TEXT,
    latency_ms INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_chat_turns_session_assistant_turn UNIQUE (session_id, assistant_id, turn_index)
);

ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS user_id TEXT;
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS trace_id TEXT;
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS latency_ms INT;

CREATE INDEX IF NOT EXISTS idx_chat_turns_session_assistant
    ON chat_turns (session_id, assistant_id, turn_index);
