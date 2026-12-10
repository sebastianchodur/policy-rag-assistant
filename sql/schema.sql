-- Tabuľka pre časti (chunky) smerníc a ich embeddingy
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS doc_chunks;

CREATE TABLE doc_chunks (
    id          SERIAL PRIMARY KEY,
    doc_id      TEXT NOT NULL,          -- napr. SM-04
    doc_title   TEXT NOT NULL,
    section     TEXT NOT NULL,          -- napr. §2 Limity schvaľovania
    content     TEXT NOT NULL,
    embedding   vector(384) NOT NULL    -- rozmer podľa embedding modelu
);

-- HNSW index podľa kosínusovej vzdialenosti. Pri desiatkach chunkov rag.py porovnáva všetky,
-- index sa uplatní až pri veľkej zbierke s ORDER BY embedding <=> ... LIMIT.
CREATE INDEX ON doc_chunks USING hnsw (embedding vector_cosine_ops);
