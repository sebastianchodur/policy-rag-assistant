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

-- HNSW index na rýchle vyhľadávanie podľa kosínusovej vzdialenosti
CREATE INDEX ON doc_chunks USING hnsw (embedding vector_cosine_ops);
