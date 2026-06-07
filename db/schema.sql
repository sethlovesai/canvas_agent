-- Supabase schema for the agent's memory layer.
-- Run this in the Supabase dashboard: SQL Editor > New query > paste > Run.
-- Safe to re-run (uses IF NOT EXISTS / OR REPLACE).

-- 1. Enable pgvector (provides the `vector` type and distance operators).
create extension if not exists vector;

-- 2. Structured key/value facts about the student.
create table if not exists user_facts (
    id         uuid primary key default gen_random_uuid(),
    key        text unique not null,
    value      text not null,
    updated_at timestamptz not null default now()
);

-- 3. Free-text conversation memories with embeddings for semantic recall.
--    text-embedding-3-small produces 1536-dimensional vectors.
create table if not exists conversation_memory (
    id         uuid primary key default gen_random_uuid(),
    content    text not null,
    embedding  vector(1536),
    created_at timestamptz not null default now()
);

-- NOTE: intentionally NO ivfflat index here.
-- An ivfflat index built on an empty table has no centroids, and with the
-- default single-probe search it returns ZERO rows even when matches exist.
-- At small scale, exact (sequential) cosine search is correct and fast, so we
-- skip the index entirely. Add it back ONLY once this table has hundreds+ of
-- rows, and REINDEX (or recreate) it AFTER the data exists, e.g.:
--
--   create index conversation_memory_embedding_idx
--       on conversation_memory using ivfflat (embedding vector_cosine_ops)
--       with (lists = 100);
--   -- then bump probes per-session: set ivfflat.probes = 10;

-- 4. Cosine-similarity search. Returns the closest `match_count` memories,
--    with similarity in [0,1] (1 = identical). `<=>` is cosine distance.
create or replace function match_memories(
    query_embedding vector(1536),
    match_count int
)
returns table (
    id         uuid,
    content    text,
    created_at timestamptz,
    similarity float
)
language sql stable
as $$
    select
        cm.id,
        cm.content,
        cm.created_at,
        1 - (cm.embedding <=> query_embedding) as similarity
    from conversation_memory cm
    where cm.embedding is not null
    order by cm.embedding <=> query_embedding
    limit match_count;
$$;
