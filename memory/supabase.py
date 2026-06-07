"""Supabase-backed memory layer (synchronous).

Two stores:
  - user_facts:         structured key/value facts (upsert by key).
  - conversation_memory: free-text memories embedded with OpenAI for semantic recall.

Clients are created lazily and cached, so importing this module never touches the
network or requires env vars — that only happens on first actual call.
"""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache

from openai import OpenAI
from pydantic import BaseModel
from supabase import Client, create_client

import os

_EMBEDDING_MODEL = "text-embedding-3-small"
_EMBEDDING_DIM = 1536  # must match vector(1536) in db/schema.sql


class MemoryMatch(BaseModel):
    """One semantically-recalled memory."""

    content: str
    similarity: float
    created_at: str | None = None


@lru_cache(maxsize=1)
def _supabase() -> Client:
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set in .env")
    return create_client(url, key)


@lru_cache(maxsize=1)
def _openai() -> OpenAI:
    # Reads OPENAI_API_KEY from the environment.
    return OpenAI()


def _embed(text: str) -> list[float]:
    """Embed a single string into a 1536-dim vector."""
    response = _openai().embeddings.create(model=_EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def save_fact(key: str, value: str) -> None:
    """Upsert a structured fact. Re-saving the same key overwrites its value."""
    _supabase().table("user_facts").upsert(
        {
            "key": key,
            "value": value,
            # updated_at default only fires on insert; set it so updates refresh too.
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        on_conflict="key",
    ).execute()


def get_fact(key: str) -> str | None:
    """Return the value for a key, or None if no such fact exists."""
    response = (
        _supabase()
        .table("user_facts")
        .select("value")
        .eq("key", key)
        .limit(1)
        .execute()
    )
    rows = response.data or []
    return rows[0]["value"] if rows else None


def save_memory(content: str) -> None:
    """Embed `content` and store it as a recallable conversation memory."""
    embedding = _embed(content)
    _supabase().table("conversation_memory").insert(
        {"content": content, "embedding": embedding}
    ).execute()


def recall_memories(query: str, n: int = 5) -> list[MemoryMatch]:
    """Return the `n` memories most semantically similar to `query`."""
    query_embedding = _embed(query)
    response = _supabase().rpc(
        "match_memories",
        {"query_embedding": query_embedding, "match_count": n},
    ).execute()
    rows = response.data or []
    return [
        MemoryMatch(
            content=row["content"],
            similarity=row.get("similarity", 0.0),
            created_at=row.get("created_at"),
        )
        for row in rows
    ]
