"""Memory tools for the agent.

These wrap the Supabase memory layer so the model can persist and retrieve
context across turns and sessions. Like the Canvas tools, they degrade
gracefully: a Supabase/OpenAI failure returns an error string instead of
raising and crashing the agent loop.
"""

from __future__ import annotations

from langchain_core.tools import tool

from memory.supabase import recall_memories, save_fact, save_memory


@tool
def remember_fact(key: str, value: str) -> str:
    """Store a durable fact the student tells you about themselves.

    Use this whenever the student states something worth remembering for later:
    a deadline ("my exam is on July 15"), a goal ("I want a Distinction"), a
    preference, or any personal detail. `key` is a short slug like
    "final_exam_date" or "grade_goal"; `value` is the human-readable detail.

    Re-using a key overwrites the previous value.
    """
    try:
        # 1. Structured store: exact lookup by key, always overwrites.
        save_fact(key, value)
        # 2. Semantic store: phrase it naturally so recall_context can find it
        #    later via similarity search (otherwise conversation_memory stays empty).
        save_memory(f"{key.replace('_', ' ')}: {value}")
    except Exception as exc:  # noqa: BLE001 - surface any failure to the model
        return f"Could not save that fact: {exc}"
    return f"Saved: {key} = {value}"


@tool
def recall_context(query: str) -> dict:
    """Retrieve relevant remembered context before answering the student.

    Use this when a question might depend on something the student said earlier
    (their goals, deadlines, preferences, or past conversation) — e.g. before
    giving study advice or interpreting a vague question. Pass a short natural-
    language description of what you're looking for.

    Returns a dict with:
      - "memories": a list of {content, similarity, created_at}, most relevant first.
      - "error": an error message string if something went wrong, otherwise None.
    """
    try:
        matches = recall_memories(query, n=5)
    except Exception as exc:  # noqa: BLE001
        return {"memories": [], "error": f"Could not recall memories: {exc}"}
    return {"memories": [m.model_dump() for m in matches], "error": None}
