"""Gmail read tool(s) for the agent.

A single synchronous tool, `search_gmail`, that searches the student's Gmail
using a Gmail query string and returns the top matching messages.

All API access goes through `_fetch_emails`, which centralizes auth (via
`get_credentials`) and error handling so a missing credentials file, an auth
failure, or an API error degrades gracefully into a structured (data, error)
result instead of an unhandled exception — the same pattern as canvas.py and
calendar.py.
"""

from __future__ import annotations

from typing import Any

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google.auth.exceptions import GoogleAuthError
from langchain_core.tools import tool
from pydantic import BaseModel

from tools.google_auth import get_credentials

# Keep responses bounded — the agent only needs a handful of hits to answer.
_MAX_RESULTS = 10
# Headers we pull off each message; metadata format avoids fetching bodies.
_HEADERS = ["From", "Subject", "Date"]


class EmailMessage(BaseModel):
    """One matching email message. No bare dicts."""

    sender: str
    subject: str
    date: str
    snippet: str


def _header(headers: list[dict[str, Any]], name: str) -> str:
    """Pull a header value by (case-insensitive) name, or '' if absent."""
    for header in headers:
        if header.get("name", "").lower() == name.lower():
            return header.get("value", "")
    return ""


def _fetch_emails(query: str) -> tuple[list[dict] | None, str | None]:
    """Search Gmail for `query` and return the matching messages' metadata.

    Returns (data, error). Exactly one is non-None:
      - on success: (list-of-message-objects, None)
      - on any failure: (None, human-readable-error-string)
    """
    try:
        creds = get_credentials()
    except FileNotFoundError as exc:
        return None, str(exc)
    except GoogleAuthError as exc:
        return None, f"Google authentication failed: {exc}"

    try:
        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        # First list matching message IDs; the list endpoint returns only IDs.
        listing = (
            service.users()
            .messages()
            .list(userId="me", q=query, maxResults=_MAX_RESULTS)
            .execute()
        )

        messages: list[dict] = []
        for ref in listing.get("messages", []):
            message_id = ref.get("id")
            if not message_id:
                continue
            # format="metadata" returns the snippet + requested headers only,
            # so we never download full message bodies.
            messages.append(
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=message_id,
                    format="metadata",
                    metadataHeaders=_HEADERS,
                )
                .execute()
            )
    except HttpError as exc:
        return None, f"Gmail API error: {exc}"
    except GoogleAuthError as exc:
        return None, f"Google authentication failed: {exc}"
    except OSError as exc:
        return None, f"Could not reach Gmail: {exc}"

    return messages, None


@tool
def search_gmail(query: str) -> dict:
    """Search the student's Gmail and return up to 10 matching messages.

    Use this whenever the student asks about their email, messages, or inbox —
    for example emails from a lecturer or tutor, messages about a course or
    assignment, anything from a particular sender, or any communication they've
    received. `query` accepts Gmail's standard search syntax (e.g.
    "from:lecturer@uni.edu", "subject:assignment", "is:unread newer_than:7d").

    Returns a dict with:
      - "emails": a list of objects, each with sender, subject, date, and snippet
        (a short preview of the message).
      - "error": an error message string if something went wrong, otherwise None.
    """
    messages, error = _fetch_emails(query)
    if error:
        return {"emails": [], "error": error}
    if not messages:
        return {"emails": [], "error": None}

    emails: list[EmailMessage] = []
    for message in messages:
        headers = message.get("payload", {}).get("headers", [])
        emails.append(
            EmailMessage(
                sender=_header(headers, "From"),
                subject=_header(headers, "Subject"),
                date=_header(headers, "Date"),
                snippet=message.get("snippet", ""),
            )
        )

    return {"emails": [e.model_dump() for e in emails], "error": None}
