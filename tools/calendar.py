"""Google Calendar tool(s) for the agent.

A single synchronous tool, `get_calendar_events`, that reads the student's
primary Google Calendar and returns events between now and `days_ahead` days
from now (both timed and all-day events).

All API access goes through `_fetch_events`, which centralizes auth (via
`get_credentials`) and error handling so a missing credentials file, an auth
failure, or an API error degrades gracefully into a structured (data, error)
result instead of an unhandled exception — the same pattern as canvas.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google.auth.exceptions import GoogleAuthError
from langchain_core.tools import tool
from pydantic import BaseModel

from tools.google_auth import get_credentials

# Calendar can return a lot; cap the page to keep responses bounded. A typical
# student's week fits comfortably under this.
_MAX_RESULTS = 250


class CalendarEvent(BaseModel):
    """One calendar event. No bare dicts.

    For timed events, start_time/end_time are ISO-8601 datetimes
    (e.g. 2026-06-05T14:00:00+10:00). For all-day events they are dates
    (e.g. 2026-06-06), with end_time being Google's exclusive end date.
    """

    title: str
    start_time: str
    end_time: str
    location: str | None = None


def _fetch_events(time_min: datetime, time_max: datetime) -> tuple[list[dict] | None, str | None]:
    """List events from the primary calendar between time_min and time_max.

    Returns (data, error). Exactly one is non-None:
      - on success: (list-of-event-objects, None)
      - on any failure: (None, human-readable-error-string)
    """
    try:
        creds = get_credentials()
    except FileNotFoundError as exc:
        return None, str(exc)
    except GoogleAuthError as exc:
        return None, f"Google authentication failed: {exc}"

    try:
        service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        # singleEvents=True expands recurring events into individual instances;
        # orderBy="startTime" then sorts them chronologically for us.
        response = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=time_min.isoformat(),
                timeMax=time_max.isoformat(),
                singleEvents=True,
                orderBy="startTime",
                maxResults=_MAX_RESULTS,
            )
            .execute()
        )
    except HttpError as exc:
        return None, f"Google Calendar API error: {exc}"
    except GoogleAuthError as exc:
        return None, f"Google authentication failed: {exc}"
    except OSError as exc:
        return None, f"Could not reach Google Calendar: {exc}"

    items = response.get("items", [])
    if not isinstance(items, list):
        return None, f"Unexpected Google Calendar response: {items!r}"
    return items, None


def _create_event(
    title: str, date: str, start_time: str, end_time: str
) -> tuple[dict | None, str | None]:
    """Insert a timed event on the primary calendar.

    Returns (data, error). Exactly one is non-None:
      - on success: (created-event-object, None)
      - on any failure: (None, human-readable-error-string)
    """
    # Combine the date + time strings into local-timezone-aware datetimes. We
    # attach the machine's local timezone so Google stores the wall-clock time
    # the student meant (e.g. 14:00 Sydney), not 14:00 UTC.
    try:
        local_tz = datetime.now().astimezone().tzinfo
        start_dt = datetime.fromisoformat(f"{date}T{start_time}").replace(tzinfo=local_tz)
        end_dt = datetime.fromisoformat(f"{date}T{end_time}").replace(tzinfo=local_tz)
    except ValueError:
        return None, (
            "Could not parse the date/time. Use date as YYYY-MM-DD and times as "
            "HH:MM (24-hour), e.g. date=2026-06-10, start_time=14:00."
        )
    if end_dt <= start_dt:
        return None, "The event's end time must be after its start time."

    try:
        creds = get_credentials()
    except FileNotFoundError as exc:
        return None, str(exc)
    except GoogleAuthError as exc:
        return None, f"Google authentication failed: {exc}"

    body: dict[str, Any] = {
        "summary": title,
        "start": {"dateTime": start_dt.isoformat()},
        "end": {"dateTime": end_dt.isoformat()},
    }

    try:
        service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        created = service.events().insert(calendarId="primary", body=body).execute()
    except HttpError as exc:
        # A 403 here usually means the cached token lacks the calendar.events
        # write scope — token.json must be deleted and re-consented.
        return None, f"Google Calendar API error: {exc}"
    except GoogleAuthError as exc:
        return None, f"Google authentication failed: {exc}"
    except OSError as exc:
        return None, f"Could not reach Google Calendar: {exc}"

    return created, None


@tool
def get_calendar_events(days_ahead: int = 7) -> dict:
    """Return the student's timed Google Calendar events for the next `days_ahead` days.

    Use this whenever the student asks about their schedule, calendar, upcoming
    meetings or classes, what they have on, when they're free/busy, or whether
    something conflicts with their existing commitments. Pass `days_ahead` to
    widen or narrow the window (defaults to 7 days).

    Both timed and all-day events are returned. Timed events have ISO-8601
    datetime start/end; all-day events have date-only start/end.

    Returns a dict with:
      - "events": a list of objects, each with title, start_time, end_time, and
        location (or null if the event has no location).
      - "error": an error message string if something went wrong, otherwise None.
    """
    now = datetime.now(timezone.utc)
    time_max = now + timedelta(days=days_ahead)

    items, error = _fetch_events(now, time_max)
    if error:
        return {"events": [], "error": error}
    if not items:
        return {"events": [], "error": None}

    events: list[CalendarEvent] = []
    for item in items:
        start = item.get("start", {})
        end = item.get("end", {})
        # Timed events carry "dateTime"; all-day events carry a "date" instead.
        # Accept either, falling back to the date for all-day events.
        start_time = start.get("dateTime") or start.get("date")
        end_time = end.get("dateTime") or end.get("date")
        if not start_time or not end_time:
            continue

        events.append(
            CalendarEvent(
                title=item.get("summary") or "Untitled event",
                start_time=start_time,
                end_time=end_time,
                location=item.get("location"),
            )
        )

    return {"events": [e.model_dump() for e in events], "error": None}


@tool
def create_calendar_event(
    title: str, date: str, start_time: str, end_time: str
) -> dict:
    """Create a timed event on the student's primary Google Calendar.

    IMPORTANT — CONFIRM FIRST: This tool WRITES to the student's calendar. Do NOT
    call it until you have stated exactly what you're about to create — phrased
    like "I'm about to create '<title>' on <date> from <start_time> to <end_time>,
    confirm?" — and the student has explicitly said yes. If they haven't confirmed
    yet, ask for confirmation instead of calling this tool.

    If user says today, use the current date.

    Use this when the student asks to add, schedule, book, or create an event,
    class, meeting, or reminder on their calendar.

    Args:
        title: the event title / summary, e.g. "Study group".
        date: the event date as YYYY-MM-DD, e.g. "2026-06-10" (Sydney time).
        start_time: start time as HH:MM (24-hour, local time), e.g. "14:00".
        end_time: end time as HH:MM (24-hour, local time), e.g. "15:00".

    Returns a dict with:
      - "event": the created event (title, start_time, end_time, link) on success,
        otherwise null.
      - "error": an error message string if something went wrong, otherwise None.
    """
    created, error = _create_event(title, date, start_time, end_time)
    if error:
        return {"event": None, "error": error}

    event = CalendarEvent(
        title=created.get("summary") or title,
        start_time=created.get("start", {}).get("dateTime", ""),
        end_time=created.get("end", {}).get("dateTime", ""),
        location=created.get("location"),
    )
    return {
        "event": {**event.model_dump(), "link": created.get("htmlLink")},
        "error": None,
    }
