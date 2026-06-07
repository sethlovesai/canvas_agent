"""Canvas LMS tool(s) for the agent.

Day 1: a single synchronous tool, `get_upcoming_assignments`, that reads the
student's courses and assignments from the Canvas REST API and returns the ones
due within the next 7 days.

All network access goes through `_canvas_get`, which centralizes auth and error
handling so a missing token, a bad URL, or an auth failure degrades gracefully
into a structured result instead of an unhandled exception.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from langchain_core.tools import tool
from pydantic import BaseModel

# Canvas marks the last page of paginated results via a Link header. We keep
# things simple on Day 1 and just request a large page size instead of walking
# pagination — fine for a typical student's active course/assignment counts.
_PER_PAGE = 100
_TIMEOUT_SECONDS = 20
_UPCOMING_WINDOW_DAYS = 7


class UpcomingAssignment(BaseModel):
    """One assignment due within the lookahead window. No bare dicts."""

    course_name: str
    assignment_name: str
    due_date: str  # ISO-8601 string as returned by Canvas (e.g. 2026-06-09T23:59:00Z)
    points_possible: float | None


class EnrolledCourse(BaseModel):
    """One course the student is actively enrolled in."""

    course_id: int
    course_name: str
    course_code: str | None
    term: str | None  # e.g. "Spring 2026"; None if Canvas didn't return term info


def _base_url() -> str | None:
    """Canvas base URL with any trailing slash stripped (or None if unset)."""
    raw = os.environ.get("CANVAS_BASE_URL", "").strip()
    return raw.rstrip("/") or None


def _canvas_get(path: str, params: dict[str, Any] | None = None) -> tuple[list[dict] | None, str | None]:
    """GET a Canvas API path.

    Returns (data, error). Exactly one is non-None:
      - on success: (list-of-objects, None)
      - on any failure: (None, human-readable-error-string)
    """
    base = _base_url()
    token = os.environ.get("CANVAS_API_TOKEN", "").strip()
    if not base:
        return None, "CANVAS_BASE_URL is not set. Add it to your .env file."
    if not token:
        return None, "CANVAS_API_TOKEN is not set. Add it to your .env file."

    url = f"{base}/api/v1{path}"
    headers = {"Authorization": f"Bearer {token}"}
    request_params = {"per_page": _PER_PAGE, **(params or {})}

    try:
        resp = requests.get(url, headers=headers, params=request_params, timeout=_TIMEOUT_SECONDS)
    except requests.exceptions.RequestException as exc:
        return None, f"Could not reach Canvas at {url}: {exc}"

    if resp.status_code in (401, 403):
        return None, "Canvas rejected the request (auth error). Check CANVAS_API_TOKEN."
    if resp.status_code == 404:
        return None, f"Canvas resource not found: {path}. Check CANVAS_BASE_URL."
    if not resp.ok:
        return None, f"Canvas returned HTTP {resp.status_code} for {path}."

    try:
        data = resp.json()
    except ValueError:
        return None, "Canvas returned a non-JSON response."

    if not isinstance(data, list):
        # Canvas error payloads come back as an object, not a list.
        return None, f"Unexpected Canvas response for {path}: {data!r}"
    return data, None


def _parse_due(due_at: str | None) -> datetime | None:
    """Parse a Canvas due_at timestamp into a timezone-aware datetime."""
    if not due_at:
        return None
    try:
        # Canvas returns ...Z; fromisoformat needs +00:00 on older Pythons.
        return datetime.fromisoformat(due_at.replace("Z", "+00:00"))
    except ValueError:
        return None


@tool
def get_upcoming_assignments() -> dict:
    """Return the student's Canvas assignments due within the next 7 days.

    Use this whenever the student asks what assignments, homework, or deadlines
    are coming up, or what is "due this week".

    Returns a dict with:
      - "assignments": a list of objects, each with course_name, assignment_name,
        due_date (ISO-8601), and points_possible.
      - "error": an error message string if something went wrong, otherwise None.
    """
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(days=_UPCOMING_WINDOW_DAYS)

    # Only active courses the student is enrolled in.
    courses, error = _canvas_get("/courses", {"enrollment_state": "active"})
    if error:
        return {"assignments": [], "error": error}
    if not courses:
        return {"assignments": [], "error": None}

    upcoming: list[UpcomingAssignment] = []
    for course in courses:
        course_id = course.get("id")
        course_name = course.get("name") or f"Course {course_id}"
        if course_id is None:
            continue

        assignments, error = _canvas_get(f"/courses/{course_id}/assignments")
        if error:
            # One bad course shouldn't sink the whole answer — skip it.
            continue
        if not assignments:
            continue

        for assignment in assignments:
            due = _parse_due(assignment.get("due_at"))
            if due is None or not (now <= due <= cutoff):
                continue
            upcoming.append(
                UpcomingAssignment(
                    course_name=course_name,
                    assignment_name=assignment.get("name") or "Untitled assignment",
                    due_date=assignment["due_at"],
                    points_possible=assignment.get("points_possible"),
                )
            )

    upcoming.sort(key=lambda a: a.due_date)
    return {"assignments": [a.model_dump() for a in upcoming], "error": None}


@tool
def get_enrolled_courses() -> dict:
    """Return the courses the student is currently enrolled in.

    Use this whenever the student asks what subjects or courses they are taking,
    what they are studying this semester, what classes they are enrolled in, or
    anything about their current course load.

    Returns a dict with:
      - "courses": a list of objects, each with course_id, course_name,
        course_code, and term (the term/semester name, or null if unavailable).
      - "error": an error message string if something went wrong, otherwise None.
    """
    # include[]=term tells Canvas to embed term info; without it, "term" is absent.
    courses, error = _canvas_get(
        "/courses", {"enrollment_state": "active", "include[]": "term"}
    )
    if error:
        return {"courses": [], "error": error}
    if not courses:
        return {"courses": [], "error": None}

    enrolled: list[EnrolledCourse] = []
    for course in courses:
        course_id = course.get("id")
        if course_id is None:
            continue
        term = course.get("term") or {}
        enrolled.append(
            EnrolledCourse(
                course_id=course_id,
                course_name=course.get("name") or f"Course {course_id}",
                course_code=course.get("course_code"),
                term=term.get("name"),
            )
        )

    return {"courses": [c.model_dump() for c in enrolled], "error": None}
