"""Google OAuth2 authentication layer for the agent.

Provides `get_credentials()`, which loads and (if needed) refreshes OAuth2
credentials. Credentials are resolved from two sources in priority order:

  1. GOOGLE_TOKEN_JSON env var — the full token.json contents as a JSON string.
     Use this on Railway/servers where no browser is available. Generate the
     value once locally with scripts/generate_token.py.
  2. token.json file in the project root — used for local development.

Token lifecycle:
  * Credentials are refreshed silently when expired (refresh token is embedded).
  * If no credentials can be found from either source, a RuntimeError is raised
    with instructions for generating a token.
  * On local runs without GOOGLE_TOKEN_JSON, the interactive InstalledAppFlow
    opens a browser for first-time consent and caches the result in token.json.

The OAuth client secrets ("credentials.json") are located via the
GOOGLE_CREDENTIALS_PATH env var, falling back to "credentials.json" in the
project root. Only needed for the local interactive flow.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

# Calendar events read/write (needed to create events) + read-only Gmail. If you
# change these, delete token.json so the next run re-consents with the new scopes
# — a cached token only carries the scopes it was originally granted.
SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/gmail.readonly",
]

# Project root is the parent of this tools/ package.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_TOKEN_PATH = _PROJECT_ROOT / "token.json"


def _credentials_path() -> Path:
    """Resolve the OAuth client-secrets file path."""
    configured = os.environ.get("GOOGLE_CREDENTIALS_PATH", "credentials.json")
    path = Path(configured)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path


def _load_cached_credentials() -> Credentials | None:
    """Load credentials from GOOGLE_TOKEN_JSON env var, then token.json file."""
    token_json = os.environ.get("GOOGLE_TOKEN_JSON")
    if token_json:
        return Credentials.from_authorized_user_info(json.loads(token_json), SCOPES)

    if _TOKEN_PATH.exists():
        return Credentials.from_authorized_user_file(str(_TOKEN_PATH), SCOPES)

    return None


def get_credentials() -> Credentials:
    """Return valid Google OAuth2 credentials.

    Loads from GOOGLE_TOKEN_JSON env var or token.json file, refreshes if
    expired. Falls back to interactive browser flow only when running locally
    (no GOOGLE_TOKEN_JSON set and token.json absent).
    """
    creds = _load_cached_credentials()

    # Re-consent if the cached token is missing any required scope.
    if creds and creds.valid and creds.scopes and not set(SCOPES).issubset(creds.scopes):
        creds = None
        _TOKEN_PATH.unlink(missing_ok=True)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        elif os.environ.get("GOOGLE_TOKEN_JSON"):
            # On the server: env var was set but token is unusable — no browser fallback.
            raise RuntimeError(
                "GOOGLE_TOKEN_JSON is set but the credentials are invalid and cannot "
                "be refreshed. Re-run scripts/generate_token.py locally and update "
                "the environment variable."
            )
        else:
            # Local: open the browser consent flow.
            client_secrets = _credentials_path()
            if not client_secrets.exists():
                raise FileNotFoundError(
                    f"Google OAuth client secrets not found at {client_secrets}. "
                    "Set GOOGLE_CREDENTIALS_PATH or place credentials.json in the "
                    "project root."
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(client_secrets), SCOPES
            )
            creds = flow.run_local_server(port=0)

        # Persist to token.json (local dev). On Railway this is ephemeral but harmless.
        _TOKEN_PATH.write_text(creds.to_json())

    return creds
