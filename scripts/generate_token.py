#!/usr/bin/env python3
"""One-time local script to generate a Google OAuth token for Railway deployment.

Run this locally (it opens a browser for consent), then copy the printed JSON
string into Railway as the GOOGLE_TOKEN_JSON environment variable.

Usage:
    python scripts/generate_token.py
"""

import json
import sys
from pathlib import Path

# Allow importing from the project root without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tools.google_auth import SCOPES, _credentials_path, _TOKEN_PATH
from google_auth_oauthlib.flow import InstalledAppFlow

client_secrets = _credentials_path()
if not client_secrets.exists():
    print(f"ERROR: credentials.json not found at {client_secrets}", file=sys.stderr)
    print("Download it from Google Cloud Console → APIs & Services → Credentials.", file=sys.stderr)
    sys.exit(1)

print("Opening browser for Google OAuth consent...")
flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets), SCOPES)
creds = flow.run_local_server(port=0)

_TOKEN_PATH.write_text(creds.to_json())

token_data = json.loads(creds.to_json())
token_one_line = json.dumps(token_data, separators=(",", ":"))

print("\n" + "=" * 60)
print("Token generated. Copy the line below into Railway as:")
print("  Variable name:  GOOGLE_TOKEN_JSON")
print("  Variable value: (the line below)")
print("=" * 60)
print(token_one_line)
print("=" * 60)
print("\ntoken.json has also been saved locally for local development.")
