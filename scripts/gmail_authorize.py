"""One-time Gmail OAuth consent (CLAUDE.md §8).

    uv sync --extra gmail
    uv run python scripts/gmail_authorize.py

Opens a browser, asks you to approve READ + DRAFT access (never send - see the
scope note in mcp_server/tools/gmail.py), and writes the resulting token to
GMAIL_TOKEN_PATH.

>> WHY THIS IS A SCRIPT AND NOT SOMETHING THE AGENT DOES ON DEMAND.
>> OAuth consent needs a browser, a local redirect listener and a human. An
>> agent mid-conversation has none of those - it would block forever inside a
>> tool call while a browser waited on a terminal nobody is looking at. Making
>> authorisation an explicit, separate, human-run step means the tool itself
>> only ever has to answer "do I have a valid token", which it can do instantly.

Before running, create an OAuth client at https://console.cloud.google.com:
  APIs & Services -> Enable "Gmail API"
  Credentials -> Create credentials -> OAuth client ID -> Desktop app
  Download the JSON to credentials/gmail_client_secret.json (gitignored)
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv

load_dotenv()

from mcp_server.tools.gmail import SCOPES, client_secret_path, token_path  # noqa: E402


def main() -> int:
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        print("Gmail extras are not installed. Run:  uv sync --extra gmail")
        return 1

    secret = client_secret_path()
    if not secret.exists():
        print(f"No OAuth client file at {secret}\n")
        print(__doc__)
        return 1

    print("Requesting these scopes (read + draft only, NOT send):")
    for scope in SCOPES:
        print(f"  {scope}")

    flow = InstalledAppFlow.from_client_secrets_file(str(secret), SCOPES)
    # port=0 picks a free port; access_type=offline is what makes Google issue
    # a REFRESH token, without which the agent re-consents every hour.
    credentials = flow.run_local_server(port=0, access_type="offline", prompt="consent")

    destination = token_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(credentials.to_json(), encoding="utf-8")
    try:
        destination.chmod(0o600)
    except OSError:
        pass

    print(f"\nToken written to {destination}")
    print("The gmail_* tools will now register. Check with /tools in the CLI.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
