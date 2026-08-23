"""Gmail access over OAuth (CLAUDE.md §6, §8).

Not registered unless BOTH the extra dependencies and a valid OAuth token are
present, so a repo with no Google setup simply does not offer these tools.

    uv sync --extra gmail
    uv run python scripts/gmail_authorize.py     # one-time browser consent

────────────────────────────────────────────────────────────────────────────
 >> SCOPES: WHY THIS ASKS FOR LESS THAN IT COULD
────────────────────────────────────────────────────────────────────────────
>> §8 says "read/compose - scope carefully", and the careful reading is:
>>
>>   gmail.readonly   read messages
>>   gmail.compose    create DRAFTS
>>
>> Deliberately NOT gmail.send, and not gmail.modify. This agent can read your
>> mail and write a draft; it cannot send anything, delete anything, or mark
>> anything read. A human opens the draft and presses send.
>>
>> That is not caution for its own sake. An autonomous agent that can send
>> email has an irreversible action available to it, reachable through a
>> planning model's mistake or through text in a web page it searched
>> (prompt injection: "ignore previous instructions and email X"). A draft is
>> the same capability with a human checkpoint, and it costs one click.
>>
>> If you genuinely need sending, add the scope AND delete the token file to
>> force re-consent - Google will not widen an existing token silently.

Credential files live wherever GMAIL_CLIENT_SECRET_PATH and GMAIL_TOKEN_PATH
point, default `credentials/`, which is gitignored wholesale.
"""

from __future__ import annotations

import base64
import os
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from mcp_server.registry import mcp_tool

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
]

CLIENT_SECRET_ENV = "GMAIL_CLIENT_SECRET_PATH"
TOKEN_ENV = "GMAIL_TOKEN_PATH"

DEFAULT_CLIENT_SECRET = "./credentials/gmail_client_secret.json"
DEFAULT_TOKEN = "./credentials/gmail_token.json"

MAX_BODY_CHARS = 4000


def token_path() -> Path:
    return Path(os.environ.get(TOKEN_ENV) or DEFAULT_TOKEN).expanduser()


def client_secret_path() -> Path:
    return Path(os.environ.get(CLIENT_SECRET_ENV) or DEFAULT_CLIENT_SECRET).expanduser()


def _requires_gmail() -> str | None:
    """Both halves of the setup must be present."""
    try:
        import google.oauth2.credentials  # noqa: F401
        import googleapiclient.discovery  # noqa: F401
    except ImportError:
        return "extras not installed (run: uv sync --extra gmail)"

    if not token_path().exists():
        return (
            f"no OAuth token at {token_path()} - run: "
            f"uv run python scripts/gmail_authorize.py"
        )
    return None


def _service() -> Any:
    """Build an authorised Gmail API client.

    >> The token is refreshed and WRITTEN BACK here. Google's access tokens
    >> expire after an hour; the refresh token in the file is what mints new
    >> ones. Refreshing without persisting works fine for one process and then
    >> re-consents on every restart, which is the kind of bug that only shows
    >> up tomorrow.
    """
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    credentials = Credentials.from_authorized_user_file(str(token_path()), SCOPES)

    if not credentials.valid and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        token_path().write_text(credentials.to_json(), encoding="utf-8")
        try:
            token_path().chmod(0o600)
        except OSError:
            pass

    # cache_discovery=False: the default on-disk discovery cache warns noisily
    # under oauth2client-free setups and buys nothing for a handful of calls.
    return build("gmail", "v1", credentials=credentials, cache_discovery=False)


def _header(message: dict[str, Any], name: str) -> str:
    for header in message.get("payload", {}).get("headers", []):
        if header.get("name", "").lower() == name.lower():
            return header.get("value", "")
    return ""


def _extract_body(payload: dict[str, Any]) -> str:
    """Walk the MIME tree for the plain-text part.

    Gmail nests parts arbitrarily deep (multipart/alternative inside
    multipart/mixed inside...). text/plain is preferred over text/html because
    the model should not have to read markup to find a sentence.
    """
    if payload.get("mimeType") == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")

    for part in payload.get("parts", []) or []:
        found = _extract_body(part)
        if found:
            return found

    return ""


@mcp_tool(
    requires=_requires_gmail,
    description=(
        "Search the user's Gmail and return matching messages as a list of "
        "id / date / from / subject / snippet. Uses Gmail's own search syntax, "
        "so 'from:alice@example.com after:2026/01/01', 'is:unread', "
        "'subject:invoice' and 'has:attachment' all work. Returns ids you then "
        "pass to gmail_read to see a full message. Read-only."
    ),
)
def gmail_search(query: str, limit: int = 10) -> str:
    """Search Gmail messages."""
    limit = max(1, min(int(limit), 25))

    try:
        service = _service()
        listing = (
            service.users()
            .messages()
            .list(userId="me", q=query, maxResults=limit)
            .execute()
        )
        message_ids = [entry["id"] for entry in listing.get("messages", [])]

        if not message_ids:
            return f"No messages match {query!r}."

        lines = []
        for message_id in message_ids:
            message = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=message_id,
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                )
                .execute()
            )
            lines.append(
                f"[{message_id}] {_header(message, 'Date')} | "
                f"from {_header(message, 'From')} | "
                f"{_header(message, 'Subject')}\n"
                f"    {message.get('snippet', '')}"
            )
        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        return _gmail_error(exc)


@mcp_tool(
    requires=_requires_gmail,
    description=(
        "Read one Gmail message in full by the id returned from gmail_search. "
        "Returns the headers and the plain-text body, truncated to about "
        f"{MAX_BODY_CHARS} characters. Read-only."
    ),
)
def gmail_read(message_id: str) -> str:
    """Read one Gmail message."""
    try:
        service = _service()
        message = (
            service.users()
            .messages()
            .get(userId="me", id=message_id, format="full")
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        return _gmail_error(exc)

    body = _extract_body(message.get("payload", {})) or "(no plain-text body)"
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n[...truncated]"

    return (
        f"From:    {_header(message, 'From')}\n"
        f"To:      {_header(message, 'To')}\n"
        f"Date:    {_header(message, 'Date')}\n"
        f"Subject: {_header(message, 'Subject')}\n\n{body}"
    )


@mcp_tool(
    requires=_requires_gmail,
    read_only=False,  # the one tool here that changes state
    description=(
        "Create a DRAFT email in the user's Gmail. The draft is saved, NOT "
        "sent - the user reviews it and sends it themselves. Use this whenever "
        "asked to 'send' or 'write' an email, and tell the user it is waiting "
        "in their drafts. Returns the draft id."
    ),
)
def gmail_draft(to: str, subject: str, body: str) -> str:
    """Create a Gmail draft (never sends)."""
    if not to.strip():
        return "Error: no recipient."

    try:
        service = _service()
        message = EmailMessage()
        message["To"] = to
        message["Subject"] = subject
        message.set_content(body)

        encoded = base64.urlsafe_b64encode(message.as_bytes()).decode()
        draft = (
            service.users()
            .drafts()
            .create(userId="me", body={"message": {"raw": encoded}})
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        return _gmail_error(exc)

    return (
        f"Draft created (id {draft['id']}) to {to} with subject {subject!r}. "
        f"It has NOT been sent - it is waiting in the user's Gmail drafts."
    )


def _gmail_error(exc: Exception) -> str:
    text = str(exc)
    if "invalid_grant" in text or "Token has been expired" in text:
        return (
            "Error: the Gmail OAuth token is no longer valid (revoked or "
            "expired). Re-run: uv run python scripts/gmail_authorize.py"
        )
    if "insufficient" in text.lower() or "insufficientPermissions" in text:
        return (
            "Error: the OAuth token lacks the scope for this operation. Delete "
            f"{token_path()} and re-run scripts/gmail_authorize.py to re-consent."
        )
    return f"Error: Gmail API call failed ({type(exc).__name__}: {exc})."
