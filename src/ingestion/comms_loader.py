"""Load Emails and Slack messages as searchable chunks with exact citations."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.doc_loader import DocumentChunk, split_text_smart


def load_email_chunks(
    emails_dir: Path,
    chunk_size: int = 900,
    overlap: int = 180,
) -> list[DocumentChunk]:
    """Load corporate emails from emails.json with [EMAIL: EM-xxxx] citations."""
    emails_file = emails_dir / "emails.json"
    if not emails_file.exists():
        return []

    records = json.loads(emails_file.read_text(encoding="utf-8"))
    chunks: list[DocumentChunk] = []
    for rec in records:
        email_id = rec.get("email_id", "UNKNOWN")
        subject = rec.get("subject", "(No Subject)")
        sender = rec.get("sender", "")
        recipients = ", ".join(rec.get("recipients", []))
        cc = ", ".join(rec.get("cc", []))
        ts = rec.get("timestamp_utc", "")
        attachments = ", ".join(rec.get("attachments", []))
        body = rec.get("body", "")

        header = (
            f"Email ID: {email_id} | Thread: {rec.get('thread_id', '')} | Date (UTC): {ts}\n"
            f"From: {sender} | To: {recipients}"
            + (f" | CC: {cc}" if cc else "")
            + f"\nSubject: {subject}"
            + (f"\nAttachments: {attachments}" if attachments else "")
        )
        full_text = f"{header}\n\n{body}"
        for i, piece in enumerate(split_text_smart(full_text, chunk_size, overlap), start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"email::{email_id}::c{i}",
                    citation_id=f"[EMAIL: {email_id}]",
                    source_type="email",
                    source_file="emails.json",
                    location=email_id,
                    section_title=subject[:100],
                    text=piece,
                )
            )
    return chunks


def load_slack_chunks(slack_dir: Path) -> list[DocumentChunk]:
    """Load Slack messages enriched with sender metadata and [SLACK: SL-xxxx] citations."""
    messages_file = slack_dir / "messages.json"
    users_file = slack_dir / "users.json"
    if not messages_file.exists():
        return []

    user_lookup: dict[str, dict] = {}
    if users_file.exists():
        for u in json.loads(users_file.read_text(encoding="utf-8")):
            user_lookup[u.get("user_id", "")] = u

    messages = json.loads(messages_file.read_text(encoding="utf-8"))
    chunks: list[DocumentChunk] = []
    for msg in messages:
        msg_id = msg.get("message_id", "UNKNOWN")
        channel = msg.get("channel_name", "")
        ts = msg.get("timestamp_utc", "")
        emp_id = msg.get("emp_id", "")
        uid = msg.get("user_id", "")
        user_info = user_lookup.get(uid, {})
        sender_name = user_info.get("name", msg.get("display_name", uid))
        sender_role = user_info.get("role", "")
        text_body = msg.get("text", "")

        text = (
            f"Slack {msg_id} in {channel} at {ts}\n"
            f"Sender: {sender_name} ({emp_id}"
            + (f", {sender_role}" if sender_role else "")
            + f")\nMessage: {text_body}"
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"slack::{msg_id}",
                citation_id=f"[SLACK: {msg_id}]",
                source_type="slack",
                source_file="messages.json",
                location=msg_id,
                section_title=f"{channel} ({sender_name})",
                text=text,
            )
        )
    return chunks
