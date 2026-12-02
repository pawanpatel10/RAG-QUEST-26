"""Direct search over Emails and Slack messages with exact citations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import settings


def _score_text(query: str, text: str) -> int:
    q_lower = query.strip().lower()
    t_lower = text.lower()
    if q_lower in t_lower:
        return 100
    tokens = [
        t
        for t in re.findall(r"[a-z0-9_-]+", q_lower)
        if len(t) >= 2 and t not in {"the", "and", "for", "with", "from", "about", "what", "who"}
    ]
    if not tokens:
        return 0
    hits = sum(1 for tok in tokens if tok in t_lower)
    min_needed = 1 if len(tokens) == 1 else max(2, (len(tokens) + 1) // 2)
    return hits if hits >= min_needed else 0


def search_emails(
    query: str,
    limit: int = 10,
    emails_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Search emails.json by ID, subject, sender, or body."""
    d = emails_dir or settings.emails_dir
    emails_file = d / "emails.json"
    if not emails_file.exists() or not query.strip():
        return []

    records = json.loads(emails_file.read_text(encoding="utf-8"))
    scored: list[tuple[int, dict[str, Any]]] = []
    for rec in records:
        eid = rec.get("email_id", "")
        blob = (
            f"{eid} {rec.get('thread_id', '')} {rec.get('sender', '')} "
            f"{' '.join(rec.get('recipients', []))} {rec.get('subject', '')} {rec.get('body', '')}"
        )
        score = _score_text(query, blob)
        if eid.lower() in query.lower():
            score += 200
        if score > 0:
            scored.append(
                (
                    score,
                    {
                        "citation_id": f"[EMAIL: {eid}]",
                        "email_id": eid,
                        "timestamp_utc": rec.get("timestamp_utc", ""),
                        "sender": rec.get("sender", ""),
                        "recipients": rec.get("recipients", []),
                        "subject": rec.get("subject", ""),
                        "body": rec.get("body", ""),
                        "attachments": rec.get("attachments", []),
                    },
                )
            )
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:limit]]


def search_slack(
    query: str,
    limit: int = 15,
    slack_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Search slack/messages.json by message_id, emp_id, channel, or text."""
    d = slack_dir or settings.slack_dir
    messages_file = d / "messages.json"
    users_file = d / "users.json"
    if not messages_file.exists() or not query.strip():
        return []

    users_by_id: dict[str, dict] = {}
    if users_file.exists():
        for u in json.loads(users_file.read_text(encoding="utf-8")):
            users_by_id[u.get("user_id", "")] = u

    messages = json.loads(messages_file.read_text(encoding="utf-8"))
    scored: list[tuple[int, dict[str, Any]]] = []
    for msg in messages:
        mid = msg.get("message_id", "")
        u = users_by_id.get(msg.get("user_id", ""), {})
        sender = u.get("name", msg.get("user_id", ""))
        blob = (
            f"{mid} {msg.get('channel_name', '')} {msg.get('emp_id', '')} "
            f"{sender} {msg.get('text', '')}"
        )
        score = _score_text(query, blob)
        if mid.lower() in query.lower():
            score += 200
        if score > 0:
            scored.append(
                (
                    score,
                    {
                        "citation_id": f"[SLACK: {mid}]",
                        "message_id": mid,
                        "channel_name": msg.get("channel_name", ""),
                        "timestamp_utc": msg.get("timestamp_utc", ""),
                        "emp_id": msg.get("emp_id", ""),
                        "sender_name": sender,
                        "text": msg.get("text", ""),
                    },
                )
            )
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:limit]]
