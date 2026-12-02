"""Strict read-only SQLite query tool for mwi_enterprise.db."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from src.config import settings

FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRUNCATE)\b",
    re.IGNORECASE,
)

PRIMARY_KEY_COLUMNS: dict[str, str] = {
    "employees": "emp_id",
    "role_permissions": "perm_id",
    "agencies": "agency_id",
    "creators": "creator_id",
    "channel_status": "creator_id",
    "dmca_strikes": "strike_id",
    "projects": "project_id",
    "transactions": "txn_id",
    "payouts": "payout_id",
    "fraud_overrides": "override_id",
    "incidents": "incident_id",
}


def validate_readonly_sql(query: str) -> str:
    """Validate that a SQL query is a single read-only SELECT/WITH statement."""
    cleaned = query.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not permitted.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT or WITH read-only queries are permitted.")
    if FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("Write or schema-altering SQL keywords are strictly forbidden.")
    return cleaned


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_database_schema(db_path: Path | None = None) -> str:
    """Return a concise text schema of all tables in mwi_enterprise.db."""
    path = db_path or settings.db_path
    conn = _connect_readonly(path)
    try:
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        parts: list[str] = []
        for r in rows:
            cnt = conn.execute(f'SELECT COUNT(*) FROM "{r["name"]}"').fetchone()[0]
            parts.append(f"-- {r['name']} ({cnt} rows)\n{r['sql']}")
        return "\n\n".join(parts)
    finally:
        conn.close()


def _infer_citations_for_row(row_dict: dict[str, Any], query: str) -> list[str]:
    """Generate [SQL: <table>:<pk>] citations for a result row when PKs are present."""
    q_lower = query.lower()
    citations: list[str] = []
    for table, pk_col in PRIMARY_KEY_COLUMNS.items():
        if pk_col in row_dict and row_dict[pk_col] is not None:
            if table in q_lower or len(PRIMARY_KEY_COLUMNS) > 0:
                # Only attribute to table if table is referenced in SQL or matches uniquely
                if table in q_lower:
                    citations.append(f"[SQL: {table}:{row_dict[pk_col]}]")
    if not citations:
        # Fallback if aliased or joined without explicit table match
        for table, pk_col in PRIMARY_KEY_COLUMNS.items():
            if pk_col in row_dict and row_dict[pk_col] is not None:
                citations.append(f"[SQL: {table}:{row_dict[pk_col]}]")
                break
    return citations


def run_readonly_sql(
    query: str,
    max_rows: int = 40,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query and return cited rows."""
    cleaned = validate_readonly_sql(query)
    path = db_path or settings.db_path
    conn = _connect_readonly(path)
    try:
        cursor = conn.execute(cleaned)
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [dict(r) for r in fetched[:max_rows]]
        all_citations: list[str] = []
        for r in rows:
            cits = _infer_citations_for_row(r, cleaned)
            for c in cits:
                if c not in all_citations:
                    all_citations.append(c)
        return {
            "query": cleaned,
            "row_count": len(rows),
            "truncated": truncated,
            "rows": rows,
            "citations": all_citations,
        }
    finally:
        conn.close()
