"""Search MWI log files with exact [LOG: <filename>:<line_number>] citations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.config import settings


def list_log_files(logs_dir: Path | None = None) -> list[str]:
    """Return available log filenames."""
    d = logs_dir or settings.logs_dir
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_file())


def search_logs(
    query: str,
    log_file: str | None = None,
    limit: int = 25,
    logs_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Search log files for lines matching query tokens or exact IDs."""
    d = logs_dir or settings.logs_dir
    if not d.exists() or not query.strip():
        return []

    if log_file:
        target = d / Path(log_file).name
        files = [target] if target.exists() else []
    else:
        files = sorted(p for p in d.iterdir() if p.is_file())

    # Extract significant tokens (preserve IDs like CR-173, EMP-015, TXN-00001)
    tokens = [
        t.lower()
        for t in re.findall(r"[a-zA-Z0-9_.:/-]+", query)
        if len(t) >= 2 and t.lower() not in {"the", "and", "for", "with", "from", "that", "in", "on"}
    ]
    if not tokens:
        tokens = [query.strip().lower()]

    matches: list[tuple[int, dict[str, Any]]] = []
    for path in files:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line_num, line in enumerate(f, start=1):
                line_stripped = line.rstrip("\r\n")
                if not line_stripped:
                    continue
                lower = line_stripped.lower()
                if query.strip().lower() in lower:
                    score = len(tokens) + 10
                else:
                    score = sum(1 for tok in tokens if tok in lower)
                    # Require majority of tokens for multi-token queries
                    min_needed = 1 if len(tokens) == 1 else max(2, (len(tokens) + 1) // 2)
                    if score < min_needed:
                        continue
                matches.append(
                    (
                        score,
                        {
                            "citation_id": f"[LOG: {path.name}:{line_num}]",
                            "file": path.name,
                            "line_number": line_num,
                            "content": line_stripped[:600],
                        },
                    )
                )

    matches.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in matches[:limit]]
