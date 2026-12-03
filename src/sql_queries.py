"""Load named SQL queries from the shared analysis.sql file."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

_QUERY_BLOCK = re.compile(
    r"^-- (?P<title>\d+\.\s.+)$\n(?P<body>(?:.*\n)*?)(?=^-- \d+\.|\Z)",
    re.MULTILINE,
)


def load_named_queries(sql_path: Path) -> dict[str, str]:
    """Parse `sql/analysis.sql` into a title -> SQL string map (no trailing semicolon)."""
    text = sql_path.read_text(encoding="utf-8")
    queries: dict[str, str] = {}

    for match in _QUERY_BLOCK.finditer(text):
        title = match.group("title").strip()
        body = match.group("body")
        lines = [line for line in body.splitlines() if not line.strip().startswith("--")]
        sql = "\n".join(lines).strip().rstrip(";")
        first_token = sql.lstrip().split(None, 1)[0].upper() if sql else ""
        if first_token in {"SELECT", "WITH"}:
            queries[title] = sql

    if not queries:
        raise ValueError(f"No SELECT queries found in {sql_path}")
    return queries



def set_read_only_authorizer(conn: sqlite3.Connection) -> None:
    """Allow only read operations on a SQLite connection."""
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }

    def authorize(action: int, _arg1: str | None, arg2: str | None, *_: str | None) -> int:
        if action in allowed and not (
            action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension"
        ):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorize)
