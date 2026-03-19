from __future__ import annotations

import re
import sqlite3
from pathlib import Path


def _connect_index(index_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(index_path)
    connection.row_factory = sqlite3.Row
    return connection


def compile_fts_query(query: str) -> str:
    raw_query = (query or "").strip()
    if not raw_query:
        return ""

    phrases: list[str] = []
    used_spans: list[tuple[int, int]] = []

    for match in re.finditer(r'"([^"]+)"', raw_query):
        tokens = re.findall(r"\w+", match.group(1), flags=re.UNICODE)
        if not tokens:
            continue
        phrases.append(f"\"{' '.join(tokens)}\"")
        used_spans.append(match.span())

    remainder_parts: list[str] = []
    cursor = 0
    for start, end in used_spans:
        remainder_parts.append(raw_query[cursor:start])
        cursor = end
    remainder_parts.append(raw_query[cursor:])
    remainder = " ".join(remainder_parts)

    for token in re.findall(r"\w+", remainder, flags=re.UNICODE):
        phrases.append(f"\"{token}\"")

    return " AND ".join(phrases)


def _load_chunk_details(index_path: Path, chunk_ids: list[str]) -> dict[str, dict]:
    if not chunk_ids:
        return {}

    connection = _connect_index(index_path)
    try:
        placeholders = ", ".join("?" for _ in chunk_ids)
        rows = connection.execute(
            f"""
            SELECT
                c.chunk_id,
                c.corpus_id,
                c.order_index,
                c.heading,
                c.start_line,
                c.end_line,
                c.text,
                p.title,
                p.citation,
                p.paper_path,
                p.fulltext_path,
                p.metadata_path
            FROM chunks AS c
            JOIN papers AS p
                ON p.corpus_id = c.corpus_id
            WHERE c.chunk_id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()
        return {row["chunk_id"]: dict(row) for row in rows}
    finally:
        connection.close()


def make_text_snippet(text: str, query: str, window: int = 220) -> str:
    normalized_text = re.sub(r"\s+", " ", text or "").strip()
    if not normalized_text:
        return ""

    terms = [token.lower() for token in re.findall(r"\w+", query, flags=re.UNICODE)]
    lower_text = normalized_text.lower()
    start = 0

    for term in terms:
        position = lower_text.find(term)
        if position >= 0:
            start = max(0, position - 80)
            break

    end = min(len(normalized_text), start + window)
    snippet = normalized_text[start:end].strip()
    if start > 0:
        snippet = f"... {snippet}"
    if end < len(normalized_text):
        snippet = f"{snippet} ..."
    return snippet


def search_chunks(index_path: Path, query: str, limit: int = 10) -> list[dict]:
    compiled_query = compile_fts_query(query)
    if not compiled_query:
        return []

    connection = _connect_index(index_path)
    try:
        rows = connection.execute(
            """
            SELECT
                c.chunk_id,
                c.corpus_id,
                c.order_index,
                c.heading,
                c.start_line,
                c.end_line,
                p.title,
                p.citation,
                p.paper_path,
                p.fulltext_path,
                p.metadata_path,
                snippet(chunks_fts, 6, '[', ']', ' ... ', 18) AS snippet,
                bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks AS c
                ON c.chunk_id = chunks_fts.chunk_id
            JOIN papers AS p
                ON p.corpus_id = c.corpus_id
            WHERE chunks_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (compiled_query, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_paper(index_path: Path, corpus_id: str) -> dict | None:
    connection = _connect_index(index_path)
    try:
        row = connection.execute(
            """
            SELECT *
            FROM papers
            WHERE corpus_id = ?
            """,
            (corpus_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        connection.close()
