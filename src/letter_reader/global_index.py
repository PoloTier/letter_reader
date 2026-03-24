from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

from .acs_metadata import migrate_legacy_acs_metadata_layout
from .record_schema import normalize_record_envelope
from .search import compile_fts_query
from .source_layout import (
    iter_metadata_items,
    iter_provider_metadata_items,
    provider_metadata_queries_dir,
    sources_dir as legacy_sources_dir,
)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _connect(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def _stable_id_fragment(*parts: object) -> str:
    payload = "||".join(str(part or "").strip().lower() for part in parts if str(part or "").strip())
    if not payload:
        payload = "empty"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _authors_text(value: object) -> str:
    if not value:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        authors: list[str] = []
        for entry in value:
            if isinstance(entry, str):
                text = entry.strip()
                if text:
                    authors.append(text)
                continue
            if isinstance(entry, dict):
                name = str(entry.get("name") or "").strip()
                if name:
                    authors.append(name)
                    continue
                given = str(entry.get("given") or "").strip()
                family = str(entry.get("family") or "").strip()
                if given and family:
                    authors.append(f"{family}, {given}")
                elif family or given:
                    authors.append(family or given)
        return "\n".join(authors)
    return str(value)


def _init_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE records (
            record_id TEXT PRIMARY KEY,
            paper_key TEXT NOT NULL,
            record_type TEXT NOT NULL,
            source TEXT NOT NULL,
            provider TEXT,
            download_via TEXT,
            availability TEXT NOT NULL,
            dedupe_key TEXT NOT NULL,
            title TEXT NOT NULL,
            citation TEXT,
            abstract TEXT,
            authors_text TEXT,
            journal TEXT,
            year TEXT,
            publication_date TEXT,
            doi TEXT,
            url TEXT,
            paper_path TEXT,
            metadata_path TEXT,
            fulltext_path TEXT,
            source_attachment_path TEXT,
            query_text TEXT,
            in_zotero INTEGER NOT NULL DEFAULT 0,
            has_local_pdf INTEGER NOT NULL DEFAULT 0,
            source_path TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE VIRTUAL TABLE records_fts USING fts5(
            record_id UNINDEXED,
            title,
            citation,
            abstract,
            authors,
            journal,
            doi,
            tokenize = 'unicode61 remove_diacritics 2'
        )
        """
    )


def _corpus_records(corpus_index_path: Path) -> list[dict]:
    connection = _connect(corpus_index_path)
    try:
        rows = connection.execute(
            """
            SELECT *
            FROM papers
            """
        ).fetchall()
        records: list[dict] = []
        for row in rows:
            row_dict = dict(row)
            doi = (row["doi"] or "").strip().lower()
            record_source = row["source"] or "zotero"
            record = normalize_record_envelope(
                {
                    "record_id": f"{record_source}:{row['corpus_id']}",
                    "source": record_source,
                    "provider": row_dict.get("provider") or "",
                    "download_via": row_dict.get("download_via") or "",
                    "record_type": row_dict.get("record_type") or "paper",
                    "availability": row_dict.get("availability") or "fulltext",
                    "title": row["title"] or "",
                    "citation": row["citation"] or "",
                    "abstract": row["abstract"] or "",
                    "authors_text": row["authors_text"] or "",
                    "journal": row["publication_title"] or "",
                    "year": row["year"] or "",
                    "publication_date": row["date_value"] or "",
                    "doi": doi,
                    "url": "",
                    "paper_path": row["paper_path"] or "",
                    "metadata_path": row["metadata_path"] or "",
                    "fulltext_path": row["fulltext_path"] or "",
                    "source_attachment_path": row["source_attachment_path"] or "",
                    "query_text": "",
                    "in_zotero": 1 if record_source == "zotero" else 0,
                    "has_local_pdf": 1,
                    "source_path": str(corpus_index_path),
                    "paper_key": row_dict.get("paper_key") or "",
                },
                availability="fulltext",
                source=record_source,
                provider=str(row_dict.get("provider") or ""),
                download_via=str(row_dict.get("download_via") or ""),
                fallback_id=str(row["corpus_id"]),
            )
            record["dedupe_key"] = record["paper_key"]
            records.append(record)
        return records
    finally:
        connection.close()


def _metadata_records(items_path: Path) -> list[dict]:
    records: list[dict] = []
    payload = json.loads(items_path.read_text(encoding="utf-8"))
    summary = dict(payload.get("summary") or {})
    query_text = (summary.get("query") or "").strip()
    query_slug = items_path.parent.name
    for item in payload.get("items", []):
        provider_name = str(item.get("provider") or summary.get("provider") or "external").strip().lower() or "external"
        source_name = f"{provider_name}_metadata"
        doi = str(item.get("doi") or "").strip().lower()
        title = str(item.get("title") or "").strip()
        paper_key = str(item.get("paper_key") or "")
        key_fragment = doi or _stable_id_fragment(query_text, query_slug, title)
        record_id = f"{source_name}:{query_slug}:{key_fragment}"
        record = normalize_record_envelope(
            {
                "record_id": record_id,
                "paper_key": paper_key,
                "source": source_name,
                "provider": provider_name,
                "download_via": str(item.get("download_via") or ""),
                "record_type": item.get("record_type") or "paper",
                "availability": item.get("availability") or "metadata_only",
                "title": title,
                "citation": item.get("citation") or "",
                "abstract": item.get("abstract") or "",
                "authors_text": _authors_text(item.get("authors")),
                "journal": item.get("journal") or item.get("venue") or "",
                "year": str(item.get("year") or ""),
                "publication_date": str(item.get("publication_date") or ""),
                "doi": doi,
                "url": item.get("url") or item.get("landing_page_url") or item.get("doi_url") or "",
                "paper_path": "",
                "metadata_path": str(items_path),
                "fulltext_path": "",
                "source_attachment_path": "",
                "query_text": query_text,
                "in_zotero": 1 if item.get("in_zotero") else 0,
                "has_local_pdf": 1 if item.get("has_local_pdf") else 0,
                "source_path": str(items_path),
            },
            availability="metadata_only",
            source=source_name,
            provider=provider_name,
            download_via=str(item.get("download_via") or ""),
            fallback_id=key_fragment,
        )
        record["dedupe_key"] = record["paper_key"]
        records.append(record)
    return records


def _dedupe_records(records: list[dict]) -> list[dict]:
    deduped: dict[str, dict] = {}
    for record in records:
        key = record["dedupe_key"]
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = record
            continue

        if existing["availability"] == "fulltext" and record["availability"] != "fulltext":
            continue
        if record["availability"] == "fulltext" and existing["availability"] != "fulltext":
            deduped[key] = record
            continue

        # Prefer local Zotero entries over other fulltext sources.
        if existing["source"] == "zotero":
            continue
        if record["source"] == "zotero":
            deduped[key] = record
            continue

        # Otherwise prefer the entry with the richer abstract.
        if len(record.get("abstract", "")) > len(existing.get("abstract", "")):
            deduped[key] = record
    return list(deduped.values())


def build_global_index(
    global_index_path: Path,
    corpus_index_path: Path | None = None,
    metadata_dir: Path | None = None,
    acs_metadata_dir: Path | None = None,
    sources_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    records: list[dict] = []

    if corpus_index_path and corpus_index_path.exists():
        if progress:
            progress(f"Loading fulltext library records from {corpus_index_path}")
        records.extend(_corpus_records(corpus_index_path))

    metadata_items: list[Path] = []
    metadata_roots_loaded: list[str] = []

    if metadata_dir:
        metadata_dir = metadata_dir.resolve()
        if metadata_dir.exists():
            metadata_items.extend(iter_metadata_items(metadata_dir))
            if metadata_items:
                metadata_roots_loaded.append(str(metadata_dir))

        legacy_sources_root = legacy_sources_dir(metadata_dir.parent)
        legacy_acs_root = metadata_dir.parent / "acs-metadata"
        acs_queries_dir = provider_metadata_queries_dir(legacy_sources_root, "acs")
        if legacy_sources_root.exists() or legacy_acs_root.exists():
            migrate_legacy_acs_metadata_layout(acs_queries_dir)
        if legacy_sources_root.exists():
            metadata_items.extend(path for _, path in iter_provider_metadata_items(legacy_sources_root))
            metadata_roots_loaded.append(str(legacy_sources_root))

    elif sources_dir:
        sources_dir = sources_dir.resolve()
        legacy_acs_root = sources_dir.parent / "acs-metadata"
        acs_queries_dir = provider_metadata_queries_dir(sources_dir, "acs")
        if sources_dir.exists() or legacy_acs_root.exists():
            migrate_legacy_acs_metadata_layout(acs_queries_dir)
        metadata_items.extend(path for _, path in iter_provider_metadata_items(sources_dir))
        if metadata_items:
            metadata_roots_loaded.append(str(sources_dir))

    elif acs_metadata_dir and acs_metadata_dir.exists():
        acs_metadata_dir = acs_metadata_dir.resolve()
        migrate_legacy_acs_metadata_layout(acs_metadata_dir)
        metadata_items.extend(sorted(acs_metadata_dir.glob("*/items.json")))
        if metadata_items:
            metadata_roots_loaded.append(str(acs_metadata_dir))

    if progress and metadata_items:
        progress(f"Loading metadata-only source records from {', '.join(metadata_roots_loaded)}")

    seen_items: set[Path] = set()
    for items_path in metadata_items:
        resolved_items_path = items_path.resolve()
        if resolved_items_path in seen_items:
            continue
        seen_items.add(resolved_items_path)
        records.extend(_metadata_records(resolved_items_path))

    deduped = _dedupe_records(records)
    global_index_path.parent.mkdir(parents=True, exist_ok=True)
    if global_index_path.exists():
        global_index_path.unlink()

    connection = _connect(global_index_path)
    try:
        _init_schema(connection)
        for record in deduped:
            connection.execute(
                """
                INSERT INTO records (
                    record_id, paper_key, record_type, source, provider, download_via, availability, dedupe_key, title, citation, abstract,
                    authors_text, journal, year, publication_date, doi, url, paper_path,
                    metadata_path, fulltext_path, source_attachment_path, query_text,
                    in_zotero, has_local_pdf, source_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["record_id"],
                    record["paper_key"],
                    record.get("record_type") or "paper",
                    record["source"],
                    record.get("provider") or "",
                    record.get("download_via") or "",
                    record["availability"],
                    record["dedupe_key"],
                    record["title"],
                    record["citation"],
                    record["abstract"],
                    record["authors_text"],
                    record["journal"],
                    record["year"],
                    record["publication_date"],
                    record["doi"],
                    record["url"],
                    record["paper_path"],
                    record["metadata_path"],
                    record["fulltext_path"],
                    record["source_attachment_path"],
                    record["query_text"],
                    record["in_zotero"],
                    record["has_local_pdf"],
                    record["source_path"],
                ),
            )
            connection.execute(
                """
                INSERT INTO records_fts (
                    record_id, title, citation, abstract, authors, journal, doi
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["record_id"],
                    record["title"],
                    record["citation"],
                    record["abstract"],
                    record["authors_text"],
                    record["journal"],
                    record["doi"],
                ),
            )
        connection.commit()
    finally:
        connection.close()

    summary = {
        "global_index": str(global_index_path),
        "record_count": len(deduped),
        "zotero_records": sum(1 for record in deduped if record["source"] == "zotero"),
        "external_fulltext_records": sum(1 for record in deduped if record["availability"] == "fulltext" and record["source"] != "zotero"),
        "metadata_only_records": sum(1 for record in deduped if record["availability"] == "metadata_only"),
        "metadata_only_sources": sorted(
            {
                record["source"]
                for record in deduped
                if record["availability"] == "metadata_only"
            }
        ),
    }
    if progress:
        progress(f"Wrote global index to {global_index_path}")
    _write_json(global_index_path.with_suffix(".summary.json"), summary)
    return summary


def search_global_papers(
    global_index_path: Path,
    query: str,
    limit: int = 10,
) -> list[dict]:
    compiled = compile_fts_query(query)
    if not compiled:
        return []

    connection = _connect(global_index_path)
    try:
        rows = connection.execute(
            """
            SELECT
                r.record_id,
                r.paper_key,
                r.record_type,
                r.source,
                r.provider,
                r.download_via,
                r.availability,
                r.title,
                r.citation,
                r.abstract,
                r.authors_text,
                r.journal,
                r.year,
                r.publication_date,
                r.doi,
                r.url,
                r.paper_path,
                r.metadata_path,
                r.fulltext_path,
                r.in_zotero,
                r.has_local_pdf,
                snippet(records_fts, 3, '[', ']', ' ... ', 18) AS snippet,
                bm25(records_fts) AS score
            FROM records_fts
            JOIN records AS r
                ON r.record_id = records_fts.record_id
            WHERE records_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (compiled, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()
