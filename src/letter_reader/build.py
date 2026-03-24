from __future__ import annotations

import json
import sqlite3
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .model import AttachmentRecord, PaperRecord
from .metadata_collect import infer_provider
from .record_schema import materialized_corpus_id, normalize_record_envelope
from .scihub_fulltext import _paper_markdown as _scihub_paper_markdown
from .text import ChunkRecord, chunk_text, slugify
from .zotero import load_papers
from .acs_fulltext import _doi_slug, external_library_papers_dir, migrate_legacy_acs_fulltext_layout


def _legacy_paper_dir_name(paper: PaperRecord) -> str:
    title_part = slugify(paper.title or paper.short_title or paper.parent_key, max_length=72)
    author_part = slugify(paper.first_author, max_length=28)
    year_part = paper.year or "unknown"
    return f"{year_part}-{author_part}-{title_part}-{paper.corpus_id.lower()}"


def _canonical_paper_dir_name(paper: PaperRecord) -> str:
    identity = (paper.doi or "").strip().lower() or f"{paper.title or paper.short_title or paper.parent_key}-{paper.corpus_id.lower()}"
    return _doi_slug(identity)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=False))
            handle.write("\n")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _rewrite_chunk_corpus_ids(chunks_path: Path, corpus_id: str) -> bool:
    if not chunks_path.exists():
        return False

    rows = _read_jsonl(chunks_path)
    changed = False
    for row in rows:
        order_index = int(row.get("order_index") or 0)
        start_char = int(row.get("start_char") or 0)
        end_char = int(row.get("end_char") or 0)
        chunk_hash = sha256(f"{corpus_id}:{order_index}:{start_char}:{end_char}".encode("utf-8")).hexdigest()[:12]
        expected_chunk_id = f"{corpus_id}-chunk-{order_index:03d}-{chunk_hash}"
        if str(row.get("corpus_id") or "") != corpus_id:
            row["corpus_id"] = corpus_id
            changed = True
        if str(row.get("chunk_id") or "") != expected_chunk_id:
            row["chunk_id"] = expected_chunk_id
            changed = True

    if changed:
        _write_jsonl(chunks_path, rows)
    return changed


def _rewrite_scihub_paper_markdown(metadata: dict) -> bool:
    paths = dict(metadata.get("paths") or {})
    paper_md_value = str(paths.get("paper_md") or "").strip()
    source_metadata_value = str(paths.get("source_metadata_json") or "").strip()
    if not paper_md_value or not source_metadata_value:
        return False

    paper_md_path = Path(paper_md_value)
    source_metadata_path = Path(source_metadata_value)
    renderable = {
        **metadata,
        "title": metadata.get("title") or "",
        "doi": metadata.get("doi") or "",
        "corpus_id": metadata.get("corpus_id") or "",
        "date": metadata.get("date") or metadata.get("date_raw") or "",
        "year": metadata.get("year") or "",
        "citation": metadata.get("citation") or "",
        "authors": metadata.get("authors") or [],
        "abstract": metadata.get("abstract") or "",
        "paths": paths,
    }
    paper_md_path.write_text(
        _scihub_paper_markdown(renderable, source_metadata_path.parent.name, source_metadata_path),
        encoding="utf-8",
    )
    return True


def _paper_markdown(
    paper: PaperRecord,
    metadata_path: Path,
    fulltext_path: Path,
    chunks_path: Path,
    attachment_link_path: Path | None,
) -> str:
    lines = [f"# {paper.title or paper.parent_key}", ""]
    lines.extend(
        [
            f"- Corpus ID: `{paper.corpus_id}`",
            f"- Zotero Parent Key: `{paper.parent_key}`",
            f"- Item Type: `{paper.item_type}`",
            f"- Date: `{paper.date or paper.date_raw or 'unknown'}`",
            f"- Year: `{paper.year or 'unknown'}`",
            f"- DOI: `{paper.doi or 'n/a'}`",
            f"- Metadata JSON: `{metadata_path.name}`",
            f"- Full Text: `{fulltext_path.name}`",
            f"- Chunk Index: `{chunks_path.name}`",
        ]
    )
    if attachment_link_path:
        lines.append(f"- Primary Attachment: `{attachment_link_path.name}`")
    elif paper.attachment_source_path:
        lines.append(f"- Primary Attachment Source: `{paper.attachment_source_path}`")

    lines.extend(["", "## Citation", "", paper.citation(), ""])

    if paper.author_names:
        lines.extend(["## Authors", ""])
        lines.extend([f"- {author}" for author in paper.author_names])
        lines.append("")

    if paper.abstract:
        lines.extend(["## Abstract", "", paper.abstract, ""])

    if paper.tags:
        lines.extend(["## Tags", ""])
        lines.extend([f"- {tag}" for tag in paper.tags])
        lines.append("")

    if paper.collections:
        lines.extend(["## Collections", ""])
        lines.extend([f"- {collection}" for collection in paper.collections])
        lines.append("")

    if paper.notes:
        lines.extend(["## Notes", ""])
        for index, note in enumerate(paper.notes, start=1):
            lines.append(f"### Note {index}")
            lines.append("")
            lines.append(note)
            lines.append("")

    if paper.annotations:
        lines.extend(["## Annotations", ""])
        for index, annotation in enumerate(paper.annotations, start=1):
            lines.append(f"### Annotation {index}")
            lines.append("")
            lines.append(f"- Attachment: `{annotation.attachment_key}`")
            lines.append(f"- Page: `{annotation.page_label or 'unknown'}`")
            if annotation.color:
                lines.append(f"- Color: `{annotation.color}`")
            if annotation.text:
                lines.append(f"- Highlight: {annotation.text}")
            if annotation.comment:
                lines.append(f"- Comment: {annotation.comment}")
            lines.append("")

    if paper.primary_attachment:
        lines.extend(["## Attachment Inventory", ""])
        for attachment in paper.attachments:
            primary = "primary" if paper.primary_attachment.key == attachment.key else "secondary"
            lines.append(
                f"- {primary}: `{attachment.key}` `{attachment.content_type}` `{attachment.source_path or 'missing'}`"
            )
        lines.append("")

    lines.extend(
        [
            "## Retrieval Notes",
            "",
            "- `fulltext.txt` contains normalized full text only.",
            "- `chunks.jsonl` stores stable chunk ids plus line and character spans into `fulltext.txt`.",
            "- `metadata.json` contains the structured machine-readable record for this paper.",
            "",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


def _annotation_dicts(paper: PaperRecord) -> list[dict]:
    return [
        {
            "attachment_key": annotation.attachment_key,
            "type": annotation.annotation_type,
            "page_label": annotation.page_label,
            "color": annotation.color,
            "text": annotation.text,
            "comment": annotation.comment,
            "sort_index": annotation.sort_index,
        }
        for annotation in paper.annotations
    ]


def _attachment_dicts(paper: PaperRecord, attachment_link_name: str | None) -> list[dict]:
    rows: list[dict] = []
    for attachment in paper.attachments:
        rows.append(
            {
                "attachment_key": attachment.key,
                "content_type": attachment.content_type,
                "link_mode": attachment.link_mode,
                "zotero_path": attachment.zotero_path,
                "source_path": str(attachment.source_path) if attachment.source_path else "",
                "cache_path": str(attachment.cache_path) if attachment.cache_path else "",
                "is_primary": bool(paper.primary_attachment and paper.primary_attachment.key == attachment.key),
                "linked_name": "",
                "fulltext_chars": len(attachment.fulltext),
            }
        )
    return rows


def _metadata_payload(
    paper: PaperRecord,
    chunk_rows: list[dict],
    paper_dir: Path,
    metadata_path: Path,
    paper_md_path: Path,
    fulltext_path: Path,
    chunks_path: Path,
    attachment_link_name: str | None,
) -> dict:
    text_sha = sha256(paper.normalized_text.encode("utf-8")).hexdigest() if paper.normalized_text else ""
    provider = infer_provider(paper.doi, "", paper.url) or "zotero"
    payload = {
        "corpus_id": paper.corpus_id,
        "source": "zotero",
        "provider": provider,
        "library_id": paper.library_id,
        "parent_item_id": paper.parent_item_id,
        "zotero_parent_key": paper.parent_key,
        "item_type": paper.item_type,
        "title": paper.title,
        "short_title": paper.short_title,
        "citation": paper.citation(),
        "date": paper.date,
        "date_raw": paper.date_raw,
        "year": paper.year,
        "doi": paper.doi,
        "abstract": paper.abstract,
        "publication_title": paper.publication_title,
        "url": paper.url,
        "extra": paper.extra,
        "date_added": paper.date_added,
        "date_modified": paper.date_modified,
        "authors": paper.author_names,
        "creators": [asdict(creator) for creator in paper.creators],
        "tags": paper.tags,
        "collections": paper.collections,
        "notes": paper.notes,
        "annotations": _annotation_dicts(paper),
        "attachments": _attachment_dicts(paper, attachment_link_name),
        "paths": {
            "paper_dir": str(paper_dir),
            "metadata_json": str(metadata_path),
            "paper_md": str(paper_md_path),
            "fulltext_txt": str(fulltext_path),
            "chunks_jsonl": str(chunks_path),
            "primary_attachment": str(paper.attachment_source_path) if paper.attachment_source_path else "",
            "source_attachment": str(paper.attachment_source_path) if paper.attachment_source_path else "",
        },
        "stats": {
            "fulltext_char_count": len(paper.normalized_text),
            "fulltext_word_count": len(paper.normalized_text.split()),
            "chunk_count": len(chunk_rows),
            "annotation_count": len(paper.annotations),
            "note_count": len(paper.notes),
            "fulltext_sha256": text_sha,
        },
    }
    return normalize_record_envelope(
        payload,
        availability="fulltext",
        source="zotero",
        provider=provider,
        provenance={
            "stage": "import",
            "importer": "zotero",
            "zotero_library_id": paper.library_id,
            "zotero_parent_item_id": paper.parent_item_id,
            "zotero_parent_key": paper.parent_key,
        },
        fallback_id=paper.corpus_id,
    )


def _load_imported_records(library_dir: Path | None) -> tuple[list[dict], list[dict]]:
    if not library_dir:
        return [], []

    library_dir = library_dir.resolve()
    query_output_dir = library_dir.parent / "sources" / "acs" / "fulltext" / "queries"
    migrate_legacy_acs_fulltext_layout(query_output_dir, library_dir)

    papers_dir = external_library_papers_dir(library_dir)
    if not papers_dir.exists():
        return [], []

    selected: dict[str, dict] = {}
    for metadata_path in sorted(papers_dir.glob("*/metadata.json")):
        metadata = _read_json(metadata_path)
        metadata, normalized = _normalize_imported_metadata(metadata)
        if normalized:
            _write_json(metadata_path, metadata)
            paper_md_value = str(((metadata.get("paths") or {}).get("paper_md") or "")).strip()
            source_metadata_value = str(((metadata.get("paths") or {}).get("source_metadata_json") or "")).strip()
            if paper_md_value and source_metadata_value:
                paper_md_path = Path(paper_md_value)
                source_metadata_path = Path(source_metadata_value)
                paper_md_path.write_text(
                    _scihub_paper_markdown(metadata, source_metadata_path.parent.name, source_metadata_path),
                    encoding="utf-8",
                )
        if (metadata.get("source") or "").strip().lower() == "zotero":
            continue
        metadata["source"] = metadata.get("source") or "external_fulltext"
        dedupe_key = (
            str(metadata.get("paper_key") or "").strip().lower()
            or (metadata.get("doi") or "").strip().lower()
            or metadata.get("corpus_id")
            or str(metadata_path)
        )
        score = ((metadata.get("stats") or {}).get("fulltext_char_count") or 0, str(metadata_path))
        existing = selected.get(dedupe_key)
        if existing is None or score > existing["score"]:
            selected[dedupe_key] = {
                "metadata": metadata,
                "chunks_path": Path(((metadata.get("paths") or {}).get("chunks_jsonl") or "")),
                "score": score,
            }

    metadata_rows: list[dict] = []
    chunk_rows: list[dict] = []
    for selected_row in selected.values():
        metadata = selected_row["metadata"]
        metadata_rows.append(metadata)
        chunks_path = selected_row["chunks_path"]
        if chunks_path.exists():
            chunk_rows.extend(_read_jsonl(chunks_path))
    return metadata_rows, chunk_rows


def _normalize_imported_metadata(metadata: dict) -> tuple[dict, bool]:
    normalized = dict(metadata)
    changed = False

    source = str(normalized.get("source") or "").strip().lower()
    source_record = dict(normalized.get("source_record") or {})
    provider = str(normalized.get("provider") or "").strip().lower()
    if not provider or provider == "scihub":
        inferred_provider = str(
            infer_provider(
                str(normalized.get("doi") or ""),
                str(source_record.get("publisher") or ""),
                str(normalized.get("url") or ""),
            )
            or ""
        ).strip().lower()
        provider = inferred_provider or (provider if provider and provider != "scihub" else "")
        if provider and provider != str(normalized.get("provider") or "").strip().lower():
            normalized["provider"] = provider
            changed = True

    if source == "scihub_downloaded":
        expected_source = f"{provider}_downloaded"
        if source != expected_source:
            normalized["source"] = expected_source
            changed = True

        if str(normalized.get("download_via") or "").strip().lower() != "scihub":
            normalized["download_via"] = "scihub"
            changed = True

    corpus_id = str(normalized.get("corpus_id") or "").strip()
    download_via = str(normalized.get("download_via") or "").strip().lower()
    if corpus_id.startswith("scihub-") and download_via == "scihub":
        expected_corpus_id = materialized_corpus_id(
            provider=provider,
            doi=str(normalized.get("doi") or ""),
            title=str(normalized.get("title") or ""),
            journal=str(normalized.get("publication_title") or ""),
            year=str(normalized.get("year") or ""),
            url=str(
                normalized.get("url")
                or normalized.get("landing_page_url")
                or normalized.get("doi_url")
                or ""
            ),
            fallback_id=corpus_id,
        )
        if expected_corpus_id != corpus_id:
            normalized["corpus_id"] = expected_corpus_id
            changed = True

    envelope = normalize_record_envelope(
        normalized,
        availability="fulltext",
        source=str(normalized.get("source") or "external_fulltext"),
        provider=str(normalized.get("provider") or provider or ""),
        download_via=str(normalized.get("download_via") or ""),
        provenance={
            "stage": "fetch" if str(normalized.get("source") or "").strip().lower() != "zotero" else "import",
            "query": str(source_record.get("query") or ""),
            "source_metadata_json": str(((normalized.get("paths") or {}).get("source_metadata_json") or "")),
            "in_zotero": bool(source_record.get("in_zotero")),
            "has_local_pdf": bool(source_record.get("has_local_pdf")),
        },
        fallback_id=str(normalized.get("corpus_id") or ""),
    )
    if envelope != normalized:
        normalized = envelope
        changed = True

    return normalized, changed


def _load_materialized_records(library_dir: Path) -> tuple[list[dict], list[dict]]:
    library_dir = library_dir.resolve()
    query_output_dir = library_dir.parent / "sources" / "acs" / "fulltext" / "queries"
    migrate_legacy_acs_fulltext_layout(query_output_dir, library_dir)

    papers_dir = library_dir / "papers"
    if not papers_dir.exists():
        return [], []

    metadata_rows: list[dict] = []
    chunk_rows: list[dict] = []
    seen_corpus_ids: set[str] = set()

    for metadata_path in sorted(papers_dir.glob("*/metadata.json")):
        metadata = _read_json(metadata_path)
        original_corpus_id = str(metadata.get("corpus_id") or "").strip()
        metadata, normalized = _normalize_imported_metadata(metadata)
        rewritten_chunks = False
        rewritten_markdown = False
        new_corpus_id = str(metadata.get("corpus_id") or "").strip()
        if new_corpus_id and new_corpus_id != original_corpus_id:
            chunks_path = Path(((metadata.get("paths") or {}).get("chunks_jsonl") or ""))
            rewritten_chunks = _rewrite_chunk_corpus_ids(chunks_path, new_corpus_id)
        if normalized and str(metadata.get("download_via") or "").strip().lower() == "scihub":
            rewritten_markdown = _rewrite_scihub_paper_markdown(metadata)
        if normalized or rewritten_chunks or rewritten_markdown:
            _write_json(metadata_path, metadata)
        corpus_id = str(metadata.get("corpus_id") or metadata_path)
        if corpus_id in seen_corpus_ids:
            continue
        seen_corpus_ids.add(corpus_id)
        metadata_rows.append(metadata)

        chunks_path = Path(((metadata.get("paths") or {}).get("chunks_jsonl") or ""))
        if chunks_path.exists():
            chunk_rows.extend(_read_jsonl(chunks_path))

    return metadata_rows, chunk_rows


def _create_index(db_path: Path) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()

    connection = sqlite3.connect(db_path)
    connection.execute(
        """
        CREATE TABLE papers (
            corpus_id TEXT PRIMARY KEY,
            paper_key TEXT NOT NULL,
            record_type TEXT NOT NULL,
            availability TEXT NOT NULL,
            source TEXT NOT NULL,
            provider TEXT,
            download_via TEXT,
            title TEXT NOT NULL,
            citation TEXT NOT NULL,
            year TEXT,
            date_value TEXT,
            doi TEXT,
            item_type TEXT,
            publication_title TEXT,
            abstract TEXT,
            authors_json TEXT,
            authors_text TEXT,
            tags_json TEXT,
            tags_text TEXT,
            collections_json TEXT,
            collections_text TEXT,
            notes_text TEXT,
            annotations_text TEXT,
            zotero_parent_key TEXT,
            paper_path TEXT,
            metadata_path TEXT,
            fulltext_path TEXT,
            attachment_path TEXT,
            source_attachment_path TEXT,
            provenance_json TEXT,
            fulltext_char_count INTEGER,
            chunk_count INTEGER
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            corpus_id TEXT NOT NULL,
            order_index INTEGER NOT NULL,
            heading TEXT,
            start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            token_estimate INTEGER NOT NULL,
            text TEXT NOT NULL,
            FOREIGN KEY (corpus_id) REFERENCES papers(corpus_id)
        )
        """
    )
    connection.execute(
        """
        CREATE VIRTUAL TABLE papers_fts USING fts5(
            corpus_id UNINDEXED,
            title,
            citation,
            abstract,
            authors,
            tags,
            collections,
            notes,
            annotations,
            tokenize = 'unicode61 remove_diacritics 2'
        )
        """
    )
    connection.execute(
        """
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED,
            corpus_id UNINDEXED,
            title,
            authors,
            tags,
            heading,
            text,
            tokenize = 'unicode61 remove_diacritics 2'
        )
        """
    )
    return connection


def _insert_index_rows(
    connection: sqlite3.Connection,
    metadata_rows: list[dict],
    chunk_rows: list[dict],
) -> None:
    for metadata in metadata_rows:
        connection.execute(
            """
            INSERT INTO papers (
                corpus_id, paper_key, record_type, availability, source, provider, download_via,
                title, citation, year, date_value, doi, item_type,
                publication_title, abstract, authors_json, authors_text,
                tags_json, tags_text, collections_json, collections_text,
                notes_text, annotations_text, zotero_parent_key, paper_path,
                metadata_path, fulltext_path, attachment_path, source_attachment_path,
                provenance_json, fulltext_char_count, chunk_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metadata["corpus_id"],
                metadata.get("paper_key") or metadata["corpus_id"],
                metadata.get("record_type") or "paper",
                metadata.get("availability") or "fulltext",
                metadata.get("source") or "zotero",
                metadata.get("provider") or "",
                metadata.get("download_via") or "",
                metadata["title"],
                metadata["citation"],
                metadata["year"],
                metadata["date"],
                metadata["doi"],
                metadata["item_type"],
                metadata["publication_title"],
                metadata["abstract"],
                json.dumps(metadata["authors"], ensure_ascii=False),
                "\n".join(metadata["authors"]),
                json.dumps(metadata["tags"], ensure_ascii=False),
                "\n".join(metadata["tags"]),
                json.dumps(metadata["collections"], ensure_ascii=False),
                "\n".join(metadata["collections"]),
                "\n\n".join(metadata["notes"]),
                "\n\n".join(
                    filter(
                        None,
                        [
                            "\n".join(
                                part
                                for part in [
                                    annotation["text"],
                                    annotation["comment"],
                                    annotation["page_label"],
                                ]
                                if part
                            )
                            for annotation in metadata["annotations"]
                        ],
                    )
                ),
                metadata["zotero_parent_key"],
                metadata["paths"]["paper_md"],
                metadata["paths"]["metadata_json"],
                metadata["paths"]["fulltext_txt"],
                metadata["paths"]["primary_attachment"],
                metadata["paths"]["source_attachment"],
                json.dumps(metadata.get("provenance") or {}, ensure_ascii=False),
                metadata["stats"]["fulltext_char_count"],
                metadata["stats"]["chunk_count"],
            ),
        )
        connection.execute(
            """
            INSERT INTO papers_fts (
                corpus_id, title, citation, abstract, authors, tags, collections, notes, annotations
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metadata["corpus_id"],
                metadata["title"],
                metadata["citation"],
                metadata["abstract"],
                "\n".join(metadata["authors"]),
                "\n".join(metadata["tags"]),
                "\n".join(metadata["collections"]),
                "\n\n".join(metadata["notes"]),
                "\n\n".join(
                    filter(
                        None,
                        [
                            "\n".join(
                                part
                                for part in [
                                    annotation["text"],
                                    annotation["comment"],
                                    annotation["page_label"],
                                ]
                                if part
                            )
                            for annotation in metadata["annotations"]
                        ],
                    )
                ),
            ),
        )

    for row in chunk_rows:
        connection.execute(
            """
            INSERT INTO chunks (
                chunk_id, corpus_id, order_index, heading, start_char, end_char,
                start_line, end_line, token_estimate, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["chunk_id"],
                row["corpus_id"],
                row["order_index"],
                row["heading"],
                row["start_char"],
                row["end_char"],
                row["start_line"],
                row["end_line"],
                row["token_estimate"],
                row["text"],
            ),
        )
        connection.execute(
            """
            INSERT INTO chunks_fts (
                chunk_id, corpus_id, title, authors, tags, heading, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["chunk_id"],
                row["corpus_id"],
                row["title"],
                row["authors_text"],
                row["tags_text"],
                row["heading"],
                row["text"],
            ),
        )
    connection.commit()


def _manifest_row(metadata: dict) -> dict:
    paths = metadata.get("paths") or {}
    stats = metadata.get("stats") or {}
    return {
        "corpus_id": metadata.get("corpus_id") or "",
        "paper_key": metadata.get("paper_key") or "",
        "record_type": metadata.get("record_type") or "paper",
        "availability": metadata.get("availability") or "fulltext",
        "source": metadata.get("source") or "zotero",
        "provider": metadata.get("provider") or "",
        "download_via": metadata.get("download_via") or "",
        "title": metadata.get("title") or "",
        "year": metadata.get("year") or "",
        "doi": metadata.get("doi") or "",
        "authors": metadata.get("authors", []),
        "tags": metadata.get("tags", []),
        "paper_md": paths.get("paper_md") or "",
        "metadata_json": paths.get("metadata_json") or "",
        "fulltext_txt": paths.get("fulltext_txt") or "",
        "source_attachment": paths.get("source_attachment") or "",
        "chunk_count": stats.get("chunk_count") or 0,
    }


def _write_agent_readme(instructions_path: Path) -> None:
    instructions_path.write_text(
        "\n".join(
            [
                "# Agent Entry Point",
                "",
                "Use this corpus in three steps:",
                "",
                "1. Search the paper-level global index with `letter-reader search`.",
                "2. Open the matched paper's `paper.md` for metadata, notes, and annotations.",
                "3. Open the matched paper's `fulltext.txt` when you need the normalized full text, and use `chunks.jsonl` when you need stable spans.",
                "",
                "Important files:",
                "",
                "- `manifest.jsonl`: one paper per line",
                "- `chunks.jsonl`: one chunk per line for the whole corpus",
                "- `library.sqlite`: SQLite tables plus FTS5 indexes",
                "- `papers/*/metadata.json`: structured record",
                "- `papers/*/paper.md`: agent-friendly reading view",
                "- `papers/*/fulltext.txt`: normalized attachment text",
                "- `papers/*/chunks.jsonl`: chunk spans into `fulltext.txt`",
                "- `papers/*` contains both imported full text and optionally Zotero-imported papers in one canonical corpus.",
                "",
                "Search strategy:",
                "",
                "- Use `letter-reader search` for paper-level discovery.",
                "- Use `letter-reader search-chunks` when you need precise chunk-level hits.",
                "- Optional vector layer: run `letter-reader vectorize --index library.sqlite --output vectors-lsa --backend lsa`.",
                "- Optional hybrid search: run `letter-reader hybrid-search --index library.sqlite --vectors vectors-lsa \"your query\"`.",
                "- Optional paper-level entrypoint: run `letter-reader ask --index library.sqlite --vectors vectors-lsa \"your question\" --papers 10`.",
                "- Add embedding or hybrid retrieval on top later if you need stronger semantic recall across larger corpora.",
                "- Zotero is optional in this setup; the canonical corpus can also be built from collected metadata and fetched PDFs.",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_library_artifacts(
    output_dir: Path,
    metadata_rows: list[dict],
    chunk_rows: list[dict],
    source_payload: dict[str, object],
) -> dict:
    manifest_rows = [_manifest_row(metadata) for metadata in metadata_rows]

    manifest_path = output_dir / "manifest.jsonl"
    all_chunks_path = output_dir / "chunks.jsonl"
    stats_path = output_dir / "stats.json"
    instructions_path = output_dir / "AGENT_README.md"
    index_path = output_dir / "library.sqlite"

    _write_jsonl(manifest_path, manifest_rows)
    _write_jsonl(all_chunks_path, chunk_rows)

    stats = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source": source_payload,
        "paper_count": len(metadata_rows),
        "chunk_count": len(chunk_rows),
        "zotero_paper_count": sum(1 for metadata in metadata_rows if (metadata.get("source") or "").strip().lower() == "zotero"),
        "imported_paper_count": sum(1 for metadata in metadata_rows if (metadata.get("source") or "").strip().lower() != "zotero"),
        "papers_with_fulltext": sum(
            1
            for metadata in metadata_rows
            if ((metadata.get("stats") or {}).get("fulltext_char_count") or 0) > 0
        ),
        "papers_with_annotations": sum(
            1
            for metadata in metadata_rows
            if ((metadata.get("stats") or {}).get("annotation_count") or 0) > 0
        ),
        "papers_with_notes": sum(
            1
            for metadata in metadata_rows
            if ((metadata.get("stats") or {}).get("note_count") or 0) > 0
        ),
        "tags_total": sum(len(metadata.get("tags", [])) for metadata in metadata_rows),
    }
    _write_json(stats_path, stats)
    _write_agent_readme(instructions_path)

    connection = _create_index(index_path)
    try:
        _insert_index_rows(connection, metadata_rows, chunk_rows)
    finally:
        connection.close()

    return {
        "output_dir": str(output_dir),
        "index_path": str(index_path),
        "manifest_path": str(manifest_path),
        "stats": stats,
    }


def rebuild_materialized_library(output_dir: Path) -> dict:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows, chunk_rows = _load_materialized_records(output_dir)
    return _write_library_artifacts(
        output_dir=output_dir,
        metadata_rows=metadata_rows,
        chunk_rows=chunk_rows,
        source_payload={
            "mode": "materialized_library",
            "library_dir": str(output_dir),
        },
    )


def build_corpus(
    zotero_db: Path,
    storage_dir: Path,
    output_dir: Path,
    chunk_size: int = 1800,
    symlink_attachments: bool = True,
) -> dict:
    papers = load_papers(zotero_db=zotero_db, storage_dir=storage_dir)

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    papers_dir = output_dir / "papers"
    papers_dir.mkdir(exist_ok=True)

    chunk_rows: list[dict] = []
    metadata_rows: list[dict] = []

    for paper in papers:
        paper_dir = papers_dir / _canonical_paper_dir_name(paper)
        legacy_paper_dir = papers_dir / _legacy_paper_dir_name(paper)
        if legacy_paper_dir.exists() and legacy_paper_dir.resolve() != paper_dir.resolve() and not paper_dir.exists():
            shutil.move(str(legacy_paper_dir), str(paper_dir))
        paper_dir.mkdir(parents=True, exist_ok=True)

        metadata_path = paper_dir / "metadata.json"
        paper_md_path = paper_dir / "paper.md"
        fulltext_path = paper_dir / "fulltext.txt"
        chunks_path = paper_dir / "chunks.jsonl"

        for legacy_attachment in paper_dir.glob("primary_attachment*"):
            if legacy_attachment.is_symlink() or legacy_attachment.is_file():
                legacy_attachment.unlink()

        fulltext_path.write_text((paper.normalized_text or "").strip() + ("\n" if paper.normalized_text else ""), encoding="utf-8")

        paper_chunks = chunk_text(paper.normalized_text, paper.corpus_id, target_chars=chunk_size)
        per_paper_chunk_rows: list[dict] = []
        for chunk in paper_chunks:
            chunk_row = {
                "chunk_id": chunk.chunk_id,
                "corpus_id": paper.corpus_id,
                "order_index": chunk.order_index,
                "heading": chunk.heading,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "token_estimate": chunk.token_estimate,
                "text": chunk.text,
                "title": paper.title,
                "authors_text": "\n".join(paper.author_names),
                "tags_text": "\n".join(paper.tags),
            }
            per_paper_chunk_rows.append(chunk_row)
            chunk_rows.append(chunk_row)

        _write_jsonl(chunks_path, per_paper_chunk_rows)

        metadata = _metadata_payload(
            paper=paper,
            chunk_rows=per_paper_chunk_rows,
            paper_dir=paper_dir,
            metadata_path=metadata_path,
            paper_md_path=paper_md_path,
            fulltext_path=fulltext_path,
            chunks_path=chunks_path,
            attachment_link_name="",
        )
        _write_json(metadata_path, metadata)
        paper_md_path.write_text(
            _paper_markdown(
                paper=paper,
                metadata_path=metadata_path,
                fulltext_path=fulltext_path,
                chunks_path=chunks_path,
                attachment_link_path=None,
            ),
            encoding="utf-8",
        )

        if legacy_paper_dir.exists() and legacy_paper_dir.resolve() != paper_dir.resolve():
            legacy_metadata_path = legacy_paper_dir / "metadata.json"
            if legacy_metadata_path.exists():
                try:
                    legacy_metadata = _read_json(legacy_metadata_path)
                except json.JSONDecodeError:
                    legacy_metadata = {}
                if (
                    (legacy_metadata.get("source") or "").strip().lower() == "zotero"
                    and str(legacy_metadata.get("corpus_id") or "") == paper.corpus_id
                ):
                    shutil.rmtree(legacy_paper_dir)

        metadata_rows.append(metadata)

    imported_metadata_rows, imported_chunk_rows = _load_imported_records(output_dir)
    metadata_rows.extend(imported_metadata_rows)
    chunk_rows.extend(imported_chunk_rows)
    return _write_library_artifacts(
        output_dir=output_dir,
        metadata_rows=metadata_rows,
        chunk_rows=chunk_rows,
        source_payload={
            "zotero_db": str(zotero_db),
            "storage_dir": str(storage_dir),
            "library_dir": str(output_dir),
            "mode": "zotero_build",
        },
    )
