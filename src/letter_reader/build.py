from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .model import AttachmentRecord, PaperRecord
from .text import ChunkRecord, chunk_text, slugify
from .zotero import load_papers


def _paper_dir_name(paper: PaperRecord) -> str:
    title_part = slugify(paper.title or paper.short_title or paper.parent_key, max_length=72)
    author_part = slugify(paper.first_author, max_length=28)
    year_part = paper.year or "unknown"
    return f"{year_part}-{author_part}-{title_part}-{paper.corpus_id.lower()}"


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


def _safe_symlink(source: Path, destination: Path) -> str:
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        os.symlink(source, destination)
        return "symlinked"
    except OSError:
        return "skipped"


def _attachment_link_name(attachment: AttachmentRecord | None) -> str | None:
    if not attachment or not attachment.source_path:
        return None
    suffix = attachment.source_path.suffix.lower() or ".bin"
    return f"primary_attachment{suffix}"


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
                "linked_name": attachment_link_name
                if paper.primary_attachment and paper.primary_attachment.key == attachment.key
                else "",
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
    return {
        "corpus_id": paper.corpus_id,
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
            "primary_attachment": str(paper_dir / attachment_link_name) if attachment_link_name else "",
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


def _create_index(db_path: Path) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()

    connection = sqlite3.connect(db_path)
    connection.execute(
        """
        CREATE TABLE papers (
            corpus_id TEXT PRIMARY KEY,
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
                corpus_id, title, citation, year, date_value, doi, item_type,
                publication_title, abstract, authors_json, authors_text,
                tags_json, tags_text, collections_json, collections_text,
                notes_text, annotations_text, zotero_parent_key, paper_path,
                metadata_path, fulltext_path, attachment_path, source_attachment_path,
                fulltext_char_count, chunk_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metadata["corpus_id"],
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


def build_corpus(
    zotero_db: Path,
    storage_dir: Path,
    output_dir: Path,
    chunk_size: int = 1800,
    symlink_attachments: bool = True,
) -> dict:
    papers = load_papers(zotero_db=zotero_db, storage_dir=storage_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    papers_dir = output_dir / "papers"
    papers_dir.mkdir(exist_ok=True)

    manifest_rows: list[dict] = []
    chunk_rows: list[dict] = []
    metadata_rows: list[dict] = []

    for paper in papers:
        paper_dir = papers_dir / _paper_dir_name(paper)
        paper_dir.mkdir(parents=True, exist_ok=True)

        metadata_path = paper_dir / "metadata.json"
        paper_md_path = paper_dir / "paper.md"
        fulltext_path = paper_dir / "fulltext.txt"
        chunks_path = paper_dir / "chunks.jsonl"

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

        attachment_link_name = _attachment_link_name(paper.primary_attachment)
        attachment_link_path = paper_dir / attachment_link_name if attachment_link_name else None
        if (
            symlink_attachments
            and attachment_link_path
            and paper.attachment_source_path
            and paper.attachment_source_path.exists()
        ):
            _safe_symlink(paper.attachment_source_path, attachment_link_path)

        metadata = _metadata_payload(
            paper=paper,
            chunk_rows=per_paper_chunk_rows,
            paper_dir=paper_dir,
            metadata_path=metadata_path,
            paper_md_path=paper_md_path,
            fulltext_path=fulltext_path,
            chunks_path=chunks_path,
            attachment_link_name=attachment_link_name if attachment_link_path and attachment_link_path.exists() else "",
        )
        _write_json(metadata_path, metadata)
        paper_md_path.write_text(
            _paper_markdown(
                paper=paper,
                metadata_path=metadata_path,
                fulltext_path=fulltext_path,
                chunks_path=chunks_path,
                attachment_link_path=attachment_link_path if attachment_link_path and attachment_link_path.exists() else None,
            ),
            encoding="utf-8",
        )

        metadata_rows.append(metadata)
        manifest_rows.append(
            {
                "corpus_id": metadata["corpus_id"],
                "title": metadata["title"],
                "year": metadata["year"],
                "doi": metadata["doi"],
                "authors": metadata["authors"],
                "tags": metadata["tags"],
                "paper_md": metadata["paths"]["paper_md"],
                "metadata_json": metadata["paths"]["metadata_json"],
                "fulltext_txt": metadata["paths"]["fulltext_txt"],
                "source_attachment": metadata["paths"]["source_attachment"],
                "chunk_count": metadata["stats"]["chunk_count"],
            }
        )

    manifest_path = output_dir / "manifest.jsonl"
    all_chunks_path = output_dir / "chunks.jsonl"
    stats_path = output_dir / "stats.json"
    instructions_path = output_dir / "AGENT_README.md"
    index_path = output_dir / "library.sqlite"

    _write_jsonl(manifest_path, manifest_rows)
    _write_jsonl(all_chunks_path, chunk_rows)

    stats = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "zotero_db": str(zotero_db),
            "storage_dir": str(storage_dir),
        },
        "paper_count": len(metadata_rows),
        "chunk_count": len(chunk_rows),
        "papers_with_fulltext": sum(1 for paper in papers if paper.normalized_text),
        "papers_with_annotations": sum(1 for paper in papers if paper.annotations),
        "papers_with_notes": sum(1 for paper in papers if paper.notes),
        "tags_total": sum(len(paper.tags) for paper in papers),
    }
    _write_json(stats_path, stats)

    instructions_path.write_text(
        "\n".join(
            [
                "# Agent Entry Point",
                "",
                "Use this corpus in three steps:",
                "",
                "1. Search `library.sqlite` with the `letter-reader search` command.",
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
                "",
                "Search strategy:",
                "",
                "- Use BM25/FTS first for precision and traceability.",
                "- Optional vector layer: run `letter-reader vectorize --index library.sqlite --output vectors-lsa --backend lsa`.",
                "- Optional hybrid search: run `letter-reader hybrid-search --index library.sqlite --vectors vectors-lsa \"your query\"`.",
                "- Optional paper-level entrypoint: run `letter-reader ask --index library.sqlite --vectors vectors-lsa \"your question\" --papers 10`.",
                "- Add embedding or hybrid retrieval on top later if you need stronger semantic recall across larger corpora.",
                "- Keep Zotero as the source of truth for bibliographic metadata; this corpus is the AI-facing read layer.",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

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
