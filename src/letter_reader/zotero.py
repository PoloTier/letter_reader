from __future__ import annotations

import shutil
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

from .model import AnnotationRecord, AttachmentRecord, CreatorRecord, PaperRecord
from .text import extract_year, html_to_text, normalize_fulltext, normalize_zotero_date


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _creator_name(first_name: str | None, last_name: str | None, field_mode: int) -> str:
    if field_mode == 1:
        return (last_name or "").strip()
    first = (first_name or "").strip()
    last = (last_name or "").strip()
    if first and last:
        return f"{last}, {first}"
    return last or first


def _resolve_attachment_source(storage_dir: Path, attachment_key: str, zotero_path: str | None) -> Path | None:
    if not zotero_path:
        return None

    if zotero_path.startswith("storage:"):
        relative_name = zotero_path.split(":", 1)[1].lstrip("/\\")
        candidate = storage_dir / attachment_key / relative_name
        if candidate.exists():
            return candidate
        fallback = storage_dir / attachment_key / Path(relative_name).name
        if fallback.exists():
            return fallback
        return candidate

    if zotero_path.startswith("file://"):
        return Path(zotero_path[7:])

    direct = Path(zotero_path)
    if direct.exists():
        return direct
    return None


def _read_attachment_fulltext(source_path: Path | None, cache_path: Path | None) -> str:
    if cache_path and cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="ignore")

    if source_path and source_path.suffix.lower() in {".html", ".htm"} and source_path.exists():
        return html_to_text(source_path.read_text(encoding="utf-8", errors="ignore"))

    if source_path and source_path.suffix.lower() == ".pdf" and source_path.exists():
        pdftotext = shutil.which("pdftotext")
        if pdftotext:
            result = subprocess.run(
                [pdftotext, str(source_path), "-"],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return result.stdout
    return ""


def load_papers(zotero_db: Path, storage_dir: Path) -> list[PaperRecord]:
    connection = _connect_readonly(zotero_db)
    try:
        parent_rows = connection.execute(
            """
            SELECT
                i.itemID AS parent_item_id,
                i.libraryID AS library_id,
                i.key AS parent_key,
                it.typeName AS item_type,
                i.dateAdded AS date_added,
                i.dateModified AS date_modified
            FROM items AS i
            JOIN itemAttachments AS ia
                ON ia.parentItemID = i.itemID
            JOIN itemTypes AS it
                ON it.itemTypeID = i.itemTypeID
            GROUP BY i.itemID
            ORDER BY i.itemID
            """
        ).fetchall()

        papers = {
            row["parent_item_id"]: PaperRecord(
                library_id=row["library_id"],
                parent_item_id=row["parent_item_id"],
                parent_key=row["parent_key"],
                item_type=row["item_type"],
                title="",
                short_title="",
                date="",
                date_raw="",
                year="",
                doi="",
                abstract="",
                publication_title="",
                url="",
                extra="",
                date_added=row["date_added"] or "",
                date_modified=row["date_modified"] or "",
            )
            for row in parent_rows
        }

        field_map = {
            "title": "title",
            "shortTitle": "short_title",
            "DOI": "doi",
            "abstractNote": "abstract",
            "publicationTitle": "publication_title",
            "url": "url",
            "extra": "extra",
        }

        field_rows = connection.execute(
            """
            SELECT
                id.itemID AS item_id,
                fc.fieldName AS field_name,
                idv.value AS value
            FROM itemData AS id
            JOIN fieldsCombined AS fc
                ON fc.fieldID = id.fieldID
            JOIN itemDataValues AS idv
                ON idv.valueID = id.valueID
            WHERE id.itemID IN (
                SELECT DISTINCT parentItemID
                FROM itemAttachments
                WHERE parentItemID IS NOT NULL
            )
            """
        ).fetchall()

        for row in field_rows:
            paper = papers.get(row["item_id"])
            if not paper:
                continue
            field_name = row["field_name"]
            value = (row["value"] or "").strip()
            if field_name in {"abstractNote", "title", "shortTitle", "publicationTitle"} and "<" in value and ">" in value:
                value = html_to_text(value)
            if field_name == "date":
                display_date, raw_date = normalize_zotero_date(value)
                paper.date = display_date
                paper.date_raw = raw_date
                paper.year = extract_year(display_date or raw_date)
                continue
            attr_name = field_map.get(field_name)
            if attr_name:
                setattr(paper, attr_name, value)

        creator_rows = connection.execute(
            """
            SELECT
                ic.itemID AS item_id,
                ic.orderIndex AS order_index,
                ct.creatorType AS creator_type,
                COALESCE(itct.primaryField, 0) AS is_primary,
                c.firstName AS first_name,
                c.lastName AS last_name,
                c.fieldMode AS field_mode
            FROM itemCreators AS ic
            JOIN items AS i
                ON i.itemID = ic.itemID
            JOIN creators AS c
                ON c.creatorID = ic.creatorID
            JOIN creatorTypes AS ct
                ON ct.creatorTypeID = ic.creatorTypeID
            LEFT JOIN itemTypeCreatorTypes AS itct
                ON itct.itemTypeID = i.itemTypeID
               AND itct.creatorTypeID = ic.creatorTypeID
            WHERE ic.itemID IN (
                SELECT DISTINCT parentItemID
                FROM itemAttachments
                WHERE parentItemID IS NOT NULL
            )
            ORDER BY ic.itemID, ic.orderIndex
            """
        ).fetchall()

        for row in creator_rows:
            paper = papers.get(row["item_id"])
            if not paper:
                continue
            creator_name = _creator_name(row["first_name"], row["last_name"], row["field_mode"] or 0)
            if not creator_name:
                continue
            paper.creators.append(
                CreatorRecord(
                    name=creator_name,
                    creator_type=row["creator_type"],
                    order_index=row["order_index"],
                    is_primary=bool(row["is_primary"]),
                )
            )

        tag_rows = connection.execute(
            """
            SELECT it.itemID AS item_id, t.name AS tag_name
            FROM itemTags AS it
            JOIN tags AS t
                ON t.tagID = it.tagID
            WHERE it.itemID IN (
                SELECT DISTINCT parentItemID
                FROM itemAttachments
                WHERE parentItemID IS NOT NULL
            )
            ORDER BY it.itemID, t.name
            """
        ).fetchall()
        for row in tag_rows:
            paper = papers.get(row["item_id"])
            if paper:
                paper.tags.append(row["tag_name"])

        collection_rows = connection.execute(
            """
            SELECT collectionID, collectionName, parentCollectionID
            FROM collections
            """
        ).fetchall()
        collection_names = {
            row["collectionID"]: (row["collectionName"], row["parentCollectionID"])
            for row in collection_rows
        }

        def collection_path(collection_id: int) -> str:
            parts: list[str] = []
            current_id = collection_id
            while current_id is not None and current_id in collection_names:
                name, parent_id = collection_names[current_id]
                parts.append(name)
                current_id = parent_id
            return " / ".join(reversed(parts))

        collection_item_rows = connection.execute(
            """
            SELECT itemID AS item_id, collectionID AS collection_id
            FROM collectionItems
            """
        ).fetchall()
        for row in collection_item_rows:
            paper = papers.get(row["item_id"])
            if paper:
                paper.collections.append(collection_path(row["collection_id"]))

        attachment_rows = connection.execute(
            """
            SELECT
                ia.itemID AS attachment_item_id,
                ia.parentItemID AS parent_item_id,
                ia.contentType AS content_type,
                ia.linkMode AS link_mode,
                ia.path AS zotero_path,
                i.key AS attachment_key
            FROM itemAttachments AS ia
            JOIN items AS i
                ON i.itemID = ia.itemID
            WHERE ia.parentItemID IS NOT NULL
            ORDER BY ia.parentItemID, i.itemID
            """
        ).fetchall()

        attachment_to_parent: dict[int, int] = {}
        for row in attachment_rows:
            attachment_key = row["attachment_key"]
            source_path = _resolve_attachment_source(storage_dir, attachment_key, row["zotero_path"])
            cache_path = storage_dir / attachment_key / ".zotero-ft-cache"
            fulltext = _read_attachment_fulltext(source_path, cache_path)
            attachment = AttachmentRecord(
                item_id=row["attachment_item_id"],
                key=attachment_key,
                parent_item_id=row["parent_item_id"],
                content_type=row["content_type"] or "",
                link_mode=row["link_mode"] or 0,
                zotero_path=row["zotero_path"],
                source_path=source_path,
                cache_path=cache_path if cache_path.exists() else None,
                fulltext=fulltext,
            )
            paper = papers.get(row["parent_item_id"])
            if paper:
                paper.attachments.append(attachment)
            attachment_to_parent[row["attachment_item_id"]] = row["parent_item_id"]

        note_rows = connection.execute(
            """
            SELECT parentItemID AS parent_item_id, note
            FROM itemNotes
            WHERE parentItemID IS NOT NULL
            """
        ).fetchall()
        for row in note_rows:
            parent_item_id = row["parent_item_id"]
            note_text = html_to_text(row["note"] or "")
            if not note_text:
                continue
            paper = papers.get(parent_item_id)
            if not paper and parent_item_id in attachment_to_parent:
                paper = papers.get(attachment_to_parent[parent_item_id])
            if paper:
                paper.notes.append(note_text)

        annotation_rows = connection.execute(
            """
            SELECT
                ia.parentItemID AS paper_item_id,
                i.key AS attachment_key,
                ann.type AS annotation_type,
                COALESCE(ann.pageLabel, '') AS page_label,
                COALESCE(ann.color, '') AS color,
                COALESCE(ann.text, '') AS text,
                COALESCE(ann.comment, '') AS comment,
                ann.sortIndex AS sort_index
            FROM itemAnnotations AS ann
            JOIN itemAttachments AS ia
                ON ia.itemID = ann.parentItemID
            JOIN items AS i
                ON i.itemID = ann.parentItemID
            ORDER BY ia.parentItemID, ann.sortIndex
            """
        ).fetchall()

        for row in annotation_rows:
            paper = papers.get(row["paper_item_id"])
            if not paper:
                continue
            paper.annotations.append(
                AnnotationRecord(
                    attachment_key=row["attachment_key"],
                    annotation_type=row["annotation_type"],
                    page_label=row["page_label"],
                    color=row["color"],
                    text=(row["text"] or "").strip(),
                    comment=(row["comment"] or "").strip(),
                    sort_index=row["sort_index"],
                )
            )

        for paper in papers.values():
            paper.tags = sorted(set(tag for tag in paper.tags if tag))
            paper.collections = sorted(set(path for path in paper.collections if path))
            paper.notes = [note for note in paper.notes if note]
            paper.creators.sort(key=lambda creator: creator.order_index)
            paper.attachments.sort(key=lambda attachment: attachment.priority)
            if paper.attachments:
                paper.primary_attachment = paper.attachments[0]
                paper.normalized_text = normalize_fulltext(paper.primary_attachment.fulltext)
            if not paper.year:
                paper.year = extract_year(paper.date or paper.date_raw)

        return sorted(
            papers.values(),
            key=lambda paper: (
                paper.year or "0000",
                paper.first_author,
                paper.title,
                paper.parent_key,
            ),
        )
    finally:
        connection.close()
