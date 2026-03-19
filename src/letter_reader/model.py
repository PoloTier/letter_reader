from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CreatorRecord:
    name: str
    creator_type: str
    order_index: int
    is_primary: bool


@dataclass(slots=True)
class AttachmentRecord:
    item_id: int
    key: str
    parent_item_id: int
    content_type: str
    link_mode: int
    zotero_path: str | None
    source_path: Path | None
    cache_path: Path | None
    fulltext: str = ""

    @property
    def priority(self) -> tuple[int, int, int]:
        content_rank = {
            "application/pdf": 0,
            "text/html": 1,
        }.get(self.content_type, 9)
        text_rank = -len(self.fulltext)
        source_rank = 0 if self.source_path and self.source_path.exists() else 1
        return (content_rank, source_rank, text_rank)


@dataclass(slots=True)
class AnnotationRecord:
    attachment_key: str
    annotation_type: int
    page_label: str
    color: str
    text: str
    comment: str
    sort_index: str


@dataclass(slots=True)
class PaperRecord:
    library_id: int
    parent_item_id: int
    parent_key: str
    item_type: str
    title: str
    short_title: str
    date: str
    date_raw: str
    year: str
    doi: str
    abstract: str
    publication_title: str
    url: str
    extra: str
    date_added: str
    date_modified: str
    creators: list[CreatorRecord] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    collections: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    annotations: list[AnnotationRecord] = field(default_factory=list)
    attachments: list[AttachmentRecord] = field(default_factory=list)
    primary_attachment: AttachmentRecord | None = None
    normalized_text: str = ""

    @property
    def corpus_id(self) -> str:
        return f"lib{self.library_id}-{self.parent_key}"

    @property
    def author_names(self) -> list[str]:
        primary = [creator.name for creator in self.creators if creator.is_primary]
        if primary:
            return primary
        return [creator.name for creator in self.creators]

    @property
    def first_author(self) -> str:
        authors = self.author_names
        return authors[0] if authors else "Unknown Author"

    @property
    def attachment_source_path(self) -> Path | None:
        if not self.primary_attachment:
            return None
        return self.primary_attachment.source_path

    def citation(self) -> str:
        authors = "; ".join(self.author_names[:6])
        if len(self.author_names) > 6:
            authors = f"{authors}; et al."
        if not authors:
            authors = "Unknown Author"

        parts = [authors]
        if self.year:
            parts.append(f"({self.year})")
        parts.append(self.title or "Untitled")
        if self.publication_title:
            parts.append(self.publication_title)
        if self.doi:
            parts.append(f"DOI: {self.doi}")
        return ". ".join(part for part in parts if part)
