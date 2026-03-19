from __future__ import annotations

import html
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from html.parser import HTMLParser


def slugify(value: str, max_length: int = 96) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_only = ascii_only.lower()
    ascii_only = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    if not ascii_only:
        ascii_only = "untitled"
    return ascii_only[:max_length].strip("-") or "untitled"


def extract_year(date_value: str) -> str:
    match = re.search(r"\b(19|20)\d{2}\b", date_value or "")
    if match:
        return match.group(0)
    return ""


def normalize_zotero_date(date_value: str) -> tuple[str, str]:
    value = (date_value or "").strip()
    if not value:
        return ("", "")

    match = re.match(r"^(\d{4}(?:-\d{2})?(?:-\d{2})?)\s+(.+)$", value)
    if match:
        parsed_date = match.group(1).strip()
        raw_date = match.group(2).strip()
        if raw_date == parsed_date:
            return (parsed_date, raw_date)
        return (raw_date, parsed_date)
    return (value, value)


class _HTMLTextExtractor(HTMLParser):
    BLOCK_TAGS = {
        "address",
        "article",
        "blockquote",
        "div",
        "dl",
        "dt",
        "dd",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tr",
        "td",
        "th",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"br", "hr"}:
            self._parts.append("\n")
        if tag == "li":
            self._parts.append("- ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def text(self) -> str:
        combined = html.unescape("".join(self._parts))
        combined = combined.replace("\xa0", " ")
        combined = re.sub(r"\r\n?", "\n", combined)
        combined = re.sub(r"[ \t]+", " ", combined)
        combined = re.sub(r"\n{3,}", "\n\n", combined)
        lines = [line.strip() for line in combined.splitlines()]
        return "\n".join(lines).strip()


def html_to_text(value: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(value or "")
    parser.close()
    return parser.text()


def normalize_fulltext(raw_text: str) -> str:
    text = (raw_text or "").replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    paragraphs: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        paragraph = " ".join(buffer)
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
        buffer.clear()

    for line in lines:
        if not line:
            flush()
            continue

        if buffer and buffer[-1].endswith("-") and line[:1].islower():
            buffer[-1] = f"{buffer[-1][:-1]}{line}"
        else:
            buffer.append(line)

    flush()
    normalized = "\n\n".join(paragraphs)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def detect_heading(paragraph: str) -> str | None:
    candidate = paragraph.strip()
    if not candidate or len(candidate) > 140:
        return None

    if re.fullmatch(
        r"(?i)(abstract|introduction|background|methods?|results?( and discussion)?|discussion|conclusions?|references|supporting information|supplementary information)",
        candidate,
    ):
        return candidate.title()

    if re.match(r"^\d+(\.\d+)*\s+[A-Z]", candidate):
        return candidate

    if candidate.isupper() and len(candidate.split()) <= 12:
        return candidate.title()
    return None


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    order_index: int
    heading: str
    text: str
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    token_estimate: int


@dataclass(slots=True)
class ParagraphSpan:
    text: str
    start: int
    end: int


def paragraph_spans(text: str) -> list[ParagraphSpan]:
    spans: list[ParagraphSpan] = []
    for match in re.finditer(r"\S[\s\S]*?(?=(?:\n{2,}\S)|\Z)", text):
        chunk = match.group(0).strip()
        if not chunk:
            continue
        start = match.start()
        end = match.start() + len(match.group(0).rstrip())
        spans.append(ParagraphSpan(text=chunk, start=start, end=end))
    return spans


def _line_start_positions(text: str) -> list[int]:
    positions = [0]
    for match in re.finditer(r"\n", text):
        positions.append(match.end())
    return positions


def _char_to_line(line_starts: list[int], char_index: int) -> int:
    return max(1, bisect_right(line_starts, max(char_index, 0)))


def chunk_text(
    text: str,
    corpus_id: str,
    target_chars: int = 1800,
) -> list[ChunkRecord]:
    spans = paragraph_spans(text)
    if not spans:
        return []

    line_starts = _line_start_positions(text)
    chunks: list[ChunkRecord] = []
    current: list[ParagraphSpan] = []
    current_heading = ""

    def finalize() -> None:
        if not current:
            return
        start = current[0].start
        end = current[-1].end
        chunk_text_value = text[start:end].strip()
        order_index = len(chunks) + 1
        chunk_hash = sha256(f"{corpus_id}:{order_index}:{start}:{end}".encode("utf-8")).hexdigest()[:12]
        chunks.append(
            ChunkRecord(
                chunk_id=f"{corpus_id}-chunk-{order_index:03d}-{chunk_hash}",
                order_index=order_index,
                heading=current_heading,
                text=chunk_text_value,
                start_char=start,
                end_char=end,
                start_line=_char_to_line(line_starts, start),
                end_line=_char_to_line(line_starts, max(end - 1, start)),
                token_estimate=max(1, len(chunk_text_value.split()) * 4 // 3),
            )
        )
        current.clear()

    for span in spans:
        heading = detect_heading(span.text)
        if heading and len(span.text) <= 80:
            finalize()
            current_heading = heading
            continue

        if current and (span.end - current[0].start) > target_chars:
            finalize()
        current.append(span)

    finalize()
    return chunks
