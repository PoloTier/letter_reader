from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.cookiejar
import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .record_schema import normalize_record_envelope
from .text import chunk_text, normalize_fulltext, slugify


DEFAULT_ACS_DELAY = 2.0
DEFAULT_ACS_WORKERS = 1
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_RETRIES = 3
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
)
DEFAULT_PDF_URL_TEMPLATES = [
    "https://pubs.acs.org/doi/pdf/{doi}?ref=article_openPDF",
    "https://pubs.acs.org/doi/pdf/{doi}",
    "https://pubs.acs.org/doi/epdf/{doi}",
]
ACS_PROVIDER = "acs"
EXTERNAL_LIBRARY_PAPERS_DIRNAME = "papers"
LEGACY_ACS_FULLTEXT_DIRNAME = "acs-fulltext"
LEGACY_EXTERNAL_LIBRARY_DIRNAME = "external-library"
DOWNLOADED_STATUSES = {"downloaded", "reused_existing", "downloaded_no_text"}


class _RequestRateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval_seconds <= 0:
            return

        while True:
            with self._lock:
                now = time.monotonic()
                wait_seconds = max(0.0, self._next_allowed - now)
                if wait_seconds == 0:
                    self._next_allowed = max(self._next_allowed, now) + self.min_interval_seconds
                    return
            time.sleep(wait_seconds)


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


def external_library_papers_dir(output_dir: Path) -> Path:
    return output_dir / EXTERNAL_LIBRARY_PAPERS_DIRNAME


def library_papers_dir(output_dir: Path) -> Path:
    return external_library_papers_dir(output_dir)


def acs_query_dir(output_dir: Path, query_slug: str) -> Path:
    return output_dir / query_slug


def _load_payload(items_path: Path) -> dict:
    if items_path.is_dir():
        items_path = items_path / "items.json"
    if not items_path.exists():
        raise FileNotFoundError(f"Could not find ACS metadata file at {items_path}")
    return json.loads(items_path.read_text(encoding="utf-8"))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_existing_records(external_library_dir: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    library_papers_dir = external_library_papers_dir(external_library_dir)
    if not library_papers_dir.exists():
        return records

    for metadata_path in sorted(library_papers_dir.glob("*/metadata.json")):
        if not metadata_path.exists():
            continue
        metadata = _load_json(metadata_path)
        doi = (metadata.get("doi") or "").strip().lower()
        if not doi:
            continue
        paper_dir = metadata_path.parent
        paths = metadata.get("paths") or {}
        stats = metadata.get("stats") or {}
        item = {
            "doi": doi,
            "status": "downloaded" if (stats.get("fulltext_char_count") or 0) > 0 else "downloaded_no_text",
            "corpus_id": metadata.get("corpus_id") or _corpus_id(doi),
            "paper_dir": str(paper_dir),
            "pdf_path": paths.get("source_attachment") or str(paper_dir / "source.pdf"),
            "metadata_path": str(metadata_path),
            "paper_md_path": paths.get("paper_md") or str(paper_dir / "paper.md"),
            "fulltext_path": paths.get("fulltext_txt") or str(paper_dir / "fulltext.txt"),
            "chunks_path": paths.get("chunks_jsonl") or str(paper_dir / "chunks.jsonl"),
            "chunk_count": stats.get("chunk_count") or 0,
            "fulltext_char_count": stats.get("fulltext_char_count") or 0,
            "downloaded_at": metadata.get("date_added") or "",
        }
        existing = records.get(doi)
        if existing is None or item["fulltext_char_count"] > (existing.get("fulltext_char_count") or 0):
            records[doi] = item
    return records


def _legacy_fulltext_root(query_output_dir: Path, external_library_dir: Path) -> Path:
    fallback = external_library_dir.parent / LEGACY_ACS_FULLTEXT_DIRNAME
    parts = query_output_dir.parts
    marker = ("sources", "acs", "fulltext", "queries")
    if len(parts) >= len(marker) and tuple(parts[-len(marker):]) == marker:
        candidate = Path(*parts[:-len(marker)]) / LEGACY_ACS_FULLTEXT_DIRNAME
        return candidate
    return fallback


def _legacy_external_library_root(library_dir: Path) -> Path:
    fallback = library_dir.parent / LEGACY_EXTERNAL_LIBRARY_DIRNAME
    parts = library_dir.parts
    if parts and parts[-1] in {"library", "corpus"}:
        return Path(*parts[:-1]) / LEGACY_EXTERNAL_LIBRARY_DIRNAME
    return fallback


def _query_manifest_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(child for child in root.iterdir() if child.is_dir() and (child / "items.json").exists())


def _materialized_paths(paper_dir: Path) -> dict[str, str]:
    return {
        "paper_dir": str(paper_dir),
        "metadata_json": str(paper_dir / "metadata.json"),
        "paper_md": str(paper_dir / "paper.md"),
        "fulltext_txt": str(paper_dir / "fulltext.txt"),
        "chunks_jsonl": str(paper_dir / "chunks.jsonl"),
        "primary_attachment": "",
        "source_attachment": str(paper_dir / "source.pdf"),
    }


def _normalize_materialized_metadata(metadata: dict, paper_dir: Path) -> dict:
    metadata["source"] = metadata.get("source") or "acs_downloaded"
    metadata["provider"] = metadata.get("provider") or ACS_PROVIDER
    metadata["paths"] = {**(metadata.get("paths") or {}), **_materialized_paths(paper_dir)}
    stats = metadata.setdefault("stats", {})
    fulltext_path = Path(metadata["paths"]["fulltext_txt"])
    chunk_path = Path(metadata["paths"]["chunks_jsonl"])
    if fulltext_path.exists():
        fulltext = fulltext_path.read_text(encoding="utf-8", errors="ignore")
        stats["fulltext_char_count"] = len(fulltext.rstrip("\n"))
        stats["fulltext_word_count"] = len(fulltext.split())
    if chunk_path.exists():
        with chunk_path.open("r", encoding="utf-8") as handle:
            stats["chunk_count"] = sum(1 for line in handle if line.strip())
    return metadata


def _materialized_score(metadata_path: Path) -> int:
    if not metadata_path.exists():
        return 0
    return (_load_json(metadata_path).get("stats") or {}).get("fulltext_char_count") or 0


def _canonical_paper_dir(library_papers_dir: Path, doi: str, title: str) -> Path:
    return library_papers_dir / _doi_slug(doi or title)


def _merge_materialized_paper_dir(
    current_paper_dir: Path,
    canonical_paper_dir: Path,
) -> tuple[Path, bool, bool, bool]:
    moved = False
    replaced = False
    normalized = False

    if current_paper_dir.exists() and current_paper_dir.resolve() != canonical_paper_dir.resolve():
        if not canonical_paper_dir.exists():
            canonical_paper_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current_paper_dir), str(canonical_paper_dir))
            moved = True
        else:
            current_score = _materialized_score(current_paper_dir / "metadata.json")
            canonical_score = _materialized_score(canonical_paper_dir / "metadata.json")
            if current_score > canonical_score:
                shutil.rmtree(canonical_paper_dir)
                shutil.move(str(current_paper_dir), str(canonical_paper_dir))
                replaced = True

    metadata_path = canonical_paper_dir / "metadata.json"
    if metadata_path.exists():
        metadata = _normalize_materialized_metadata(_load_json(metadata_path), canonical_paper_dir)
        _write_json(metadata_path, metadata)
        normalized = True

    return canonical_paper_dir, moved, replaced, normalized


def migrate_legacy_acs_fulltext_layout(
    query_output_dir: Path,
    external_library_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> dict:
    query_output_dir = query_output_dir.resolve()
    external_library_dir = external_library_dir.resolve()
    library_papers_dir = external_library_papers_dir(external_library_dir)
    legacy_root = _legacy_fulltext_root(query_output_dir, external_library_dir)
    legacy_external_root = _legacy_external_library_root(external_library_dir)
    library_papers_dir.mkdir(parents=True, exist_ok=True)

    moved_dirs = 0
    replaced_dirs = 0
    rewritten_queries = 0
    normalized_metadata = 0
    moved_query_dirs = 0

    legacy_external_papers_dir = external_library_papers_dir(legacy_external_root)
    if legacy_external_papers_dir.exists() and legacy_external_papers_dir.resolve() != library_papers_dir.resolve():
        for legacy_metadata_path in sorted(legacy_external_papers_dir.glob("*/metadata.json")):
            current_paper_dir = legacy_metadata_path.parent
            metadata = _load_json(legacy_metadata_path)
            doi = (metadata.get("doi") or "").strip().lower()
            title = metadata.get("title") or current_paper_dir.name
            canonical_paper_dir = _canonical_paper_dir(library_papers_dir, doi, title)
            _, moved, replaced, normalized = _merge_materialized_paper_dir(current_paper_dir, canonical_paper_dir)
            moved_dirs += 1 if moved else 0
            replaced_dirs += 1 if replaced else 0
            normalized_metadata += 1 if normalized else 0

    candidate_query_dirs: list[Path] = []
    if legacy_root.exists():
        legacy_queries_dir = legacy_root / "queries"
        for legacy_query_dir in _query_manifest_dirs(legacy_queries_dir):
            target_dir = acs_query_dir(query_output_dir, legacy_query_dir.name)
            if not target_dir.exists():
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(legacy_query_dir), str(target_dir))
                moved_query_dirs += 1
            candidate_query_dirs.append(target_dir)
        candidate_query_dirs.extend(_query_manifest_dirs(legacy_root))

    candidate_query_dirs.extend(_query_manifest_dirs(query_output_dir))

    seen_query_dirs: set[Path] = set()
    for source_query_dir in candidate_query_dirs:
        query_dir = acs_query_dir(query_output_dir, source_query_dir.name)
        resolved_query_dir = query_dir.resolve()
        if resolved_query_dir in seen_query_dirs:
            continue
        seen_query_dirs.add(resolved_query_dir)
        query_dir.mkdir(parents=True, exist_ok=True)

        legacy_items_path = source_query_dir / "items.json"
        payload = _load_json(legacy_items_path)

        updated_rows: list[dict] = []
        for item in payload.get("items", []):
            row = dict(item)
            doi = (row.get("doi") or "").strip().lower()
            title = row.get("title") or ""
            if doi and row.get("status") in DOWNLOADED_STATUSES:
                canonical_paper_dir = _canonical_paper_dir(library_papers_dir, doi, title)
                item_metadata_path = Path(row.get("metadata_path") or "")
                current_paper_dir = Path(row.get("paper_dir") or (item_metadata_path.parent if item_metadata_path else ""))

                if current_paper_dir and current_paper_dir.exists():
                    canonical_paper_dir, moved, replaced, normalized = _merge_materialized_paper_dir(
                        current_paper_dir,
                        canonical_paper_dir,
                    )
                    moved_dirs += 1 if moved else 0
                    replaced_dirs += 1 if replaced else 0
                    normalized_metadata += 1 if normalized else 0

                metadata_path = canonical_paper_dir / "metadata.json"
                if metadata_path.exists():
                    metadata = _load_json(metadata_path)
                    row["corpus_id"] = metadata.get("corpus_id") or _corpus_id(doi)
                    row["paper_dir"] = str(canonical_paper_dir)
                    row["pdf_path"] = metadata["paths"]["source_attachment"]
                    row["metadata_path"] = metadata["paths"]["metadata_json"]
                    row["paper_md_path"] = metadata["paths"]["paper_md"]
                    row["fulltext_path"] = metadata["paths"]["fulltext_txt"]
                    row["chunks_path"] = metadata["paths"]["chunks_jsonl"]
                    row["chunk_count"] = (metadata.get("stats") or {}).get("chunk_count") or 0
                    row["fulltext_char_count"] = (metadata.get("stats") or {}).get("fulltext_char_count") or 0
            updated_rows.append(row)

        summary = dict(payload.get("summary") or {})
        summary["query_dir"] = str(query_dir)
        summary["migrated_at"] = datetime.now(timezone.utc).isoformat()
        summary["legacy_query_dir"] = str(source_query_dir)
        _write_json(query_dir / "summary.json", summary)
        _write_jsonl(query_dir / "items.jsonl", updated_rows)
        _write_json(query_dir / "items.json", {"summary": summary, "items": updated_rows})
        rewritten_queries += 1

    migration = {
        "library_papers_dir": str(library_papers_dir),
        "queries_dir": str(query_output_dir),
        "legacy_root": str(legacy_root),
        "legacy_external_library_root": str(legacy_external_root),
        "moved_dirs": moved_dirs,
        "replaced_dirs": replaced_dirs,
        "moved_query_dirs": moved_query_dirs,
        "rewritten_queries": rewritten_queries,
        "normalized_metadata": normalized_metadata,
    }
    if progress and any(migration[key] for key in ("moved_dirs", "replaced_dirs", "moved_query_dirs", "rewritten_queries")):
        progress(
            "Migrated ACS fulltext layout to canonical library: "
            f"moved={moved_dirs} replaced={replaced_dirs} query_dirs={moved_query_dirs} queries={rewritten_queries}"
        )
    return migration


def _doi_slug(doi: str) -> str:
    prefix = slugify(doi.replace("/", "-"), max_length=72)
    digest = hashlib.sha256(doi.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _corpus_id(doi: str) -> str:
    return f"acs-{hashlib.sha256(doi.encode('utf-8')).hexdigest()[:12]}"


def _citation(item: dict) -> str:
    authors = "; ".join((item.get("authors") or [])[:6])
    if len(item.get("authors") or []) > 6:
        authors = f"{authors}; et al."
    if not authors:
        authors = "Unknown Author"

    parts = [authors]
    if item.get("year"):
        parts.append(f"({item['year']})")
    parts.append(item.get("title") or "Untitled")
    if item.get("journal"):
        parts.append(item["journal"])
    if item.get("doi"):
        parts.append(f"DOI: {item['doi']}")
    return ". ".join(part for part in parts if part)


def _paper_markdown(metadata: dict, source_query: str, source_metadata_path: Path) -> str:
    lines = [
        f"# {metadata['title'] or metadata['doi'] or metadata['corpus_id']}",
        "",
        f"- Corpus ID: `{metadata['corpus_id']}`",
        f"- Source: `{metadata.get('source') or 'acs_downloaded'}`",
        f"- Provider: `{metadata.get('provider') or ACS_PROVIDER}`",
        f"- Query Folder: `{source_query}`",
        f"- DOI: `{metadata['doi'] or 'n/a'}`",
        f"- Date: `{metadata['date'] or 'unknown'}`",
        f"- Year: `{metadata['year'] or 'unknown'}`",
        f"- Journal: `{metadata['publication_title'] or 'unknown'}`",
        f"- Metadata JSON: `{Path(metadata['paths']['metadata_json']).name}`",
        f"- Full Text: `{Path(metadata['paths']['fulltext_txt']).name}`",
        f"- Chunk Index: `{Path(metadata['paths']['chunks_jsonl']).name}`",
        f"- Source Metadata: `{source_metadata_path}`",
    ]

    if metadata["paths"].get("source_attachment"):
        lines.append(f"- Downloaded PDF: `{Path(metadata['paths']['source_attachment']).name}`")

    lines.extend(["", "## Citation", "", metadata["citation"], ""])

    if metadata.get("authors"):
        lines.extend(["## Authors", ""])
        lines.extend([f"- {author}" for author in metadata["authors"]])
        lines.append("")

    if metadata.get("abstract"):
        lines.extend(["## Abstract", "", metadata["abstract"], ""])

    lines.extend(
        [
            "## Retrieval Notes",
            "",
            "- This record was downloaded from ACS and imported as external full text.",
            "- `fulltext.txt` contains extracted text from the downloaded PDF.",
            "- `chunks.jsonl` stores stable chunk ids plus line and character spans into `fulltext.txt`.",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _default_headers(doi: str, user_agent: str) -> dict[str, str]:
    return {
        "User-Agent": user_agent,
        "Accept": "application/pdf,application/octet-stream;q=0.9,text/html;q=0.8,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": f"https://pubs.acs.org/doi/{doi}",
    }


def _build_opener(cookie_file: Path | None = None):
    handlers = []
    if cookie_file:
        jar = http.cookiejar.MozillaCookieJar(str(cookie_file))
        jar.load(ignore_discard=True, ignore_expires=True)
        handlers.append(urllib.request.HTTPCookieProcessor(jar))
    return urllib.request.build_opener(*handlers)


def _download_bytes(
    url: str,
    headers: dict[str, str],
    opener,
    timeout: int,
    max_retries: int,
    rate_limiter: _RequestRateLimiter | None = None,
) -> tuple[bytes, dict[str, str], int, str]:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        if rate_limiter:
            rate_limiter.wait()
        request = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(request, timeout=timeout) as response:
                body = response.read()
                response_headers = {key.lower(): value for key, value in response.headers.items()}
                return body, response_headers, response.status, response.geturl()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= max_retries:
                raise
            retry_after = exc.headers.get("Retry-After")
            wait_seconds = float(retry_after) if retry_after else min(30.0, 2.0 * (attempt + 1))
            time.sleep(wait_seconds)
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt >= max_retries:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))
    if last_error:
        raise last_error
    raise RuntimeError("Unexpected download failure without an exception.")


def _looks_like_pdf(body: bytes, headers: dict[str, str]) -> bool:
    content_type = (headers.get("content-type") or "").lower()
    if body.startswith(b"%PDF-"):
        return True
    return "application/pdf" in content_type


def _acs_access_hint(candidate_url: str, resolved_url: str, content_type: str) -> str:
    lowered_url = (resolved_url or "").lower()
    lowered_type = (content_type or "").lower()
    if "/action/cookieabsent" in lowered_url:
        return (
            f"{candidate_url} -> ACS redirected to /action/cookieAbsent. "
            "The request is missing valid session cookies. "
            "Provide --cookie-file or a --curl-file that includes -b/ Cookie headers."
        )
    if "text/html" in lowered_type and "pubs.acs.org" in lowered_url:
        return (
            f"{candidate_url} -> ACS returned HTML instead of PDF at {resolved_url}. "
            "This usually means the request is not authenticated or access was challenged."
        )
    return ""


def _extract_pdf_text(pdf_path: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        return ""
    result = subprocess.run(
        [pdftotext, str(pdf_path), "-"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return ""
    return normalize_fulltext(result.stdout)


def _chunk_rows(corpus_id: str, title: str, authors: list[str], text: str, chunk_size: int) -> list[dict]:
    rows: list[dict] = []
    for chunk in chunk_text(text, corpus_id, target_chars=chunk_size):
        rows.append(
            {
                "chunk_id": chunk.chunk_id,
                "corpus_id": corpus_id,
                "order_index": chunk.order_index,
                "heading": chunk.heading,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "token_estimate": chunk.token_estimate,
                "text": chunk.text,
                "title": title,
                "authors_text": "\n".join(authors),
                "tags_text": "",
            }
        )
    return rows


def _metadata_payload(
    item: dict,
    corpus_id: str,
    paper_dir: Path,
    metadata_path: Path,
    paper_md_path: Path,
    fulltext_path: Path,
    chunks_path: Path,
    pdf_path: Path,
    source_metadata_path: Path,
    chunk_rows: list[dict],
    fulltext: str,
) -> dict:
    payload = {
        "corpus_id": corpus_id,
        "source": "acs_downloaded",
        "provider": ACS_PROVIDER,
        "download_via": ACS_PROVIDER,
        "library_id": 0,
        "parent_item_id": 0,
        "zotero_parent_key": "",
        "item_type": item.get("type") or "journalArticle",
        "title": item.get("title") or "",
        "short_title": "",
        "citation": _citation(item),
        "date": item.get("publication_date") or "",
        "date_raw": item.get("publication_date") or "",
        "year": item.get("year") or "",
        "doi": (item.get("doi") or "").strip().lower(),
        "abstract": item.get("abstract") or "",
        "publication_title": item.get("journal") or "",
        "url": item.get("url") or "",
        "extra": "",
        "date_added": datetime.now(timezone.utc).isoformat(),
        "date_modified": datetime.now(timezone.utc).isoformat(),
        "authors": item.get("authors") or [],
        "creators": [],
        "tags": [],
        "collections": [f"ACS Imported / {source_metadata_path.parent.name}"],
        "notes": [],
        "annotations": [],
        "attachments": [
            {
                "attachment_key": "",
                "content_type": "application/pdf",
                "link_mode": 0,
                "zotero_path": "",
                "source_path": str(pdf_path),
                "cache_path": "",
                "is_primary": True,
                "linked_name": "",
                "fulltext_chars": len(fulltext),
            }
        ],
        "paths": {
            "paper_dir": str(paper_dir),
            "metadata_json": str(metadata_path),
            "paper_md": str(paper_md_path),
            "fulltext_txt": str(fulltext_path),
            "chunks_jsonl": str(chunks_path),
            "primary_attachment": "",
            "source_attachment": str(pdf_path),
            "source_metadata_json": str(source_metadata_path),
        },
        "stats": {
            "fulltext_char_count": len(fulltext),
            "fulltext_word_count": len(fulltext.split()),
            "chunk_count": len(chunk_rows),
            "annotation_count": 0,
            "note_count": 0,
            "fulltext_sha256": hashlib.sha256(fulltext.encode("utf-8")).hexdigest() if fulltext else "",
        },
        "source_record": {
            "query": item.get("query") or "",
            "publisher": item.get("publisher") or "",
            "abstract_source": item.get("abstract_source") or "",
            "crossref_score": item.get("crossref_score"),
            "openalex_id": item.get("openalex_id") or "",
            "openalex_cited_by_count": item.get("openalex_cited_by_count"),
            "in_zotero": bool(item.get("in_zotero")),
            "has_local_pdf": bool(item.get("has_local_pdf")),
            "zotero_item_id": item.get("zotero_item_id"),
            "zotero_key": item.get("zotero_key") or "",
        },
    }
    return normalize_record_envelope(
        payload,
        availability="fulltext",
        source="acs_downloaded",
        provider=ACS_PROVIDER,
        download_via=ACS_PROVIDER,
        provenance={
            "stage": "fetch",
            "query": item.get("query") or "",
            "source_metadata_json": str(source_metadata_path),
            "in_zotero": bool(item.get("in_zotero")),
            "has_local_pdf": bool(item.get("has_local_pdf")),
        },
        fallback_id=corpus_id,
    )


def _materialize_item(
    item: dict,
    source_metadata_path: Path,
    library_papers_dir: Path,
    headers: dict[str, str],
    user_agent: str,
    cookie_file: Path | None,
    cookie_header: str,
    timeout: int,
    max_retries: int,
    rate_limiter: _RequestRateLimiter,
    chunk_size: int,
    url_templates: list[str],
) -> dict:
    doi = (item.get("doi") or "").strip().lower()
    title = item.get("title") or ""
    corpus_id = _corpus_id(doi) if doi else f"acs-{hashlib.sha256(title.encode('utf-8')).hexdigest()[:12]}"
    paper_dir = library_papers_dir / _doi_slug(doi or title)

    pdf_path = paper_dir / "source.pdf"
    metadata_path = paper_dir / "metadata.json"
    paper_md_path = paper_dir / "paper.md"
    fulltext_path = paper_dir / "fulltext.txt"
    chunks_path = paper_dir / "chunks.jsonl"

    opener = _build_opener(cookie_file)
    request_headers = _default_headers(doi or title, user_agent)
    request_headers.update(headers)
    if cookie_header:
        request_headers["Cookie"] = cookie_header

    errors: list[str] = []
    last_status = 0
    last_url = ""

    for url_template in url_templates:
        candidate_url = url_template.format(doi=doi)
        try:
            body, response_headers, http_status, resolved_url = _download_bytes(
                url=candidate_url,
                headers=request_headers,
                opener=opener,
                timeout=timeout,
                max_retries=max_retries,
                rate_limiter=rate_limiter,
            )
            last_status = http_status
            last_url = resolved_url
        except urllib.error.HTTPError as exc:
            errors.append(f"{candidate_url} -> HTTP {exc.code}")
            last_status = exc.code
            continue
        except urllib.error.URLError as exc:
            errors.append(f"{candidate_url} -> URL error: {exc.reason}")
            continue

        if not _looks_like_pdf(body, response_headers):
            content_type = response_headers.get("content-type", "")
            access_hint = _acs_access_hint(candidate_url, last_url, content_type)
            if access_hint:
                errors.append(access_hint)
            else:
                errors.append(f"{candidate_url} -> unexpected content-type: {content_type or 'unknown'}")
            continue

        paper_dir.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(body)
        fulltext = _extract_pdf_text(pdf_path)
        if fulltext:
            fulltext_path.write_text(fulltext + "\n", encoding="utf-8")
        else:
            fulltext_path.write_text("", encoding="utf-8")

        chunk_rows = _chunk_rows(
            corpus_id=corpus_id,
            title=title,
            authors=item.get("authors") or [],
            text=fulltext,
            chunk_size=chunk_size,
        )
        _write_jsonl(chunks_path, chunk_rows)

        metadata = _metadata_payload(
            item=item,
            corpus_id=corpus_id,
            paper_dir=paper_dir,
            metadata_path=metadata_path,
            paper_md_path=paper_md_path,
            fulltext_path=fulltext_path,
            chunks_path=chunks_path,
            pdf_path=pdf_path,
            source_metadata_path=source_metadata_path,
            chunk_rows=chunk_rows,
            fulltext=fulltext,
        )
        _write_json(metadata_path, metadata)
        paper_md_path.write_text(
            _paper_markdown(metadata, source_metadata_path.parent.name, source_metadata_path),
            encoding="utf-8",
        )

        return {
            **item,
            "status": "downloaded" if fulltext else "downloaded_no_text",
            "reason": "" if fulltext else "PDF downloaded but text extraction returned empty output.",
            "corpus_id": corpus_id,
            "pdf_url": candidate_url,
            "resolved_url": last_url or candidate_url,
            "http_status": last_status,
            "paper_dir": str(paper_dir),
            "pdf_path": str(pdf_path),
            "metadata_path": str(metadata_path),
            "paper_md_path": str(paper_md_path),
            "fulltext_path": str(fulltext_path),
            "chunks_path": str(chunks_path),
            "chunk_count": len(chunk_rows),
            "fulltext_char_count": len(fulltext),
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
        }

    return {
        **item,
        "status": "failed",
        "reason": "; ".join(errors) if errors else "No ACS PDF endpoint succeeded.",
        "corpus_id": corpus_id,
        "pdf_url": url_templates[0].format(doi=doi) if url_templates else "",
        "resolved_url": last_url,
        "http_status": last_status,
        "paper_dir": str(paper_dir),
        "pdf_path": str(pdf_path),
        "metadata_path": str(metadata_path),
        "paper_md_path": str(paper_md_path),
        "fulltext_path": str(fulltext_path),
        "chunks_path": str(chunks_path),
        "chunk_count": 0,
        "fulltext_char_count": 0,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }


def hydrate_acs_fulltext(
    items_path: Path,
    query_output_dir: Path,
    external_library_dir: Path,
    chunk_size: int = 1800,
    delay: float = DEFAULT_ACS_DELAY,
    workers: int = DEFAULT_ACS_WORKERS,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cookie_file: Path | None = None,
    cookie_header: str = "",
    headers: dict[str, str] | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    url_templates: list[str] | None = None,
    skip_local_pdf: bool = True,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    source_items_path = items_path / "items.json" if items_path.is_dir() else items_path
    migrate_legacy_acs_fulltext_layout(query_output_dir, external_library_dir, progress=progress)
    payload = _load_payload(source_items_path)
    items = list(payload.get("items", []))
    if limit is not None:
        items = items[: max(0, int(limit))]

    query_slug = source_items_path.parent.name
    query_output_dir = acs_query_dir(query_output_dir, query_slug)
    library_papers_dir = external_library_papers_dir(external_library_dir)
    query_output_dir.mkdir(parents=True, exist_ok=True)
    external_library_dir.mkdir(parents=True, exist_ok=True)
    library_papers_dir.mkdir(parents=True, exist_ok=True)

    existing_records = _load_existing_records(external_library_dir)
    rate_limiter = _RequestRateLimiter(delay)
    headers = headers or {}
    url_templates = url_templates or list(DEFAULT_PDF_URL_TEMPLATES)

    results: list[dict | None] = [None] * len(items)
    seen_dois: set[str] = set()
    tasks: list[tuple[int, dict]] = []

    for index, item in enumerate(items, start=1):
        doi = (item.get("doi") or "").strip().lower()
        title = item.get("title") or ""
        if progress:
            label = doi or "no-doi"
            progress(f"[{index}/{len(items)}] Preparing ACS fulltext download for {label} | {title[:160]}")

        if not doi:
            results[index - 1] = {
                **item,
                "status": "failed",
                "reason": "Missing DOI.",
                "chunk_count": 0,
                "fulltext_char_count": 0,
            }
            continue

        if doi in seen_dois:
            results[index - 1] = {
                **item,
                "status": "duplicate_query_doi",
                "reason": "Duplicate DOI in the same metadata set.",
                "chunk_count": 0,
                "fulltext_char_count": 0,
            }
            continue
        seen_dois.add(doi)

        if skip_local_pdf and item.get("has_local_pdf"):
            results[index - 1] = {
                **item,
                "status": "skipped_local_zotero_pdf",
                "reason": "Skipped because Zotero already has a local PDF for this DOI.",
                "chunk_count": 0,
                "fulltext_char_count": 0,
            }
            continue

        existing = existing_records.get(doi)
        if existing:
            results[index - 1] = {
                **item,
                "status": "reused_existing",
                "reason": "Reused previously downloaded ACS PDF from the canonical library.",
                "corpus_id": existing.get("corpus_id") or _corpus_id(doi),
                "pdf_url": existing.get("pdf_url") or "",
                "resolved_url": existing.get("resolved_url") or "",
                "http_status": existing.get("http_status") or 200,
                "paper_dir": existing.get("paper_dir") or "",
                "pdf_path": existing.get("pdf_path") or "",
                "metadata_path": existing.get("metadata_path") or "",
                "paper_md_path": existing.get("paper_md_path") or "",
                "fulltext_path": existing.get("fulltext_path") or "",
                "chunks_path": existing.get("chunks_path") or "",
                "chunk_count": existing.get("chunk_count") or 0,
                "fulltext_char_count": existing.get("fulltext_char_count") or 0,
                "downloaded_at": existing.get("downloaded_at") or "",
            }
            continue

        tasks.append((index - 1, item))

    workers = max(1, int(workers))
    if tasks and progress:
        progress(f"Downloading {len(tasks)} ACS PDF(s) with {workers} worker(s)")

    if workers == 1:
        for result_index, item in tasks:
            if progress:
                progress(
                    f"[{result_index + 1}/{len(items)}] Downloading "
                    f"{item.get('doi') or 'no-doi'} | {(item.get('title') or '')[:160]}"
                )
            results[result_index] = _materialize_item(
                item=item,
                source_metadata_path=source_items_path,
                library_papers_dir=library_papers_dir,
                headers=headers,
                user_agent=user_agent,
                cookie_file=cookie_file,
                cookie_header=cookie_header,
                timeout=timeout,
                max_retries=max_retries,
                rate_limiter=rate_limiter,
                chunk_size=chunk_size,
                url_templates=url_templates,
            )
    else:
        future_map = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for result_index, item in tasks:
                if progress:
                    progress(
                        f"[{result_index + 1}/{len(items)}] Queueing download "
                        f"for {item.get('doi') or 'no-doi'} | {(item.get('title') or '')[:160]}"
                    )
                future = executor.submit(
                    _materialize_item,
                    item,
                    source_items_path,
                    library_papers_dir,
                    headers,
                    user_agent,
                    cookie_file,
                    cookie_header,
                    timeout,
                    max_retries,
                    rate_limiter,
                    chunk_size,
                    url_templates,
                )
                future_map[future] = result_index

            for future in as_completed(future_map):
                result_index = future_map[future]
                results[result_index] = future.result()
                if progress:
                    row = results[result_index] or {}
                    progress(
                        f"[{result_index + 1}/{len(items)}] Finished "
                        f"{row.get('doi') or 'no-doi'} | {(row.get('title') or '')[:160]} "
                        f"-> {row.get('status')}"
                    )

    final_rows = [row for row in results if row is not None]
    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source_items_path": str(source_items_path),
        "query": (payload.get("summary") or {}).get("query") or query_slug,
        "query_dir": str(query_output_dir),
        "provider": ACS_PROVIDER,
        "library_dir": str(external_library_dir),
        "external_library_dir": str(external_library_dir),
        "library_papers_dir": str(library_papers_dir),
        "rows_requested": len(items),
        "downloaded": sum(1 for row in final_rows if row["status"] == "downloaded"),
        "downloaded_no_text": sum(1 for row in final_rows if row["status"] == "downloaded_no_text"),
        "reused_existing": sum(1 for row in final_rows if row["status"] == "reused_existing"),
        "skipped_local_zotero_pdf": sum(1 for row in final_rows if row["status"] == "skipped_local_zotero_pdf"),
        "failed": sum(1 for row in final_rows if row["status"] == "failed"),
        "workers": workers,
        "delay_seconds": delay,
        "timeout_seconds": timeout,
        "max_retries": max_retries,
        "skip_local_pdf": bool(skip_local_pdf),
        "url_templates": url_templates,
        "cookie_file": str(cookie_file) if cookie_file else "",
        "has_cookie_header": bool(cookie_header),
    }
    _write_json(query_output_dir / "summary.json", summary)
    _write_jsonl(query_output_dir / "items.jsonl", final_rows)
    _write_json(query_output_dir / "items.json", {"summary": summary, "items": final_rows})
    if progress:
        progress(f"Wrote ACS fulltext manifest to {query_output_dir}")
    return {"query_dir": str(query_output_dir), "summary": summary}
