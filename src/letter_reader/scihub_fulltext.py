from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .acs_fulltext import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    _RequestRateLimiter,
    _chunk_rows,
    _citation,
    _doi_slug,
    _extract_pdf_text,
    _load_existing_records,
    _load_payload,
    _write_json,
    _write_jsonl,
    external_library_papers_dir,
)
from .metadata_collect import infer_provider
from .record_schema import materialized_corpus_id, normalize_record_envelope


SCIHUB_PROVIDER = "scihub"
DOWNLOADED_STATUSES = {"downloaded", "reused_existing", "downloaded_no_text"}

SCIHUB_MIRRORS = [
    "https://sci-hub.hkvisa.net",
    "https://sci-hub.mksa.top",
    "https://sci-hub.ren",
    "https://sci-hub.se",
    "https://sci-hub.st",
    "https://sci-hub.ee",
]


def _source_provider(item: dict) -> str:
    provider = str(item.get("provider") or "").strip().lower()
    if provider and provider != SCIHUB_PROVIDER:
        return provider

    inferred = str(
        infer_provider(
            str(item.get("doi") or ""),
            str(item.get("publisher") or ""),
            str(item.get("url") or item.get("landing_page_url") or item.get("doi_url") or ""),
        )
        or ""
    ).strip().lower()
    if inferred and inferred != SCIHUB_PROVIDER:
        return inferred

    return provider or "external"


def _download_source(provider: str) -> str:
    slug = str(provider or "").strip().lower() or "external"
    return f"{slug}_downloaded"


def _download_via(item: dict) -> str:
    value = str(item.get("download_via") or SCIHUB_PROVIDER).strip().lower()
    return value or SCIHUB_PROVIDER


def _provider_label(provider: str, publisher: str = "") -> str:
    text = str(publisher or "").strip()
    if text:
        return text
    slug = str(provider or "").strip()
    if not slug:
        return "External"
    return slug.replace("-", " ")


def _corpus_id_for_item(item: dict, provider: str) -> str:
    return materialized_corpus_id(
        provider=provider,
        doi=str(item.get("doi") or ""),
        title=str(item.get("title") or ""),
        journal=str(item.get("journal") or ""),
        year=str(item.get("year") or ""),
        url=str(item.get("url") or item.get("landing_page_url") or item.get("doi_url") or ""),
        fallback_id=str(item.get("corpus_id") or ""),
    )


def _extract_pdf_url_from_html(html: str) -> str | None:
    """Extract PDF URL from a Sci-Hub landing page."""
    # iframe src
    m = re.search(r'<iframe[^>]+src=["\']([^"\']+\.pdf[^"\']*)["\']', html, re.IGNORECASE)
    if m:
        return m.group(1).split("#")[0]
    # embed src
    m = re.search(r'<embed[^>]+src=["\']([^"\']+\.pdf[^"\']*)["\']', html, re.IGNORECASE)
    if m:
        return m.group(1).split("#")[0]
    # onclick with location.href
    for match in re.finditer(r"location\.href=['\"]([^'\"]+\.pdf[^'\"]*)['\"]", html.replace("\\/", "/")):
        return match.group(1).split("#")[0]
    # regex fallback: any PDF URL
    for match in re.findall(r'((?:https?:)?//[^\s"\'<>]+\.pdf)', html):
        url = match if match.startswith("http") else "https:" + match
        return url.split("#")[0]
    return None


def _normalize_pdf_url(raw_url: str) -> str:
    if not raw_url:
        return ""
    if raw_url.startswith("//"):
        return "https:" + raw_url
    return raw_url


def _fetch_scihub_pdf_url(
    doi: str,
    mirrors: list[str],
    timeout: int,
    rate_limiter: _RequestRateLimiter | None = None,
) -> tuple[str | None, str | None, list[str]]:
    """Try each Sci-Hub mirror to find a PDF URL for the given DOI.

    Returns (pdf_url, mirror_used, errors).
    """
    errors: list[str] = []
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
    }
    for mirror in mirrors:
        if rate_limiter:
            rate_limiter.wait()
        url = f"{mirror}/{doi}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                body = response.read()
                if len(body) < 1000:
                    errors.append(f"{mirror} -> response too short ({len(body)} bytes)")
                    continue
                html = body.decode("utf-8", errors="ignore")
                pdf_url = _extract_pdf_url_from_html(html)
                if pdf_url:
                    return _normalize_pdf_url(pdf_url), mirror, errors
                errors.append(f"{mirror} -> no PDF link found in landing page")
        except urllib.error.HTTPError as exc:
            errors.append(f"{mirror} -> HTTP {exc.code}")
        except urllib.error.URLError as exc:
            errors.append(f"{mirror} -> URL error: {exc.reason}")
        except Exception as exc:
            errors.append(f"{mirror} -> {type(exc).__name__}: {exc}")
    return None, None, errors


def _download_scihub_pdf(
    pdf_url: str,
    timeout: int,
    max_retries: int,
    rate_limiter: _RequestRateLimiter | None = None,
) -> tuple[bytes, int]:
    """Download the actual PDF bytes from the resolved Sci-Hub PDF URL."""
    download_url = pdf_url
    if "?download=true" not in download_url:
        download_url = pdf_url + "?download=true"

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.5",
    }
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        if rate_limiter:
            rate_limiter.wait()
        request = urllib.request.Request(download_url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                body = response.read()
                return body, response.status
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= max_retries:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt >= max_retries:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))
    if last_error:
        raise last_error
    raise RuntimeError("Unexpected download failure without an exception.")


def _materialized_paths(paper_dir: Path, source_metadata_path: Path) -> dict[str, str]:
    return {
        "paper_dir": str(paper_dir),
        "metadata_json": str(paper_dir / "metadata.json"),
        "paper_md": str(paper_dir / "paper.md"),
        "fulltext_txt": str(paper_dir / "fulltext.txt"),
        "chunks_jsonl": str(paper_dir / "chunks.jsonl"),
        "primary_attachment": "",
        "source_attachment": str(paper_dir / "source.pdf"),
        "source_metadata_json": str(source_metadata_path),
    }


def _paper_markdown(metadata: dict, source_query: str, source_metadata_path: Path) -> str:
    provider = str(metadata.get("provider") or "external").strip().lower() or "external"
    provider_label = _provider_label(
        provider,
        str(((metadata.get("source_record") or {}).get("publisher") or "")).strip(),
    )
    download_via = str(metadata.get("download_via") or SCIHUB_PROVIDER).strip().lower() or SCIHUB_PROVIDER
    lines = [
        f"# {metadata['title'] or metadata['doi'] or metadata['corpus_id']}",
        "",
        f"- Corpus ID: `{metadata['corpus_id']}`",
        f"- Source: `{metadata.get('source') or _download_source(provider)}`",
        f"- Provider: `{provider}`",
        f"- Downloaded Via: `{download_via}`",
        f"- Query Folder: `{source_query}`",
        f"- DOI: `{metadata['doi'] or 'n/a'}`",
        f"- Date: `{metadata['date'] or 'unknown'}`",
        f"- Year: `{metadata['year'] or 'unknown'}`",
        f"- Journal: `{metadata['publication_title'] or provider_label}`",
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
    lines.extend([
        "## Retrieval Notes",
        "",
        "- This record keeps the publisher/provider as the original source metadata.",
        "- `download_via` records that the PDF was retrieved through Sci-Hub.",
        "- `fulltext.txt` contains extracted text from the downloaded PDF.",
        "- `chunks.jsonl` stores stable chunk ids plus line and character spans into `fulltext.txt`.",
        "",
    ])
    return "\n".join(lines).rstrip() + "\n"


def _metadata_payload(
    item: dict,
    corpus_id: str,
    paper_dir: Path,
    source_metadata_path: Path,
    chunk_rows_list: list[dict],
    fulltext: str,
) -> dict:
    provider = _source_provider(item)
    provider_label = _provider_label(provider, str(item.get("publisher") or ""))
    download_via = _download_via(item)
    paths = _materialized_paths(paper_dir, source_metadata_path)
    payload = {
        "corpus_id": corpus_id,
        "source": _download_source(provider),
        "provider": provider,
        "download_via": download_via,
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
        "publication_title": item.get("journal") or provider_label,
        "url": item.get("url") or "",
        "extra": "",
        "date_added": datetime.now(timezone.utc).isoformat(),
        "date_modified": datetime.now(timezone.utc).isoformat(),
        "authors": item.get("authors") or [],
        "creators": [],
        "tags": [],
        "collections": [f"{provider_label} Imported / {source_metadata_path.parent.name}"],
        "notes": [],
        "annotations": [],
        "attachments": [
            {
                "attachment_key": "",
                "content_type": "application/pdf",
                "link_mode": 0,
                "zotero_path": "",
                "source_path": paths["source_attachment"],
                "cache_path": "",
                "is_primary": True,
                "linked_name": "",
                "fulltext_chars": len(fulltext),
            }
        ],
        "paths": paths,
        "stats": {
            "fulltext_char_count": len(fulltext),
            "fulltext_word_count": len(fulltext.split()),
            "chunk_count": len(chunk_rows_list),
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
            "download_via": download_via,
            "zotero_item_id": item.get("zotero_item_id"),
            "zotero_key": item.get("zotero_key") or "",
        },
    }
    return normalize_record_envelope(
        payload,
        availability="fulltext",
        source=_download_source(provider),
        provider=provider,
        download_via=download_via,
        provenance={
            "stage": "fetch",
            "query": item.get("query") or "",
            "source_metadata_json": str(source_metadata_path),
            "in_zotero": bool(item.get("in_zotero")),
            "has_local_pdf": bool(item.get("has_local_pdf")),
        },
        fallback_id=corpus_id,
    )


def _materialize_scihub_item(
    item: dict,
    source_metadata_path: Path,
    library_papers_dir: Path,
    timeout: int,
    max_retries: int,
    rate_limiter: _RequestRateLimiter,
    chunk_size: int,
    mirrors: list[str],
) -> dict:
    doi = (item.get("doi") or "").strip().lower()
    title = item.get("title") or ""
    provider = _source_provider(item)
    download_via = _download_via(item)
    corpus_id = _corpus_id_for_item(item, provider)
    paper_dir = library_papers_dir / _doi_slug(doi or title or corpus_id)

    pdf_path = paper_dir / "source.pdf"
    metadata_path = paper_dir / "metadata.json"
    paper_md_path = paper_dir / "paper.md"
    fulltext_path = paper_dir / "fulltext.txt"
    chunks_path = paper_dir / "chunks.jsonl"

    if not doi:
        return {
            **item,
            "provider": provider,
            "download_via": download_via,
            "status": "failed",
            "reason": "Missing DOI — Sci-Hub requires a DOI to locate the paper.",
            "corpus_id": corpus_id,
            "pdf_url": "",
            "resolved_url": "",
            "http_status": 0,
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

    pdf_url, mirror_used, lookup_errors = _fetch_scihub_pdf_url(
        doi=doi,
        mirrors=mirrors,
        timeout=timeout,
        rate_limiter=rate_limiter,
    )

    if not pdf_url:
        return {
            **item,
            "provider": provider,
            "download_via": download_via,
            "status": "failed",
            "reason": "; ".join(lookup_errors) if lookup_errors else "No Sci-Hub mirror returned a PDF link.",
            "corpus_id": corpus_id,
            "pdf_url": "",
            "resolved_url": "",
            "http_status": 0,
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

    try:
        body, http_status = _download_scihub_pdf(
            pdf_url=pdf_url,
            timeout=timeout,
            max_retries=max_retries,
            rate_limiter=rate_limiter,
        )
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        reason = f"{pdf_url} -> {exc}"
        return {
            **item,
            "provider": provider,
            "download_via": download_via,
            "status": "failed",
            "reason": reason,
            "corpus_id": corpus_id,
            "pdf_url": pdf_url,
            "resolved_url": pdf_url,
            "http_status": getattr(exc, "code", 0),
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

    if not body or not body.startswith(b"%PDF"):
        return {
            **item,
            "provider": provider,
            "download_via": download_via,
            "status": "failed",
            "reason": f"{pdf_url} -> response does not look like a PDF ({len(body)} bytes)",
            "corpus_id": corpus_id,
            "pdf_url": pdf_url,
            "resolved_url": pdf_url,
            "http_status": http_status,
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

    paper_dir.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(body)
    fulltext = _extract_pdf_text(pdf_path)
    fulltext_path.write_text((fulltext + "\n") if fulltext else "", encoding="utf-8")

    chunks = _chunk_rows(
        corpus_id=corpus_id,
        title=title,
        authors=item.get("authors") or [],
        text=fulltext,
        chunk_size=chunk_size,
    )
    _write_jsonl(chunks_path, chunks)

    metadata = _metadata_payload(
        item=item,
        corpus_id=corpus_id,
        paper_dir=paper_dir,
        source_metadata_path=source_metadata_path,
        chunk_rows_list=chunks,
        fulltext=fulltext,
    )
    _write_json(metadata_path, metadata)
    paper_md_path.write_text(
        _paper_markdown(metadata, source_metadata_path.parent.name, source_metadata_path),
        encoding="utf-8",
    )

    return {
        **item,
        "provider": provider,
        "download_via": download_via,
        "status": "downloaded" if fulltext else "downloaded_no_text",
        "reason": "" if fulltext else "PDF downloaded but text extraction returned empty output.",
        "corpus_id": corpus_id,
        "pdf_url": pdf_url,
        "resolved_url": pdf_url,
        "http_status": http_status,
        "paper_dir": str(paper_dir),
        "pdf_path": str(pdf_path),
        "metadata_path": str(metadata_path),
        "paper_md_path": str(paper_md_path),
        "fulltext_path": str(fulltext_path),
        "chunks_path": str(chunks_path),
        "chunk_count": len(chunks),
        "fulltext_char_count": len(fulltext),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }


def hydrate_scihub_fulltext(
    items_path: Path,
    query_output_dir: Path,
    external_library_dir: Path,
    chunk_size: int = 1800,
    delay: float = 3.0,
    workers: int = 1,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    skip_local_pdf: bool = True,
    limit: int | None = None,
    mirrors: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
    # Accept and ignore these kwargs so the common hydrate dispatch works
    cookie_file: Path | None = None,
    cookie_header: str = "",
    headers: dict[str, str] | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict:
    source_items_path = items_path / "items.json" if items_path.is_dir() else items_path
    payload = _load_payload(source_items_path)
    items = list(payload.get("items", []))
    if limit is not None:
        items = items[: max(0, int(limit))]

    query_slug = source_items_path.parent.name
    query_output_dir = query_output_dir / query_slug
    library_papers_dir = external_library_papers_dir(external_library_dir)
    query_output_dir.mkdir(parents=True, exist_ok=True)
    external_library_dir.mkdir(parents=True, exist_ok=True)
    library_papers_dir.mkdir(parents=True, exist_ok=True)

    existing_records = _load_existing_records(external_library_dir)
    rate_limiter = _RequestRateLimiter(delay)
    mirrors = mirrors or list(SCIHUB_MIRRORS)

    results: list[dict | None] = [None] * len(items)
    seen_dois: set[str] = set()
    tasks: list[tuple[int, dict]] = []

    for index, item in enumerate(items, start=1):
        doi = (item.get("doi") or "").strip().lower()
        title = item.get("title") or ""
        provider = _source_provider(item)
        download_via = _download_via(item)
        if progress:
            label = doi or "no-doi"
            progress(f"[{index}/{len(items)}] Preparing Sci-Hub fulltext download for {label} | {title[:160]}")

        if not doi:
            results[index - 1] = {
                **item,
                "provider": provider,
                "download_via": download_via,
                "status": "failed",
                "reason": "Missing DOI — Sci-Hub requires a DOI.",
                "chunk_count": 0,
                "fulltext_char_count": 0,
            }
            continue

        if doi in seen_dois:
            results[index - 1] = {
                **item,
                "provider": provider,
                "download_via": download_via,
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
                "provider": provider,
                "download_via": download_via,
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
                "provider": provider,
                "download_via": download_via,
                "status": "reused_existing",
                "reason": "Reused previously downloaded PDF from the canonical library.",
                "corpus_id": existing.get("corpus_id") or _corpus_id_for_item(item, provider),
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
        progress(f"Downloading {len(tasks)} PDF(s) via Sci-Hub with {workers} worker(s)")

    if workers == 1:
        for result_index, item in tasks:
            if progress:
                progress(
                    f"[{result_index + 1}/{len(items)}] Downloading via Sci-Hub "
                    f"{item.get('doi') or 'no-doi'} | {(item.get('title') or '')[:160]}"
                )
            results[result_index] = _materialize_scihub_item(
                item=item,
                source_metadata_path=source_items_path,
                library_papers_dir=library_papers_dir,
                timeout=timeout,
                max_retries=max_retries,
                rate_limiter=rate_limiter,
                chunk_size=chunk_size,
                mirrors=mirrors,
            )
    else:
        future_map = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for result_index, item in tasks:
                if progress:
                    progress(
                        f"[{result_index + 1}/{len(items)}] Queueing Sci-Hub download "
                        f"for {item.get('doi') or 'no-doi'} | {(item.get('title') or '')[:160]}"
                    )
                future = executor.submit(
                    _materialize_scihub_item,
                    item,
                    source_items_path,
                    library_papers_dir,
                    timeout,
                    max_retries,
                    rate_limiter,
                    chunk_size,
                    mirrors,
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
        "provider": SCIHUB_PROVIDER,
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
        "mirrors": mirrors,
    }
    _write_json(query_output_dir / "summary.json", summary)
    _write_jsonl(query_output_dir / "items.jsonl", final_rows)
    _write_json(query_output_dir / "items.json", {"summary": summary, "items": final_rows})
    if progress:
        progress(f"Wrote Sci-Hub fulltext manifest to {query_output_dir}")
    return {"query_dir": str(query_output_dir), "summary": summary}
