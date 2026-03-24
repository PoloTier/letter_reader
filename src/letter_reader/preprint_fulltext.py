from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import re
import urllib.error
import urllib.parse
from collections.abc import Callable
from datetime import datetime, timezone
from html import unescape
from pathlib import Path

from .acs_fulltext import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    _RequestRateLimiter,
    _build_opener,
    _chunk_rows,
    _citation,
    _doi_slug,
    _download_bytes,
    _extract_pdf_text,
    _load_existing_records,
    _load_payload,
    _looks_like_pdf,
    _write_json,
    _write_jsonl,
    external_library_papers_dir,
)
from .record_schema import normalize_record_envelope


ARXIV_PROVIDER = "arxiv"
CHEMRXIV_PROVIDER = "chemrxiv"
DOWNLOADED_STATUSES = {"downloaded", "reused_existing", "downloaded_no_text"}
PROVIDER_LABELS = {
    ARXIV_PROVIDER: "arXiv",
    CHEMRXIV_PROVIDER: "ChemRxiv",
}


def _provider_label(provider: str) -> str:
    return PROVIDER_LABELS.get(provider, provider)


def _provider_corpus_id(provider: str, key: str) -> str:
    return f"{provider}-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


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
    provider = metadata.get("provider") or "external"
    provider_label = _provider_label(provider)
    lines = [
        f"# {metadata['title'] or metadata['doi'] or metadata['corpus_id']}",
        "",
        f"- Corpus ID: `{metadata['corpus_id']}`",
        f"- Source: `{metadata.get('source') or f'{provider}_downloaded'}`",
        f"- Provider: `{provider}`",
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

    lines.extend(
        [
            "## Retrieval Notes",
            "",
            f"- This record was downloaded from {provider_label} and imported as external full text.",
            "- `fulltext.txt` contains extracted text from the downloaded PDF.",
            "- `chunks.jsonl` stores stable chunk ids plus line and character spans into `fulltext.txt`.",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _metadata_payload(
    item: dict,
    provider: str,
    corpus_id: str,
    paper_dir: Path,
    source_metadata_path: Path,
    chunk_rows: list[dict],
    fulltext: str,
) -> dict:
    provider_label = _provider_label(provider)
    paths = _materialized_paths(paper_dir, source_metadata_path)
    payload = {
        "corpus_id": corpus_id,
        "source": f"{provider}_downloaded",
        "provider": provider,
        "download_via": provider,
        "library_id": 0,
        "parent_item_id": 0,
        "zotero_parent_key": "",
        "item_type": item.get("type") or "preprint",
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
        source=f"{provider}_downloaded",
        provider=provider,
        download_via=provider,
        provenance={
            "stage": "fetch",
            "query": item.get("query") or "",
            "source_metadata_json": str(source_metadata_path),
            "in_zotero": bool(item.get("in_zotero")),
            "has_local_pdf": bool(item.get("has_local_pdf")),
        },
        fallback_id=corpus_id,
    )


def _arxiv_id_from_item(item: dict) -> str:
    doi = str(item.get("doi") or "").strip()
    lowered = doi.lower()
    prefix = "10.48550/arxiv."
    if lowered.startswith(prefix):
        return doi[len(prefix):]

    for raw_url in [
        item.get("url"),
        item.get("landing_page_url"),
        item.get("doi_url"),
        item.get("resolved_url"),
    ]:
        if not raw_url:
            continue
        parsed = urllib.parse.urlsplit(str(raw_url))
        host = parsed.netloc.lower().strip()
        path = parsed.path.strip("/")
        if host not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            continue
        if path.startswith("abs/"):
            return path[4:]
        if path.startswith("pdf/"):
            value = path[4:]
            return value[:-4] if value.endswith(".pdf") else value
    return ""


def _arxiv_candidate_urls(item: dict) -> tuple[list[str], list[str]]:
    arxiv_id = _arxiv_id_from_item(item)
    if not arxiv_id:
        return [], ["Could not infer an arXiv identifier from DOI or URL."]
    return [
        f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        f"https://arxiv.org/pdf/{arxiv_id}",
    ], []


def _chemrxiv_landing_urls(item: dict) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in [
        item.get("url"),
        item.get("landing_page_url"),
        item.get("doi_url"),
        f"https://doi.org/{(item.get('doi') or '').strip().lower()}" if item.get("doi") else "",
    ]:
        value = str(candidate or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _extract_chemrxiv_pdf_links(html: str, base_url: str) -> list[str]:
    normalized = unescape((html or "").replace("\\/", "/"))
    patterns = [
        r"https://chemrxiv\.org/engage/api-gateway/chemrxiv/assets[^\"'<>\\s]+\.pdf(?:\\?[^\"'<>\\s]+)?",
        r"/engage/api-gateway/chemrxiv/assets[^\"'<>\\s]+\.pdf(?:\\?[^\"'<>\\s]+)?",
        r"https://[^\"'<>\\s]+\.pdf(?:\\?[^\"'<>\\s]+)?",
        r"/[^\"'<>\\s]+\.pdf(?:\\?[^\"'<>\\s]+)?",
    ]
    collected: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        for match in re.finditer(pattern, normalized, flags=re.IGNORECASE):
            raw = match.group(0)
            resolved = urllib.parse.urljoin(base_url, raw)
            parsed = urllib.parse.urlsplit(resolved)
            host = parsed.netloc.lower().strip()
            if host not in {"chemrxiv.org", "www.chemrxiv.org"}:
                continue
            if ".pdf" not in parsed.path.lower():
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            collected.append(resolved)
    return collected


def _chemrxiv_access_hint(url: str, status: int, resolved_url: str, content_type: str) -> str:
    lowered_url = (resolved_url or "").lower()
    lowered_type = (content_type or "").lower()
    if status == 403:
        return (
            f"{url} -> ChemRxiv returned HTTP 403. "
            "The site may be blocking non-browser requests. "
            "Try --curl-file or --cookie-file with a browser-authenticated session."
        )
    if "text/html" in lowered_type and "chemrxiv.org" in lowered_url:
        return (
            f"{url} -> ChemRxiv returned HTML instead of PDF at {resolved_url}. "
            "The site may require a browser-authenticated request."
        )
    return ""


def _chemrxiv_candidate_urls(
    item: dict,
    headers: dict[str, str],
    user_agent: str,
    cookie_file: Path | None,
    cookie_header: str,
    timeout: int,
    max_retries: int,
    rate_limiter: _RequestRateLimiter,
) -> tuple[list[str], list[str]]:
    opener = _build_opener(cookie_file)
    landing_headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    landing_headers.update(headers)
    if cookie_header:
        landing_headers["Cookie"] = cookie_header

    errors: list[str] = []
    for landing_url in _chemrxiv_landing_urls(item):
        try:
            body, response_headers, http_status, resolved_url = _download_bytes(
                url=landing_url,
                headers=landing_headers,
                opener=opener,
                timeout=timeout,
                max_retries=max_retries,
                rate_limiter=rate_limiter,
            )
        except urllib.error.HTTPError as exc:
            errors.append(_chemrxiv_access_hint(landing_url, exc.code, landing_url, ""))
            continue
        except urllib.error.URLError as exc:
            errors.append(f"{landing_url} -> URL error: {exc.reason}")
            continue

        if _looks_like_pdf(body, response_headers):
            return [resolved_url or landing_url], errors

        html = body.decode("utf-8", errors="ignore")
        pdf_urls = _extract_chemrxiv_pdf_links(html, resolved_url or landing_url)
        if pdf_urls:
            return pdf_urls, errors

        content_type = response_headers.get("content-type", "")
        hint = _chemrxiv_access_hint(landing_url, http_status, resolved_url, content_type)
        if hint:
            errors.append(hint)
        else:
            errors.append(f"{landing_url} -> no ChemRxiv PDF link found in landing page.")

    return [], errors


def _materialize_preprint_item(
    item: dict,
    provider: str,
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
    candidate_urls: list[str],
    candidate_errors: list[str],
) -> dict:
    doi = (item.get("doi") or "").strip().lower()
    title = item.get("title") or ""
    identity = doi or item.get("url") or title
    corpus_id = _provider_corpus_id(provider, identity)
    paper_dir = library_papers_dir / _doi_slug(doi or title or corpus_id)
    pdf_path = paper_dir / "source.pdf"
    metadata_path = paper_dir / "metadata.json"
    paper_md_path = paper_dir / "paper.md"
    fulltext_path = paper_dir / "fulltext.txt"
    chunks_path = paper_dir / "chunks.jsonl"

    opener = _build_opener(cookie_file)
    request_headers = {
        "User-Agent": user_agent,
        "Accept": "application/pdf,application/octet-stream;q=0.9,text/html;q=0.8,*/*;q=0.5",
    }
    if item.get("url"):
        request_headers["Referer"] = str(item.get("url"))
    request_headers.update(headers)
    if cookie_header:
        request_headers["Cookie"] = cookie_header

    errors = list(candidate_errors)
    last_status = 0
    last_url = ""

    for candidate_url in candidate_urls:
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
            if provider == CHEMRXIV_PROVIDER:
                errors.append(_chemrxiv_access_hint(candidate_url, exc.code, candidate_url, ""))
            else:
                errors.append(f"{candidate_url} -> HTTP {exc.code}")
            last_status = exc.code
            continue
        except urllib.error.URLError as exc:
            errors.append(f"{candidate_url} -> URL error: {exc.reason}")
            continue

        if not _looks_like_pdf(body, response_headers):
            content_type = response_headers.get("content-type", "")
            if provider == CHEMRXIV_PROVIDER:
                hint = _chemrxiv_access_hint(candidate_url, last_status, last_url, content_type)
                if hint:
                    errors.append(hint)
                else:
                    errors.append(f"{candidate_url} -> unexpected content-type: {content_type or 'unknown'}")
            else:
                errors.append(f"{candidate_url} -> unexpected content-type: {content_type or 'unknown'}")
            continue

        paper_dir.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(body)
        fulltext = _extract_pdf_text(pdf_path)
        fulltext_path.write_text((fulltext + "\n") if fulltext else "", encoding="utf-8")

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
            provider=provider,
            corpus_id=corpus_id,
            paper_dir=paper_dir,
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
        "reason": "; ".join(error for error in errors if error) or f"No {provider} PDF endpoint succeeded.",
        "corpus_id": corpus_id,
        "pdf_url": candidate_urls[0] if candidate_urls else "",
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


def _hydrate_preprint_fulltext(
    *,
    provider: str,
    items_path: Path,
    query_output_dir: Path,
    external_library_dir: Path,
    chunk_size: int,
    delay: float,
    workers: int,
    timeout: int,
    max_retries: int,
    cookie_file: Path | None,
    cookie_header: str,
    headers: dict[str, str] | None,
    user_agent: str,
    skip_local_pdf: bool,
    limit: int | None,
    progress: Callable[[str], None] | None,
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
    headers = headers or {}

    results: list[dict | None] = [None] * len(items)
    seen_keys: set[str] = set()
    tasks: list[tuple[int, dict, list[str], list[str]]] = []
    provider_label = _provider_label(provider)

    for index, item in enumerate(items, start=1):
        doi = (item.get("doi") or "").strip().lower()
        title = item.get("title") or ""
        identity = doi or str(item.get("url") or title).strip()
        if progress:
            progress(f"[{index}/{len(items)}] Preparing {provider_label} fulltext download for {doi or identity or 'no-id'} | {title[:160]}")

        if not identity:
            results[index - 1] = {
                **item,
                "status": "failed",
                "reason": f"Missing DOI/URL for {provider_label} record.",
                "chunk_count": 0,
                "fulltext_char_count": 0,
            }
            continue

        if identity in seen_keys:
            results[index - 1] = {
                **item,
                "status": "duplicate_query_doi",
                "reason": "Duplicate identifier in the same metadata set.",
                "chunk_count": 0,
                "fulltext_char_count": 0,
            }
            continue
        seen_keys.add(identity)

        if skip_local_pdf and item.get("has_local_pdf"):
            results[index - 1] = {
                **item,
                "status": "skipped_local_zotero_pdf",
                "reason": "Skipped because Zotero already has a local PDF for this record.",
                "chunk_count": 0,
                "fulltext_char_count": 0,
            }
            continue

        if doi:
            existing = existing_records.get(doi)
            if existing:
                results[index - 1] = {
                    **item,
                    "status": "reused_existing",
                    "reason": f"Reused previously downloaded {provider_label} PDF from the canonical library.",
                    "corpus_id": existing.get("corpus_id") or _provider_corpus_id(provider, doi),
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

        if provider == ARXIV_PROVIDER:
            candidate_urls, candidate_errors = _arxiv_candidate_urls(item)
        else:
            candidate_urls, candidate_errors = _chemrxiv_candidate_urls(
                item=item,
                headers=headers,
                user_agent=user_agent,
                cookie_file=cookie_file,
                cookie_header=cookie_header,
                timeout=timeout,
                max_retries=max_retries,
                rate_limiter=rate_limiter,
            )
        tasks.append((index - 1, item, candidate_urls, candidate_errors))

    workers = max(1, int(workers))
    if tasks and progress:
        progress(f"Downloading {len(tasks)} {provider_label} PDF(s) with {workers} worker(s)")

    if workers == 1:
        for result_index, item, candidate_urls, candidate_errors in tasks:
            if progress:
                progress(
                    f"[{result_index + 1}/{len(items)}] Downloading "
                    f"{item.get('doi') or item.get('url') or 'no-id'} | {(item.get('title') or '')[:160]}"
                )
            results[result_index] = _materialize_preprint_item(
                item=item,
                provider=provider,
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
                candidate_urls=candidate_urls,
                candidate_errors=candidate_errors,
            )
    else:
        future_map = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for result_index, item, candidate_urls, candidate_errors in tasks:
                if progress:
                    progress(
                        f"[{result_index + 1}/{len(items)}] Queueing download "
                        f"for {item.get('doi') or item.get('url') or 'no-id'} | {(item.get('title') or '')[:160]}"
                    )
                future = executor.submit(
                    _materialize_preprint_item,
                    item,
                    provider,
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
                    candidate_urls,
                    candidate_errors,
                )
                future_map[future] = result_index

            for future in as_completed(future_map):
                result_index = future_map[future]
                results[result_index] = future.result()
                if progress:
                    row = results[result_index] or {}
                    progress(
                        f"[{result_index + 1}/{len(items)}] Finished "
                        f"{row.get('doi') or row.get('url') or 'no-id'} | {(row.get('title') or '')[:160]} "
                        f"-> {row.get('status')}"
                    )

    final_rows = [row for row in results if row is not None]
    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source_items_path": str(source_items_path),
        "query": (payload.get("summary") or {}).get("query") or query_slug,
        "query_dir": str(query_output_dir),
        "provider": provider,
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
        "cookie_file": str(cookie_file) if cookie_file else "",
        "has_cookie_header": bool(cookie_header),
    }
    _write_json(query_output_dir / "summary.json", summary)
    _write_jsonl(query_output_dir / "items.jsonl", final_rows)
    _write_json(query_output_dir / "items.json", {"summary": summary, "items": final_rows})
    if progress:
        progress(f"Wrote {provider_label} fulltext manifest to {query_output_dir}")
    return {"query_dir": str(query_output_dir), "summary": summary}


def hydrate_arxiv_fulltext(
    items_path: Path,
    query_output_dir: Path,
    external_library_dir: Path,
    chunk_size: int = 1800,
    delay: float = 0.5,
    workers: int = 2,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cookie_file: Path | None = None,
    cookie_header: str = "",
    headers: dict[str, str] | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    skip_local_pdf: bool = True,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    return _hydrate_preprint_fulltext(
        provider=ARXIV_PROVIDER,
        items_path=items_path,
        query_output_dir=query_output_dir,
        external_library_dir=external_library_dir,
        chunk_size=chunk_size,
        delay=delay,
        workers=workers,
        timeout=timeout,
        max_retries=max_retries,
        cookie_file=cookie_file,
        cookie_header=cookie_header,
        headers=headers,
        user_agent=user_agent,
        skip_local_pdf=skip_local_pdf,
        limit=limit,
        progress=progress,
    )


def hydrate_chemrxiv_fulltext(
    items_path: Path,
    query_output_dir: Path,
    external_library_dir: Path,
    chunk_size: int = 1800,
    delay: float = 2.0,
    workers: int = 1,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cookie_file: Path | None = None,
    cookie_header: str = "",
    headers: dict[str, str] | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    skip_local_pdf: bool = True,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    return _hydrate_preprint_fulltext(
        provider=CHEMRXIV_PROVIDER,
        items_path=items_path,
        query_output_dir=query_output_dir,
        external_library_dir=external_library_dir,
        chunk_size=chunk_size,
        delay=delay,
        workers=workers,
        timeout=timeout,
        max_retries=max_retries,
        cookie_file=cookie_file,
        cookie_header=cookie_header,
        headers=headers,
        user_agent=user_agent,
        skip_local_pdf=skip_local_pdf,
        limit=limit,
        progress=progress,
    )
