from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import urllib.parse
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .acs_metadata import (
    CROSSREF_BASE,
    DEFAULT_CROSSREF_DELAY,
    DEFAULT_MAILTO,
    DEFAULT_OPENALEX_DELAY,
    DEFAULT_OPENALEX_WORKERS,
    _RequestRateLimiter,
    _crossref_authors,
    _crossref_date,
    _is_excluded_crossref_item,
    _lookup_openalex_record,
    _request_json,
    _write_json,
    _write_jsonl,
    _zotero_doi_status,
)
from .record_schema import canonical_paper_key, normalize_record_envelope
from .source_layout import metadata_query_dir
from .text import extract_year, html_to_text, slugify


SUPPORTED_DOWNLOAD_PROVIDERS = {"acs", "arxiv", "chemrxiv", "scihub"}
HYDRATION_RESULT_FIELDS = (
    "status",
    "reason",
    "download_via",
    "corpus_id",
    "pdf_url",
    "resolved_url",
    "http_status",
    "paper_dir",
    "pdf_path",
    "metadata_path",
    "paper_md_path",
    "fulltext_path",
    "chunks_path",
    "chunk_count",
    "fulltext_char_count",
    "downloaded_at",
)

PROVIDER_RULES = [
    {
        "name": "chemrxiv",
        "doi_prefixes": ["10.26434/chemrxiv"],
        "publisher_terms": ["chemrxiv"],
        "domain_terms": ["chemrxiv.org"],
    },
    {
        "name": "arxiv",
        "doi_prefixes": ["10.48550/arxiv."],
        "publisher_terms": ["arxiv"],
        "domain_terms": ["arxiv.org", "export.arxiv.org"],
    },
    {
        "name": "acs",
        "doi_prefixes": ["10.1021"],
        "publisher_terms": ["american chemical society"],
        "domain_terms": ["pubs.acs.org"],
    },
    {
        "name": "aip",
        "doi_prefixes": ["10.1063"],
        "publisher_terms": ["aip publishing", "american institute of physics"],
        "domain_terms": ["pubs.aip.org", "aip.scitation.org", "scitation.org"],
    },
    {
        "name": "aps",
        "doi_prefixes": ["10.1103"],
        "publisher_terms": ["american physical society"],
        "domain_terms": ["journals.aps.org", "link.aps.org"],
    },
    {
        "name": "rsc",
        "doi_prefixes": ["10.1039"],
        "publisher_terms": ["royal society of chemistry"],
        "domain_terms": ["pubs.rsc.org"],
    },
    {
        "name": "nature",
        "doi_prefixes": ["10.1038"],
        "publisher_terms": ["nature", "springer nature"],
        "domain_terms": ["nature.com"],
    },
    {
        "name": "springer",
        "doi_prefixes": ["10.1007"],
        "publisher_terms": ["springer"],
        "domain_terms": ["link.springer.com", "springer.com"],
    },
    {
        "name": "wiley",
        "doi_prefixes": ["10.1002"],
        "publisher_terms": ["wiley", "john wiley"],
        "domain_terms": ["onlinelibrary.wiley.com", "wiley.com"],
    },
    {
        "name": "elsevier",
        "doi_prefixes": ["10.1016"],
        "publisher_terms": ["elsevier"],
        "domain_terms": ["sciencedirect.com", "elsevier.com"],
    },
    {
        "name": "taylor-francis",
        "doi_prefixes": ["10.1080", "10.1201"],
        "publisher_terms": ["taylor & francis", "crc press", "taylor and francis"],
        "domain_terms": ["tandfonline.com", "crcpress.com"],
    },
    {
        "name": "aaas",
        "doi_prefixes": ["10.1126"],
        "publisher_terms": ["american association for the advancement of science"],
        "domain_terms": ["science.org", "sciencemag.org"],
    },
]

PROVIDER_CROSSREF_FILTERS = {
    "chemrxiv": ["prefix:10.26434"],
    "arxiv": ["prefix:10.48550"],
    "acs": ["member:316", "prefix:10.1021"],
    "aip": ["prefix:10.1063"],
    "aps": ["prefix:10.1103"],
    "rsc": ["prefix:10.1039"],
    "nature": ["prefix:10.1038"],
    "springer": ["prefix:10.1007"],
    "wiley": ["prefix:10.1002"],
    "elsevier": ["prefix:10.1016"],
    "aaas": ["prefix:10.1126"],
}


def _host_from_url(url: str) -> str:
    if not url:
        return ""
    netloc = urllib.parse.urlsplit(url).netloc.lower().strip()
    return netloc[4:] if netloc.startswith("www.") else netloc


def _fallback_provider_slug(publisher: str, url: str) -> str:
    host = _host_from_url(url)
    if host in {"doi.org", "dx.doi.org"}:
        host = ""
    if host:
        segments = [segment for segment in host.split(".") if segment and segment not in {"www"}]
        if len(segments) >= 2:
            candidate = segments[-2]
        elif segments:
            candidate = segments[0]
        else:
            candidate = host
        slug = slugify(candidate, max_length=24)
        if slug:
            return slug
    slug = slugify(publisher, max_length=32)
    return slug or "unknown"


def infer_provider(doi: str, publisher: str, url: str) -> str:
    doi_value = (doi or "").strip().lower()
    publisher_value = (publisher or "").strip().lower()
    host = _host_from_url(url)

    for rule in PROVIDER_RULES:
        if any(doi_value.startswith(prefix.lower()) for prefix in rule["doi_prefixes"]):
            return rule["name"]
    for rule in PROVIDER_RULES:
        if any(term in host for term in rule["domain_terms"]):
            return rule["name"]
    for rule in PROVIDER_RULES:
        if any(term in publisher_value for term in rule["publisher_terms"]):
            return rule["name"]

    return _fallback_provider_slug(publisher_value, url)


def _row_identity(row: dict) -> tuple[str, str]:
    paper_key = str(row.get("paper_key") or "").strip().lower()
    if paper_key:
        return ("paper_key", paper_key)

    doi = str(row.get("doi") or "").strip().lower()
    if doi:
        return ("doi", doi)
    provider = str(row.get("provider") or "").strip().lower()
    title = str(row.get("title") or "").strip().lower()
    journal = str(row.get("journal") or row.get("venue") or "").strip().lower()
    year = str(row.get("year") or "").strip().lower()
    return ("fallback", "||".join([provider, title, journal, year]))


def _load_existing_query_payload(query_dir: Path) -> dict:
    items_path = query_dir / "items.json"
    if not items_path.exists():
        return {}
    return json.loads(items_path.read_text(encoding="utf-8"))


def _existing_hydration_state(query_dir: Path) -> tuple[dict[tuple[str, str], dict], dict]:
    payload = _load_existing_query_payload(query_dir)
    if not payload:
        return {}, {}

    row_state: dict[tuple[str, str], dict] = {}
    for item in payload.get("items", []):
        key = _row_identity(dict(item))
        if not key[1]:
            continue
        preserved = {
            field: item.get(field)
            for field in HYDRATION_RESULT_FIELDS
            if field in item
        }
        if preserved:
            row_state[key] = preserved

    return row_state, dict(payload.get("summary") or {})


def _crossref_query(
    query: str,
    rows: int,
    from_pub_date: str | None,
    until_pub_date: str | None,
    mailto: str,
    crossref_delay: float,
    provider: str | None = None,
) -> list[dict]:
    filters: list[str] = []
    if provider:
        filters.extend(PROVIDER_CROSSREF_FILTERS.get(provider, []))
    if from_pub_date:
        filters.append(f"from-pub-date:{from_pub_date}")
    if until_pub_date:
        filters.append(f"until-pub-date:{until_pub_date}")

    collected: list[dict] = []
    cursor = "*"
    while len(collected) < rows:
        batch_size = min(100, rows - len(collected))
        params = {
            "query.bibliographic": query,
            "rows": batch_size,
            "cursor": cursor,
            "mailto": mailto,
            "select": ",".join(
                [
                    "DOI",
                    "title",
                    "publisher",
                    "container-title",
                    "abstract",
                    "published-print",
                    "published-online",
                    "published",
                    "URL",
                    "type",
                    "author",
                    "score",
                ]
            ),
        }
        if filters:
            params["filter"] = ",".join(filters)

        url = CROSSREF_BASE + "?" + urllib.parse.urlencode(params)
        payload = _request_json(url)
        message = payload["message"]
        items = [item for item in message.get("items", []) if not _is_excluded_crossref_item(item)]
        if not items:
            next_cursor = message.get("next-cursor")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            if crossref_delay > 0:
                import time

                time.sleep(crossref_delay)
            continue
        collected.extend(items)
        next_cursor = message.get("next-cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        if crossref_delay > 0:
            import time

            time.sleep(crossref_delay)
    return collected[:rows]


def collect_metadata(
    query: str,
    metadata_root: Path,
    rows: int = 100,
    from_pub_date: str | None = None,
    until_pub_date: str | None = None,
    zotero_db: Path | None = None,
    mailto: str = DEFAULT_MAILTO,
    crossref_delay: float = DEFAULT_CROSSREF_DELAY,
    openalex_delay: float = DEFAULT_OPENALEX_DELAY,
    openalex_workers: int = DEFAULT_OPENALEX_WORKERS,
    provider: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    if progress:
        scope = provider or "all providers"
        progress(f"Querying Crossref for metadata across {scope}")

    crossref_items = _crossref_query(
        query=query,
        rows=rows,
        from_pub_date=from_pub_date,
        until_pub_date=until_pub_date,
        mailto=mailto,
        crossref_delay=crossref_delay,
        provider=provider,
    )
    if progress:
        progress(f"Crossref returned {len(crossref_items)} candidate records")

    zotero_status = _zotero_doi_status(zotero_db) if zotero_db and zotero_db.exists() else {}
    if progress and zotero_status:
        progress(f"Loaded DOI status for {len(zotero_status)} Zotero records")

    metadata_root = metadata_root.expanduser().resolve()
    metadata_root.mkdir(parents=True, exist_ok=True)
    query_slug = slugify(query, max_length=80)
    query_dir = metadata_query_dir(metadata_root, query_slug)
    existing_row_state, existing_summary = _existing_hydration_state(query_dir)

    rows_out: list[dict] = []
    pending_openalex: list[dict] = []
    total = len(crossref_items)

    for index, item in enumerate(crossref_items, start=1):
        doi = (item.get("DOI") or "").strip().lower()
        title = html_to_text((item.get("title") or [""])[0])
        journal = html_to_text((item.get("container-title") or [""])[0])
        crossref_abstract = html_to_text(item.get("abstract") or "")
        date_value = _crossref_date(item)
        year = extract_year(date_value)
        authors = _crossref_authors(item)
        publisher_name = item.get("publisher") or ""
        url = item.get("URL") or ""
        provider_name = infer_provider(doi, publisher_name, url)
        download_supported = provider_name in SUPPORTED_DOWNLOAD_PROVIDERS

        if progress:
            label = doi or "no-doi"
            progress(
                f"[{index}/{total}] Processing {label} | {title[:120]} "
                f"| provider={provider_name}"
            )

        status = zotero_status.get(doi, {})
        row = {
            "query": query,
            "provider": provider_name,
            "download_supported": download_supported,
            "doi": doi,
            "title": title,
            "abstract": crossref_abstract,
            "abstract_source": "crossref" if crossref_abstract else "none",
            "publisher": publisher_name,
            "journal": journal,
            "publication_date": date_value,
            "year": year,
            "type": item.get("type") or "",
            "authors": authors,
            "url": url,
            "crossref_score": item.get("score"),
            "openalex_id": "",
            "openalex_cited_by_count": None,
            "in_zotero": status.get("in_zotero", False),
            "zotero_item_id": status.get("zotero_item_id"),
            "zotero_key": status.get("zotero_key", ""),
            "has_local_pdf": status.get("has_local_pdf", False),
            "attachment_count": status.get("attachment_count", 0),
        }
        preserved = existing_row_state.get(_row_identity(row), {})
        if preserved:
            row.update(preserved)
        row = normalize_record_envelope(
            row,
            availability="metadata_only",
            source=f"{provider_name}_metadata",
            provider=provider_name,
            provenance={
                "stage": "collect",
                "query": query,
                "publisher": publisher_name,
                "abstract_source": row.get("abstract_source") or "",
                "crossref_score": row.get("crossref_score"),
                "openalex_id": row.get("openalex_id") or "",
                "in_zotero": bool(row.get("in_zotero")),
                "has_local_pdf": bool(row.get("has_local_pdf")),
            },
        )
        rows_out.append(row)

        if not crossref_abstract and doi:
            pending_openalex.append(
                {
                    "row_index": len(rows_out) - 1,
                    "doi": doi,
                    "title": title,
                    "item_index": index,
                    "item_total": total,
                }
            )

    openalex_hits = 0
    if pending_openalex and progress:
        progress(
            f"Fetching {len(pending_openalex)} missing abstracts from OpenAlex "
            f"with {max(1, openalex_workers)} worker(s)"
        )

    openalex_workers = max(1, int(openalex_workers))
    rate_limiter = _RequestRateLimiter(openalex_delay)

    if openalex_workers == 1:
        for task in pending_openalex:
            if progress:
                progress(
                    f"[{task['item_index']}/{task['item_total']}] Looking up abstract from OpenAlex for "
                    f"{task['doi']} | {task['title'][:160]}"
                )
            work, abstract = _lookup_openalex_record(
                doi=task["doi"],
                title=task["title"],
                mailto=mailto,
                rate_limiter=rate_limiter,
            )
            row = rows_out[task["row_index"]]
            if work:
                openalex_hits += 1
                row["openalex_id"] = work.get("id", "")
                row["openalex_cited_by_count"] = work.get("cited_by_count")
            if abstract:
                row["abstract"] = abstract
                row["abstract_source"] = "openalex"
    else:
        future_map = {}
        with ThreadPoolExecutor(max_workers=openalex_workers) as executor:
            for task in pending_openalex:
                if progress:
                    progress(
                        f"[{task['item_index']}/{task['item_total']}] Queueing OpenAlex lookup for "
                        f"{task['doi']} | {task['title'][:160]}"
                    )
                future = executor.submit(
                    _lookup_openalex_record,
                    task["doi"],
                    task["title"],
                    mailto,
                    rate_limiter,
                )
                future_map[future] = task

            for future in as_completed(future_map):
                task = future_map[future]
                work, abstract = future.result()
                row = rows_out[task["row_index"]]
                if work:
                    openalex_hits += 1
                    row["openalex_id"] = work.get("id", "")
                    row["openalex_cited_by_count"] = work.get("cited_by_count")
                if abstract:
                    row["abstract"] = abstract
                    row["abstract_source"] = "openalex"
                if progress:
                    progress(
                        f"[{task['item_index']}/{task['item_total']}] OpenAlex lookup finished for "
                        f"{task['doi']} | {task['title'][:160]}"
                    )

    deduped: dict[str, dict] = {}
    ordered_rows: list[dict] = []
    for row in rows_out:
        paper_key = str(
            row.get("paper_key")
            or canonical_paper_key(
                doi=str(row.get("doi") or ""),
                title=str(row.get("title") or ""),
                journal=str(row.get("journal") or row.get("venue") or ""),
                year=str(row.get("year") or ""),
                provider=str(row.get("provider") or ""),
                url=str(row.get("url") or row.get("landing_page_url") or row.get("doi_url") or ""),
            )
        )
        existing = deduped.get(paper_key)
        if existing is None or (row.get("crossref_score") or 0) > (existing.get("crossref_score") or 0):
            deduped[paper_key] = row

    ordered_rows.extend(deduped.values())
    result_rows = sorted(
        ordered_rows,
        key=lambda row: ((row.get("crossref_score") or 0), row.get("year") or "", row.get("title") or ""),
        reverse=True,
    )
    if provider:
        result_rows = [row for row in result_rows if row["provider"] == provider]

    grouped: dict[str, list[dict]] = {}
    for row in result_rows:
        grouped.setdefault(row["provider"], []).append(row)

    query_dir.mkdir(parents=True, exist_ok=True)
    provider_outputs: dict[str, dict] = {}
    for provider_name, provider_rows in sorted(grouped.items()):
        provider_outputs[provider_name] = {
            "rows_collected": len(provider_rows),
            "download_supported": provider_name in SUPPORTED_DOWNLOAD_PROVIDERS,
            "already_in_zotero": sum(1 for row in provider_rows if row["in_zotero"]),
            "missing_local_pdf": sum(1 for row in provider_rows if row["in_zotero"] and not row["has_local_pdf"]),
            "with_abstract": sum(1 for row in provider_rows if row["abstract"]),
            "openalex_lookups": sum(1 for row in provider_rows if row["openalex_id"]),
        }

    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "query_dir": str(query_dir),
        "metadata_root": str(metadata_root),
        "rows_requested": rows,
        "rows_collected": len(result_rows),
        "provider_filter": provider or "",
        "provider_count": len(provider_outputs),
        "providers": provider_outputs,
        "download_supported_providers": sorted(
            provider_name
            for provider_name, payload in provider_outputs.items()
            if payload["download_supported"]
        ),
        "from_pub_date": from_pub_date or "",
        "until_pub_date": until_pub_date or "",
        "search_scope": provider or "all_providers",
        "has_zotero_status": bool(zotero_status),
        "already_in_zotero": sum(1 for row in result_rows if row["in_zotero"]),
        "missing_local_pdf": sum(1 for row in result_rows if row["in_zotero"] and not row["has_local_pdf"]),
        "with_abstract": sum(1 for row in result_rows if row["abstract"]),
        "download_supported_rows": sum(1 for row in result_rows if row["download_supported"]),
        "crossref_delay_seconds": crossref_delay,
        "openalex_delay_seconds": openalex_delay,
        "openalex_workers": openalex_workers,
        "openalex_lookups": openalex_hits,
    }
    if existing_summary.get("hydration"):
        summary["hydration"] = existing_summary["hydration"]
    if existing_summary.get("hydrated_at"):
        summary["hydrated_at"] = existing_summary["hydrated_at"]
    _write_json(query_dir / "summary.json", summary)
    _write_jsonl(query_dir / "items.jsonl", result_rows)
    _write_json(query_dir / "items.json", {"summary": summary, "items": result_rows})
    if progress:
        provider_labels = ", ".join(
            f"{provider_name}={payload['rows_collected']}"
            for provider_name, payload in sorted(provider_outputs.items())
        ) or "no providers"
        progress(f"Wrote {len(result_rows)} metadata records to {query_dir} ({provider_labels})")
    return summary
