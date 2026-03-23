from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import shutil
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .text import extract_year, html_to_text, slugify


CROSSREF_BASE = "https://api.crossref.org/works"
OPENALEX_WORKS_BASE = "https://api.openalex.org/works"
ACS_CROSSREF_MEMBER = "316"
ACS_DOI_PREFIX = "10.1021"
DEFAULT_MAILTO = "metadata@example.com"
DEFAULT_CROSSREF_DELAY = 1.0
DEFAULT_OPENALEX_DELAY = 0.5
DEFAULT_MAX_RETRIES = 4
DEFAULT_OPENALEX_WORKERS = 1
LEGACY_ACS_METADATA_DIRNAME = "acs-metadata"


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


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _legacy_metadata_root(output_dir: Path) -> Path | None:
    parts = output_dir.parts
    marker = ("sources", "acs", "metadata", "queries")
    if len(parts) >= len(marker) and tuple(parts[-len(marker):]) == marker:
        return Path(*parts[:-len(marker)]) / LEGACY_ACS_METADATA_DIRNAME
    return None


def migrate_legacy_acs_metadata_layout(
    output_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> dict:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy_root = _legacy_metadata_root(output_dir)
    moved_queries = 0
    rewritten_queries = 0

    if legacy_root and legacy_root.exists():
        for legacy_query_dir in sorted(child for child in legacy_root.iterdir() if child.is_dir() and (child / "items.json").exists()):
            target_dir = output_dir / legacy_query_dir.name
            if not target_dir.exists():
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(legacy_query_dir), str(target_dir))
                moved_queries += 1

    for query_dir in sorted(child for child in output_dir.iterdir() if child.is_dir() and (child / "items.json").exists()):
        items_path = query_dir / "items.json"
        payload = _load_json(items_path)
        summary = dict(payload.get("summary") or {})
        if summary.get("query_dir") != str(query_dir) or summary.get("provider") != "acs":
            summary["query_dir"] = str(query_dir)
            summary["provider"] = "acs"
            _write_json(query_dir / "summary.json", summary)
            _write_json(query_dir / "items.json", {"summary": summary, "items": payload.get("items", [])})
            rewritten_queries += 1

    migration = {
        "queries_dir": str(output_dir),
        "legacy_root": str(legacy_root) if legacy_root else "",
        "moved_queries": moved_queries,
        "rewritten_queries": rewritten_queries,
    }
    if progress and (moved_queries or rewritten_queries):
        progress(
            "Migrated ACS metadata layout: "
            f"moved={moved_queries} rewritten={rewritten_queries}"
        )
    return migration


def _request_json(url: str, timeout: int = 60, max_retries: int = DEFAULT_MAX_RETRIES) -> dict:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "letter-reader/0.1 (+https://localhost; metadata collection only)",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= max_retries:
                raise
            retry_after = exc.headers.get("Retry-After")
            if retry_after:
                wait_seconds = float(retry_after)
            else:
                wait_seconds = min(30.0, 2.0 * (attempt + 1))
            time.sleep(wait_seconds)
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt >= max_retries:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))
    if last_error:
        raise last_error
    raise RuntimeError("Unexpected request failure without an exception.")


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


def _crossref_date(item: dict) -> str:
    for key in ("published-print", "published-online", "published"):
        parts = ((item.get(key) or {}).get("date-parts") or [])
        if parts and parts[0]:
            date_parts = [str(part) for part in parts[0]]
            return "-".join(date_parts)
    return ""


def _crossref_authors(item: dict) -> list[str]:
    names: list[str] = []
    for author in item.get("author", []) or []:
        given = (author.get("given") or "").strip()
        family = (author.get("family") or "").strip()
        if given and family:
            names.append(f"{family}, {given}")
        elif family or given:
            names.append(family or given)
    return names


def _reconstruct_openalex_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""
    positions_to_words: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for position in positions:
            positions_to_words[int(position)] = word
    if not positions_to_words:
        return ""
    return " ".join(positions_to_words[index] for index in sorted(positions_to_words))


def _is_excluded_crossref_item(item: dict) -> bool:
    doi = str(item.get("DOI") or "").strip().lower()
    item_type = str(item.get("type") or "").strip().lower()
    title = html_to_text((item.get("title") or [""])[0]).lower()

    if item_type in {"component", "journal-issue", "journal-volume", "reference-entry"}:
        return True
    if doi and re.search(r"\.s\d+$", doi):
        return True
    if "supporting information" in title or "supplementary material" in title:
        return True
    return False


def _openalex_by_doi(
    doi: str,
    mailto: str = DEFAULT_MAILTO,
    rate_limiter: _RequestRateLimiter | None = None,
) -> dict | None:
    if rate_limiter:
        rate_limiter.wait()
    url = OPENALEX_WORKS_BASE + "?" + urllib.parse.urlencode(
        {
            "filter": f"doi:{doi.lower()}",
            "per-page": 1,
            "mailto": mailto,
        }
    )
    data = _request_json(url)
    results = data.get("results", [])
    return results[0] if results else None


def _lookup_openalex_record(
    doi: str,
    title: str,
    mailto: str,
    rate_limiter: _RequestRateLimiter | None,
) -> tuple[dict | None, str]:
    work = _openalex_by_doi(doi, mailto=mailto, rate_limiter=rate_limiter)
    abstract = ""
    if work:
        abstract = html_to_text(_reconstruct_openalex_abstract(work.get("abstract_inverted_index")))
    return work, abstract


def _crossref_query(
    query: str,
    rows: int,
    from_pub_date: str | None,
    until_pub_date: str | None,
    mailto: str = DEFAULT_MAILTO,
    crossref_delay: float = DEFAULT_CROSSREF_DELAY,
) -> list[dict]:
    filters = [f"member:{ACS_CROSSREF_MEMBER}", f"prefix:{ACS_DOI_PREFIX}"]
    if from_pub_date:
        filters.append(f"from-pub-date:{from_pub_date}")
    if until_pub_date:
        filters.append(f"until-pub-date:{until_pub_date}")

    collected: list[dict] = []
    cursor = "*"
    while len(collected) < rows:
        batch_size = min(100, rows - len(collected))
        params = {
            "filter": ",".join(filters),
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
                time.sleep(crossref_delay)
            continue
        collected.extend(items)
        next_cursor = message.get("next-cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        if crossref_delay > 0:
            time.sleep(crossref_delay)
    return collected[:rows]


def _zotero_doi_status(zotero_db: Path) -> dict[str, dict]:
    uri = f"file:{zotero_db}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            WITH doi_fields AS (
                SELECT
                    id.itemID,
                    LOWER(TRIM(idv.value)) AS doi
                FROM itemData AS id
                JOIN fieldsCombined AS fc
                    ON fc.fieldID = id.fieldID
                JOIN itemDataValues AS idv
                    ON idv.valueID = id.valueID
                WHERE fc.fieldName = 'DOI'
            ),
            attachment_state AS (
                SELECT
                    parentItemID AS itemID,
                    COUNT(*) AS attachment_count,
                    SUM(CASE WHEN contentType = 'application/pdf' THEN 1 ELSE 0 END) AS pdf_count
                FROM itemAttachments
                WHERE parentItemID IS NOT NULL
                GROUP BY parentItemID
            )
            SELECT
                LOWER(TRIM(doi_fields.doi)) AS doi,
                i.itemID,
                i.key,
                COALESCE(attachment_state.attachment_count, 0) AS attachment_count,
                COALESCE(attachment_state.pdf_count, 0) AS pdf_count
            FROM doi_fields
            JOIN items AS i
                ON i.itemID = doi_fields.itemID
            LEFT JOIN attachment_state
                ON attachment_state.itemID = i.itemID
            WHERE doi_fields.doi <> ''
            """
        ).fetchall()

        status: dict[str, dict] = {}
        for row in rows:
            doi = row["doi"]
            status[doi] = {
                "in_zotero": True,
                "zotero_item_id": row["itemID"],
                "zotero_key": row["key"],
                "attachment_count": row["attachment_count"],
                "has_local_pdf": bool(row["pdf_count"]),
            }
        return status
    finally:
        connection.close()


def collect_acs_metadata(
    query: str,
    output_dir: Path,
    rows: int = 100,
    from_pub_date: str | None = None,
    until_pub_date: str | None = None,
    zotero_db: Path | None = None,
    mailto: str = DEFAULT_MAILTO,
    crossref_delay: float = DEFAULT_CROSSREF_DELAY,
    openalex_delay: float = DEFAULT_OPENALEX_DELAY,
    openalex_workers: int = DEFAULT_OPENALEX_WORKERS,
    progress: Callable[[str], None] | None = None,
) -> dict:
    migrate_legacy_acs_metadata_layout(output_dir, progress=progress)
    if progress:
        progress("Querying Crossref for ACS metadata")
    crossref_items = _crossref_query(
        query=query,
        rows=rows,
        from_pub_date=from_pub_date,
        until_pub_date=until_pub_date,
        mailto=mailto,
        crossref_delay=crossref_delay,
    )
    if progress:
        progress(f"Crossref returned {len(crossref_items)} candidate records")
    zotero_status = _zotero_doi_status(zotero_db) if zotero_db and zotero_db.exists() else {}
    if progress and zotero_status:
        progress(f"Loaded DOI status for {len(zotero_status)} Zotero records")

    output_dir.mkdir(parents=True, exist_ok=True)
    query_slug = slugify(query, max_length=80)
    query_dir = output_dir / query_slug
    query_dir.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict] = []
    openalex_hits = 0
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
        if progress:
            label = doi or "no-doi"
            progress(f"[{index}/{total}] Processing {label} | {title[:160]}")

        openalex_work = None
        abstract = crossref_abstract
        abstract_source = "crossref" if abstract else "none"

        status = zotero_status.get(doi, {})
        row = {
            "query": query,
            "doi": doi,
            "title": title,
            "abstract": abstract,
            "abstract_source": abstract_source,
            "publisher": item.get("publisher") or "",
            "journal": journal,
            "publication_date": date_value,
            "year": year,
            "type": item.get("type") or "",
            "authors": authors,
            "url": item.get("URL") or "",
            "crossref_score": item.get("score"),
            "openalex_id": "",
            "openalex_cited_by_count": None,
            "in_zotero": status.get("in_zotero", False),
            "zotero_item_id": status.get("zotero_item_id"),
            "zotero_key": status.get("zotero_key", ""),
            "has_local_pdf": status.get("has_local_pdf", False),
            "attachment_count": status.get("attachment_count", 0),
        }
        rows_out.append(row)

        if not abstract and doi:
            pending_openalex.append(
                {
                    "row_index": len(rows_out) - 1,
                    "doi": doi,
                    "title": title,
                    "item_index": index,
                    "item_total": total,
                }
            )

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
    for row in rows_out:
        doi = row["doi"]
        if not doi:
            continue
        if doi not in deduped or (row.get("crossref_score") or 0) > (deduped[doi].get("crossref_score") or 0):
            deduped[doi] = row

    result_rows = sorted(
        deduped.values(),
        key=lambda row: ((row.get("crossref_score") or 0), row.get("year") or "", row.get("title") or ""),
        reverse=True,
    )

    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "provider": "acs",
        "query": query,
        "query_dir": str(query_dir),
        "rows_requested": rows,
        "rows_collected": len(result_rows),
        "from_pub_date": from_pub_date or "",
        "until_pub_date": until_pub_date or "",
        "acs_crossref_member": ACS_CROSSREF_MEMBER,
        "acs_doi_prefix": ACS_DOI_PREFIX,
        "has_zotero_status": bool(zotero_status),
        "already_in_zotero": sum(1 for row in result_rows if row["in_zotero"]),
        "missing_local_pdf": sum(1 for row in result_rows if row["in_zotero"] and not row["has_local_pdf"]),
        "with_abstract": sum(1 for row in result_rows if row["abstract"]),
        "openalex_lookups": openalex_hits,
        "crossref_delay_seconds": crossref_delay,
        "openalex_delay_seconds": openalex_delay,
        "openalex_workers": openalex_workers,
    }

    _write_json(query_dir / "summary.json", summary)
    _write_jsonl(query_dir / "items.jsonl", result_rows)
    _write_json(
        query_dir / "items.json",
        {
            "summary": summary,
            "items": result_rows,
        },
    )
    if progress:
        progress(f"Wrote ACS metadata to {query_dir}")
    return {
        "query_dir": str(query_dir),
        "summary": summary,
    }
