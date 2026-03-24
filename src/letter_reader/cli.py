from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from .acs_fulltext import DEFAULT_PDF_URL_TEMPLATES, DEFAULT_USER_AGENT, hydrate_acs_fulltext
from .build import build_corpus, rebuild_materialized_library
from .global_index import build_global_index, search_global_papers
from .metadata_collect import (
    HYDRATION_RESULT_FIELDS,
    SUPPORTED_DOWNLOAD_PROVIDERS,
    collect_metadata,
    infer_provider,
)
from .paths import (
    discover_zotero_db,
    resolve_external_library_output_dir,
    resolve_global_index_output_path,
    resolve_global_index_path,
    resolve_index_path,
    resolve_output_dir,
    resolve_storage_dir,
    resolve_vectors_dir,
    resolve_vectors_output_dir,
    resolve_zotero_db,
)
from .preprint_fulltext import hydrate_arxiv_fulltext, hydrate_chemrxiv_fulltext
from .scihub_fulltext import hydrate_scihub_fulltext
from .source_layout import metadata_queries_dir
from .vector_index import ask_papers, build_vector_index, hybrid_search, search_vectors
from .search import get_paper, search_chunks


def _status(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def _parse_headers(values: list[str] | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    for value in values or []:
        name, raw_value = _split_header(value)
        name = name.strip()
        raw_value = raw_value.strip()
        if not name:
            raise ValueError(f"Invalid header {value!r}: missing name.")
        headers[name] = raw_value
    return headers


def _split_header(value: str) -> tuple[str, str]:
    separator = ":" if ":" in value else "="
    if separator not in value:
        raise ValueError(f"Invalid header {value!r}. Use Name:Value or Name=Value.")
    return value.split(separator, 1)


def _load_curl_context(path: Path | None) -> dict[str, object]:
    if not path:
        return {
            "headers": {},
            "cookie_header": "",
            "user_agent": "",
            "source_url": "",
        }

    command = path.expanduser().resolve().read_text(encoding="utf-8")
    command = _normalize_curl_command(command)
    parts = shlex.split(command, posix=True)
    if parts and parts[0] == "curl":
        parts = parts[1:]

    headers: dict[str, str] = {}
    cookie_header = ""
    user_agent = ""
    source_url = ""
    options_with_value = {
        "-A",
        "--user-agent",
        "-b",
        "--cookie",
        "-H",
        "--header",
        "-e",
        "--referer",
        "--url",
        "-X",
        "--request",
        "--data",
        "--data-raw",
        "--data-binary",
        "--data-urlencode",
        "--form",
        "-F",
        "--referer",
    }

    index = 0
    while index < len(parts):
        token = parts[index]
        next_value = parts[index + 1] if index + 1 < len(parts) else ""

        if token in {"-H", "--header"} and next_value:
            name, raw_value = _split_header(next_value)
            lowered = name.strip().lower()
            if lowered == "cookie":
                cookie_header = raw_value.strip()
            elif lowered == "user-agent":
                user_agent = raw_value.strip()
            else:
                headers[name.strip()] = raw_value.strip()
            index += 2
            continue

        if token in {"-A", "--user-agent"} and next_value:
            user_agent = next_value.strip()
            index += 2
            continue

        if token in {"-b", "--cookie"} and next_value:
            cookie_header = next_value.strip()
            index += 2
            continue

        if token in {"-e", "--referer"} and next_value:
            headers["Referer"] = next_value.strip()
            index += 2
            continue

        if token == "--url" and next_value:
            source_url = next_value.strip()
            index += 2
            continue

        if token.startswith("http://") or token.startswith("https://"):
            source_url = token
            index += 1
            continue

        if token in options_with_value and next_value:
            index += 2
            continue

        index += 1

    return {
        "headers": headers,
        "cookie_header": cookie_header,
        "user_agent": user_agent,
        "source_url": source_url,
    }


def _normalize_curl_command(command: str) -> str:
    normalized = (command or "").strip()
    if not normalized:
        return ""

    # Support Windows cmd "Copy as cURL" output from Chrome/Edge.
    normalized = re.sub(r"\^\s*(?:\r\n|\r|\n)\s*", " ", normalized)
    normalized = normalized.replace("^%", "%")
    normalized = normalized.replace("^$", "$")
    normalized = re.sub(r"\^([\"&|<>()])", r"\1", normalized)
    normalized = normalized.replace("^^", "^")
    return normalized


def _unique_values(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _infer_pdf_templates_from_source_url(source_url: str) -> list[str]:
    if not source_url:
        return []

    parsed = urllib.parse.urlsplit(source_url)
    match = re.search(r"(/doi/(?:e?pdf)/)(10\.\d{4,9}/[^?#]+)", parsed.path, flags=re.IGNORECASE)
    if not match:
        return []

    template_path = f"{match.group(1)}{{doi}}"
    rebuilt = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, template_path, parsed.query, parsed.fragment))
    templates = [rebuilt]

    if parsed.query:
        without_query = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, template_path, "", parsed.fragment))
        templates.append(without_query)

    return _unique_values(templates)


def _metadata_root(output_root: Path) -> Path:
    return metadata_queries_dir(output_root)


def _default_corpus_dir(output_root: Path) -> Path:
    return output_root / "corpus"


def _default_output_root() -> Path:
    return resolve_output_dir(None).parent


def _normalize_metadata_items_path(path: Path) -> Path:
    items_path = path / "items.json" if path.is_dir() else path
    return items_path.expanduser().resolve()


def _infer_output_root_from_metadata_items(items_path: Path) -> Path:
    query_dir = items_path.parent
    metadata_dir = query_dir.parent
    if metadata_dir.name.lower() == "metadata":
        return metadata_dir.parent
    return _default_output_root()


def _infer_provider_from_items_path(items_path: Path) -> str:
    parts = items_path.parts
    lowered = [part.lower() for part in parts]
    for index in range(len(parts) - 3):
        if (
            lowered[index] == "sources"
            and lowered[index + 2] == "metadata"
            and lowered[index + 3] == "queries"
        ):
            return lowered[index + 1]
    return ""


def _load_items_payload(items_path: Path) -> dict:
    return json.loads(items_path.read_text(encoding="utf-8"))


def _item_provider(item: dict, items_path: Path, summary: dict | None = None) -> str:
    summary = summary or {}
    inferred = infer_provider(
        str(item.get("doi") or ""),
        str(item.get("publisher") or ""),
        str(item.get("url") or item.get("landing_page_url") or item.get("doi_url") or ""),
    )
    return (
        str(inferred or "").strip().lower()
        or str(item.get("provider") or "").strip().lower()
        or str(summary.get("provider") or "").strip().lower()
        or _infer_provider_from_items_path(items_path)
    )


def _strip_suffix_dir(path: Path, suffix_parts: tuple[str, ...]) -> Path:
    parts = path.parts
    if len(parts) >= len(suffix_parts) and tuple(parts[-len(suffix_parts):]) == suffix_parts:
        return Path(*parts[:-len(suffix_parts)])
    return path.parent


def _legacy_collect_output_to_metadata_root(value: str) -> str:
    path = Path(value).expanduser().resolve()
    lowered_parts = tuple(part.lower() for part in path.parts)

    if lowered_parts[-1:] == ("sources",):
        return str(path.parent / "metadata")

    if len(lowered_parts) >= 4 and lowered_parts[-4] == "sources" and lowered_parts[-2:] == ("metadata", "queries"):
        output_root = Path(*path.parts[:-4])
        return str(_metadata_root(output_root))

    if lowered_parts[-3:] == ("acs", "metadata", "queries"):
        return str(path.parents[2] / "metadata")

    if lowered_parts[-1:] == ("acs-metadata",):
        return str(path.parent / "metadata")

    return str(path)


def _rewrite_collect_acs_alias(argv: list[str]) -> list[str]:
    if not argv or argv[0] != "collect-acs":
        return argv

    rewritten: list[str] = ["collect", "--provider", "acs"]
    index = 1
    while index < len(argv):
        token = argv[index]
        if token == "--output" and index + 1 < len(argv):
            rewritten.extend(["--output", _legacy_collect_output_to_metadata_root(argv[index + 1])])
            index += 2
            continue
        if token.startswith("--output="):
            _, value = token.split("=", 1)
            rewritten.append(f"--output={_legacy_collect_output_to_metadata_root(value)}")
            index += 1
            continue
        rewritten.append(token)
        index += 1
    return rewritten


def _existing_corpus_index(output_root: Path) -> Path:
    candidates = [
        output_root / "corpus" / "library.sqlite",
        output_root / "library" / "library.sqlite",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _build_command(args: argparse.Namespace) -> int:
    zotero_db = resolve_zotero_db(args.zotero_db)
    storage_dir = resolve_storage_dir(args.storage, zotero_db=zotero_db)
    output_dir = resolve_output_dir(args.output)
    output_root = output_dir.parent
    _status(f"Using Zotero DB: {zotero_db}")
    _status(f"Using storage: {storage_dir}")
    _status(f"Importing Zotero papers into corpus: {output_dir}")
    global_index_path = resolve_global_index_output_path(args.global_index) if args.global_index else output_root / "global.sqlite"
    result = build_corpus(
        zotero_db=zotero_db,
        storage_dir=storage_dir,
        output_dir=output_dir,
        chunk_size=args.chunk_size,
        symlink_attachments=not args.no_attachment_symlinks,
    )
    global_result = build_global_index(
        global_index_path=global_index_path,
        corpus_index_path=Path(result["index_path"]),
        metadata_dir=_metadata_root(output_root),
        progress=_status,
    )
    _status("Zotero import complete")
    print(json.dumps({"import_zotero": result, "global_index": global_result}, ensure_ascii=False, indent=2))
    return 0


def _collect_command(args: argparse.Namespace) -> int:
    zotero_db = resolve_zotero_db(args.zotero_db) if args.zotero_db else discover_zotero_db()
    output_root = _default_output_root()
    metadata_root = (
        Path(_legacy_collect_output_to_metadata_root(str(args.output)))
        if args.output
        else _metadata_root(output_root)
    )
    global_index_path = (
        resolve_global_index_output_path(args.global_index)
        if args.global_index
        else metadata_root.parent / "global.sqlite"
    )
    provider_scope = args.provider or "all providers"
    _status(f"Collecting metadata for query: {args.query}")
    _status(f"Collection scope: {provider_scope}")
    _status(f"Metadata root: {metadata_root}")
    if zotero_db:
        _status(f"Checking local Zotero status against: {zotero_db}")

    result = collect_metadata(
        query=args.query,
        metadata_root=metadata_root,
        rows=args.rows,
        from_pub_date=args.from_pub_date,
        until_pub_date=args.until_pub_date,
        zotero_db=zotero_db,
        mailto=args.mailto,
        crossref_delay=args.crossref_delay,
        openalex_delay=args.openalex_delay,
        openalex_workers=args.openalex_workers,
        provider=(args.provider or "").strip().lower() or None,
        progress=_status,
    )
    global_result = build_global_index(
        global_index_path=global_index_path,
        corpus_index_path=_existing_corpus_index(metadata_root.parent),
        metadata_dir=metadata_root,
        progress=_status,
    )
    _status("Metadata collection complete")
    _status(f"Next: letter-reader fetch {result['query_dir']}")
    print(json.dumps({"collect": result, "global_index": global_result}, ensure_ascii=False, indent=2))
    return 0


def _search_command(args: argparse.Namespace) -> int:
    results = search_chunks(index_path=resolve_index_path(args.index), query=args.query, limit=args.limit)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print("No matches found.")
        return 0

    for row in results:
        print(f"{row['chunk_id']}  score={row['score']:.4f}")
        print(f"  title: {row['title']}")
        print(f"  corpus: {row['corpus_id']}  chunk: {row['order_index']}  lines: {row['start_line']}-{row['end_line']}")
        if row["heading"]:
            print(f"  heading: {row['heading']}")
        print(f"  paper: {row['paper_path']}")
        print(f"  fulltext: {row['fulltext_path']}")
        print(f"  metadata: {row['metadata_path']}")
        print(f"  snippet: {row['snippet']}")
        print()
    return 0


def _search_papers_command(args: argparse.Namespace) -> int:
    results = search_global_papers(
        global_index_path=resolve_global_index_path(args.global_index),
        query=args.query,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print("No matches found.")
        return 0

    for row in results:
        print(f"{row['record_id']}  score={row['score']:.4f}")
        print(f"  source: {row['source']}  availability: {row['availability']}")
        if row.get("provider") or row.get("download_via"):
            print(
                f"  provider: {row.get('provider') or '-'}"
                f"  download_via: {row.get('download_via') or '-'}"
            )
        if row.get("paper_key"):
            print(f"  paper_key: {row['paper_key']}")
        print(f"  title: {row['title']}")
        if row["year"] or row["doi"]:
            print(f"  year: {row['year'] or '-'}  doi: {row['doi'] or '-'}")
        if row["journal"]:
            print(f"  journal: {row['journal']}")
        if row["paper_path"]:
            print(f"  paper: {row['paper_path']}")
        if row["fulltext_path"]:
            print(f"  fulltext: {row['fulltext_path']}")
        print(f"  metadata: {row['metadata_path']}")
        if row["url"]:
            print(f"  url: {row['url']}")
        print(f"  in_zotero: {bool(row['in_zotero'])}  has_local_pdf: {bool(row['has_local_pdf'])}")
        print(f"  snippet: {row['snippet']}")
        print()
    return 0


def _vectorize_command(args: argparse.Namespace) -> int:
    index_path = resolve_index_path(args.index)
    output_dir = resolve_vectors_output_dir(args.output)
    _status(f"Using library index: {index_path}")
    _status(f"Writing vectors into: {output_dir}")
    result = build_vector_index(
        index_path=index_path,
        output_dir=output_dir,
        backend=args.backend,
        dims=args.dims,
        max_features=args.max_features,
        model_name=args.model_name,
        batch_size=args.batch_size,
        progress=_status,
    )
    _status("Vector build complete")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _vector_search_command(args: argparse.Namespace) -> int:
    results = search_vectors(
        index_path=resolve_index_path(args.index),
        vector_dir=resolve_vectors_dir(args.vectors),
        query=args.query,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print("No matches found.")
        return 0

    for row in results:
        print(f"{row['chunk_id']}  vector_score={row['vector_score']:.4f}")
        print(f"  title: {row['title']}")
        print(f"  corpus: {row['corpus_id']}  chunk: {row['order_index']}  lines: {row['start_line']}-{row['end_line']}")
        if row["heading"]:
            print(f"  heading: {row['heading']}")
        print(f"  paper: {row['paper_path']}")
        print(f"  fulltext: {row['fulltext_path']}")
        print(f"  metadata: {row['metadata_path']}")
        print(f"  snippet: {row['snippet']}")
        print()
    return 0


def _hybrid_search_command(args: argparse.Namespace) -> int:
    results = hybrid_search(
        index_path=resolve_index_path(args.index),
        vector_dir=resolve_vectors_dir(args.vectors),
        query=args.query,
        limit=args.limit,
        fts_candidates=args.fts_candidates,
        vector_candidates=args.vector_candidates,
        fts_weight=args.fts_weight,
        vector_weight=args.vector_weight,
        rrf_k=args.rrf_k,
    )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print("No matches found.")
        return 0

    for row in results:
        print(f"{row['chunk_id']}  hybrid_score={row['hybrid_score']:.6f}")
        print(
            f"  ranks: fts={row.get('fts_rank', '-')} vector={row.get('vector_rank', '-')}"
            f"  scores: fts={row.get('fts_score', '-') } vector={row.get('vector_score', '-')}"
        )
        print(f"  title: {row['title']}")
        print(f"  corpus: {row['corpus_id']}  chunk: {row['order_index']}  lines: {row['start_line']}-{row['end_line']}")
        if row["heading"]:
            print(f"  heading: {row['heading']}")
        print(f"  paper: {row['paper_path']}")
        print(f"  fulltext: {row['fulltext_path']}")
        print(f"  metadata: {row['metadata_path']}")
        print(f"  snippet: {row['snippet']}")
        print()
    return 0


def _ask_command(args: argparse.Namespace) -> int:
    result = ask_papers(
        index_path=resolve_index_path(args.index),
        vector_dir=resolve_vectors_dir(args.vectors),
        query=args.query,
        paper_limit=args.papers,
        evidence_per_paper=args.evidence_per_paper,
        fts_candidates=args.fts_candidates,
        vector_candidates=args.vector_candidates,
        fts_weight=args.fts_weight,
        vector_weight=args.vector_weight,
        rrf_k=args.rrf_k,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    papers = result["papers"]
    if not papers:
        print("No matches found.")
        return 0

    print(f"Query: {result['query']}")
    print(f"Top papers: {result['paper_count']}")
    print()

    for index, paper in enumerate(papers, start=1):
        print(f"{index}. {paper['title']}")
        print(f"   score: {paper['paper_score']:.6f}  matched_chunks: {paper['matched_chunk_count']}")
        if paper["year"] or paper["doi"]:
            print(f"   year: {paper['year'] or '-'}  doi: {paper['doi'] or '-'}")
        if paper["publication_title"]:
            print(f"   venue: {paper['publication_title']}")
        print(f"   citation: {paper['citation']}")
        print(f"   paper: {paper['paper_path']}")
        print(f"   metadata: {paper['metadata_path']}")
        print(f"   fulltext: {paper['fulltext_path']}")
        if paper["abstract"]:
            print(f"   abstract: {paper['abstract'][:280]}{' ...' if len(paper['abstract']) > 280 else ''}")
        for evidence_index, evidence in enumerate(paper["evidence"], start=1):
            label = f"   evidence {evidence_index}:"
            lines = f"lines {evidence['start_line']}-{evidence['end_line']}"
            chunk = f"{evidence['chunk_id']}"
            heading = f" heading={evidence['heading']}" if evidence["heading"] else ""
            print(f"{label} {chunk} {lines}{heading}")
            print(f"     {evidence['snippet']}")
        print()
    return 0


def _refresh_command(args: argparse.Namespace) -> int:
    zotero_db = resolve_zotero_db(args.zotero_db)
    storage_dir = resolve_storage_dir(args.storage, zotero_db=zotero_db)
    output_dir = resolve_output_dir(args.output)
    output_root = output_dir.parent
    vector_dir = resolve_vectors_output_dir(args.vectors)
    global_index_path = resolve_global_index_output_path(args.global_index) if args.global_index else output_root / "global.sqlite"

    _status(f"Using Zotero DB: {zotero_db}")
    _status(f"Using storage: {storage_dir}")
    _status(f"Importing Zotero papers into corpus: {output_dir}")
    build_result = build_corpus(
        zotero_db=zotero_db,
        storage_dir=storage_dir,
        output_dir=output_dir,
        chunk_size=args.chunk_size,
        symlink_attachments=not args.no_attachment_symlinks,
    )
    _status(f"Building vectors into: {vector_dir}")
    vector_result = build_vector_index(
        index_path=Path(build_result["index_path"]),
        output_dir=vector_dir,
        backend=args.backend,
        dims=args.dims,
        max_features=args.max_features,
        model_name=args.model_name,
        batch_size=args.batch_size,
        progress=_status,
    )
    global_result = build_global_index(
        global_index_path=global_index_path,
        corpus_index_path=Path(build_result["index_path"]),
        metadata_dir=_metadata_root(output_root),
        progress=_status,
    )
    _status("Refresh complete")
    print(
        json.dumps(
            {
                "build": build_result,
                "vectorize": vector_result,
                "global_index": global_result,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _show_command(args: argparse.Namespace) -> int:
    result = get_paper(index_path=resolve_index_path(args.index), corpus_id=args.corpus_id)
    if result is None:
        print(f"Paper not found: {args.corpus_id}")
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _hydrate_result_row(item: dict, status: str, reason: str) -> dict:
    return {
        **item,
        "status": status,
        "reason": reason,
        "corpus_id": item.get("corpus_id") or "",
        "pdf_url": item.get("pdf_url") or "",
        "resolved_url": item.get("resolved_url") or "",
        "http_status": item.get("http_status") or 0,
        "paper_dir": item.get("paper_dir") or "",
        "pdf_path": item.get("pdf_path") or "",
        "metadata_path": item.get("metadata_path") or "",
        "paper_md_path": item.get("paper_md_path") or "",
        "fulltext_path": item.get("fulltext_path") or "",
        "chunks_path": item.get("chunks_path") or "",
        "chunk_count": item.get("chunk_count") or 0,
        "fulltext_char_count": item.get("fulltext_char_count") or 0,
        "downloaded_at": item.get("downloaded_at") or "",
    }


def _strip_hydrate_internal_fields(item: dict) -> dict:
    return {key: value for key, value in item.items() if not key.startswith("_hydrate_")}


def _hydrate_command(args: argparse.Namespace) -> int:
    metadata_items_path = _normalize_metadata_items_path(args.metadata)
    payload = _load_items_payload(metadata_items_path)
    payload_summary = dict(payload.get("summary") or {})
    query_slug = metadata_items_path.parent.name
    query_text = str(payload_summary.get("query") or query_slug)
    output_root = _infer_output_root_from_metadata_items(metadata_items_path)
    metadata_query_dir = metadata_items_path.parent
    external_library_dir = (
        resolve_external_library_output_dir(args.library)
        if args.library
        else _default_corpus_dir(output_root)
    )
    curl_context = _load_curl_context(args.curl_file)
    explicit_headers = _parse_headers(args.header)
    merged_headers = dict(curl_context["headers"])
    merged_headers.update(explicit_headers)
    cookie_header = args.cookie_header or str(curl_context["cookie_header"])
    user_agent = args.user_agent or str(curl_context["user_agent"]) or DEFAULT_USER_AGENT
    inferred_templates = _infer_pdf_templates_from_source_url(str(curl_context["source_url"]))
    url_templates = args.pdf_url_template or _unique_values(inferred_templates + list(DEFAULT_PDF_URL_TEMPLATES))
    original_items = [dict(item) for item in (payload.get("items") or [])]
    selected_items = original_items[: max(0, int(args.limit))] if args.limit is not None else list(original_items)

    _status(f"Fetching fulltext from: {metadata_items_path}")
    _status(f"Updating metadata query in place: {metadata_query_dir}")
    _status(f"Writing canonical corpus papers into: {external_library_dir}")
    if args.cookie_file:
        _status(f"Using cookie jar: {args.cookie_file.expanduser().resolve()}")
    if args.curl_file:
        _status(f"Loading browser request context from: {args.curl_file.expanduser().resolve()}")
        if curl_context["source_url"]:
            _status(f"Captured source URL from cURL: {curl_context['source_url']}")
        if not curl_context["cookie_header"] and not args.cookie_file and not args.cookie_header:
            _status(
                "Warning: the provided --curl-file did not include any Cookie header. "
                "If ACS requires a logged-in session, fetch will likely be redirected to /action/cookieAbsent."
            )

    grouped_items: dict[str, list[dict]] = {}
    result_rows_by_index: dict[int, dict] = {}
    provider_counts: dict[str, int] = {}

    for index, item in enumerate(selected_items, start=1):
        row = dict(item)
        provider = _item_provider(row, metadata_items_path, payload_summary) or "unknown"
        row["provider"] = provider
        row["_hydrate_order"] = index - 1
        provider_counts[provider] = provider_counts.get(provider, 0) + 1
        _status(
            f"[{index}/{len(selected_items)}] Preparing fetch "
            f"for {row.get('doi') or 'no-doi'} | {(row.get('title') or '')[:160]} | provider={provider}"
        )

        if provider not in SUPPORTED_DOWNLOAD_PROVIDERS:
            if args.scihub_fallback and row.get("doi"):
                row["download_via"] = "scihub"
                grouped_items.setdefault("scihub", []).append(row)
                _status(
                    f"  -> provider {provider!r} not supported, falling back to Sci-Hub"
                )
            else:
                result_rows_by_index[index - 1] = _strip_hydrate_internal_fields(
                    _hydrate_result_row(
                        row,
                        "skipped_unsupported_provider",
                        f"No fulltext hydrator is implemented yet for provider {provider!r}.",
                    )
                )
            continue

        grouped_items.setdefault(provider, []).append(row)

    temp_root = metadata_query_dir / ".hydrate-tmp"
    provider_download_summaries: dict[str, dict] = {}

    def _hydrate_supported_provider(provider_name: str) -> None:
        provider_items = grouped_items.get(provider_name)
        if not provider_items:
            return

        temp_query_dir = temp_root / provider_name / query_slug
        temp_items_path = temp_query_dir / "items.json"
        provider_payload = {
            "summary": {
                "query": query_text,
                "provider": provider_name,
                "source_items_path": str(metadata_items_path),
                "source_query_dir": str(metadata_items_path.parent),
            },
            "items": provider_items,
        }
        temp_query_dir.mkdir(parents=True, exist_ok=True)
        _write_json(temp_items_path, provider_payload)

        common_kwargs = {
            "items_path": temp_items_path,
            "query_output_dir": temp_root / provider_name,
            "external_library_dir": external_library_dir,
            "chunk_size": args.chunk_size,
            "delay": args.delay,
            "workers": args.workers,
            "timeout": args.timeout,
            "max_retries": args.max_retries,
            "cookie_file": args.cookie_file.expanduser().resolve() if args.cookie_file else None,
            "cookie_header": cookie_header,
            "headers": merged_headers,
            "user_agent": user_agent,
            "skip_local_pdf": not args.include_local_pdf,
            "limit": None,
            "progress": _status,
        }

        if provider_name == "acs":
            result = hydrate_acs_fulltext(
                **common_kwargs,
                url_templates=url_templates,
            )
        elif provider_name == "arxiv":
            result = hydrate_arxiv_fulltext(**common_kwargs)
        elif provider_name == "chemrxiv":
            result = hydrate_chemrxiv_fulltext(**common_kwargs)
        elif provider_name == "scihub":
            result = hydrate_scihub_fulltext(**common_kwargs)
        else:
            return

        provider_download_summaries[provider_name] = dict(result.get("summary") or {})
        manifest = _load_items_payload(temp_query_dir / "items.json")
        for row in manifest.get("items", []):
            row_index = row.get("_hydrate_order")
            if row_index is None:
                continue
            result_rows_by_index[int(row_index)] = _strip_hydrate_internal_fields(row)

    try:
        for provider_name in sorted(set(grouped_items) & SUPPORTED_DOWNLOAD_PROVIDERS):
            _hydrate_supported_provider(provider_name)
    finally:
        if temp_root.exists():
            shutil.rmtree(temp_root)

    updated_items = [dict(item) for item in original_items]
    for index, row in result_rows_by_index.items():
        if 0 <= index < len(updated_items):
            updated_items[index] = row

    final_rows = [
        result_rows_by_index[index]
        for index in range(len(selected_items))
        if index in result_rows_by_index
    ]

    provider_summaries: dict[str, dict] = {}
    download_via_counts: dict[str, int] = {}
    for row in final_rows:
        provider_name = str(row.get("provider") or "unknown")
        provider_summary = provider_summaries.setdefault(
            provider_name,
            {
                "rows": 0,
                "download_supported": provider_name in SUPPORTED_DOWNLOAD_PROVIDERS,
                "statuses": {},
            },
        )
        provider_summary["rows"] += 1
        status = str(row.get("status") or "unknown")
        provider_summary["statuses"][status] = provider_summary["statuses"].get(status, 0) + 1
        download_via = str(row.get("download_via") or "").strip().lower()
        if download_via:
            download_via_counts[download_via] = download_via_counts.get(download_via, 0) + 1

    hydration_summary = {
        "hydrated_at": datetime.now(timezone.utc).isoformat(),
        "source_items_path": str(metadata_items_path),
        "query": query_text,
        "metadata_query_dir": str(metadata_query_dir),
        "library_dir": str(external_library_dir),
        "external_library_dir": str(external_library_dir),
        "rows_requested": len(selected_items),
        "rows_total": len(original_items),
        "provider_count": len(provider_counts),
        "providers": provider_summaries,
        "provider_rows": provider_counts,
        "download_via_rows": download_via_counts,
        "download_supported_providers": [
            provider_name for provider_name in sorted(provider_counts) if provider_name in SUPPORTED_DOWNLOAD_PROVIDERS
        ],
        "downloaded": sum(1 for row in final_rows if row["status"] == "downloaded"),
        "downloaded_no_text": sum(1 for row in final_rows if row["status"] == "downloaded_no_text"),
        "reused_existing": sum(1 for row in final_rows if row["status"] == "reused_existing"),
        "skipped_local_zotero_pdf": sum(1 for row in final_rows if row["status"] == "skipped_local_zotero_pdf"),
        "skipped_unsupported_provider": sum(1 for row in final_rows if row["status"] == "skipped_unsupported_provider"),
        "failed": sum(1 for row in final_rows if row["status"] == "failed"),
        "workers": args.workers,
        "delay_seconds": args.delay,
        "timeout_seconds": args.timeout,
        "max_retries": args.max_retries,
        "skip_local_pdf": not args.include_local_pdf,
        "supported_providers": sorted(SUPPORTED_DOWNLOAD_PROVIDERS),
        "url_templates": url_templates,
        "cookie_file": str(args.cookie_file.expanduser().resolve()) if args.cookie_file else "",
        "has_cookie_header": bool(cookie_header),
        "acs_summary": provider_download_summaries.get("acs", {}),
        "provider_download_summaries": provider_download_summaries,
    }
    updated_summary = dict(payload_summary)
    updated_summary["hydration"] = hydration_summary
    updated_summary["hydrated_at"] = hydration_summary["hydrated_at"]
    _write_json(metadata_query_dir / "summary.json", updated_summary)
    _write_jsonl(metadata_query_dir / "items.jsonl", updated_items)
    _write_json(metadata_query_dir / "items.json", {"summary": updated_summary, "items": updated_items})
    _status(f"Updated metadata manifest in place: {metadata_query_dir}")

    payload_out: dict[str, object] = {
        "fetch": {
            "metadata_query_dir": str(metadata_query_dir),
            "summary": hydration_summary,
        }
    }
    if args.no_reindex:
        print(json.dumps(payload_out, ensure_ascii=False, indent=2))
        return 0

    output_root = external_library_dir.parent
    global_index_path = (
        resolve_global_index_output_path(args.global_index)
        if args.global_index
        else output_root / "global.sqlite"
    )

    _status(f"Rebuilding materialized corpus indexes from: {external_library_dir}")
    reindex_result = rebuild_materialized_library(output_dir=external_library_dir)
    payload_out["reindex"] = reindex_result

    _status(f"Rebuilding global paper index: {global_index_path}")
    global_result = build_global_index(
        global_index_path=global_index_path,
        corpus_index_path=Path(reindex_result["index_path"]),
        metadata_dir=_metadata_root(output_root),
        progress=_status,
    )
    payload_out["global_index"] = global_result

    if args.rebuild_vectors:
        vector_dir = args.vectors.expanduser().resolve() if args.vectors else external_library_dir / "vectors-lsa"
        _status(f"Rebuilding vectors into: {vector_dir}")
        payload_out["vectorize"] = build_vector_index(
            index_path=Path(reindex_result["index_path"]),
            output_dir=vector_dir,
            backend=args.backend,
            dims=args.dims,
            max_features=args.max_features,
            model_name=args.model_name,
            batch_size=args.batch_size,
            progress=_status,
        )

    _status("Fetch complete. Next: letter-reader search \"your keyword query\"")
    print(json.dumps(payload_out, ensure_ascii=False, indent=2))
    return 0


def _add_hydrate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("metadata", type=Path, help="Path to output/metadata/<query-dir> or its items.json")
    parser.add_argument("--corpus", "--library", dest="library", type=Path, help="Canonical shared paper corpus. Defaults to ./output/corpus")
    parser.add_argument("--limit", type=int, help="Only process the first N metadata records")
    parser.add_argument("--chunk-size", type=int, default=1800, help="Target chunk size in characters")
    parser.add_argument("--workers", type=int, default=1, help="Number of download workers. Default stays at 1.")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between provider requests across all workers")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout in seconds")
    parser.add_argument("--max-retries", type=int, default=3, help="How many retries for transient provider errors")
    parser.add_argument("--cookie-file", type=Path, help="Optional Netscape/Mozilla cookie jar exported from a logged-in browser session")
    parser.add_argument("--cookie-header", default="", help="Optional raw Cookie header string")
    parser.add_argument(
        "--curl-file",
        type=Path,
        help="Optional text file containing a browser 'Copy as cURL (bash)' request from an accessible PDF",
    )
    parser.add_argument("--header", action="append", help="Extra request header, repeated. Use Name:Value or Name=Value")
    parser.add_argument(
        "--user-agent",
        help="User-Agent sent to the provider. If omitted, reuse the value from --curl-file when available.",
    )
    parser.add_argument(
        "--pdf-url-template",
        action="append",
        help="Provider-specific PDF URL template with {doi}. For ACS the defaults include article_openPDF, /doi/pdf/{doi}, and /doi/epdf/{doi}.",
    )
    parser.add_argument(
        "--include-local-pdf",
        action="store_true",
        help="Also download items that Zotero already reports as having a local PDF",
    )
    parser.add_argument(
        "--scihub-fallback",
        action="store_true",
        help="Use Sci-Hub as a fallback for providers without a native downloader (aip, rsc, wiley, etc.)",
    )
    parser.add_argument("--no-reindex", action="store_true", help="Do not rebuild corpus/global search indexes after downloading")
    parser.add_argument("--global-index", type=Path, help="Unified paper index path. Defaults to ./output/global.sqlite")
    parser.add_argument("--rebuild-vectors", action="store_true", help="Also rebuild vectors after corpus index rebuild")
    parser.add_argument("--vectors", type=Path, help="Vector output directory. Defaults to <corpus>/vectors-lsa")
    parser.add_argument(
        "--backend",
        choices=["lsa", "sentence-transformers"],
        default="lsa",
        help="Vector backend when --rebuild-vectors is set",
    )
    parser.add_argument("--dims", type=int, default=256, help="Target vector dimension for the lsa backend")
    parser.add_argument("--max-features", type=int, default=50000, help="Maximum tf-idf features for the lsa backend")
    parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Model name for the sentence-transformers backend",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for embedding generation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Three-step literature collector: collect -> fetch -> search.",
        epilog=(
            "Primary workflow:\n"
            "  letter-reader collect \"keyword query\"\n"
            "  letter-reader fetch output/metadata/<query-dir>\n"
            "  letter-reader search \"keyword query\""
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser(
        "collect",
        help="Primary: search remote metadata for a topic and store the result set locally.",
    )
    collect_parser.add_argument("query", help="Topic query, for example 'cis-stilbene photodynamics'")
    collect_parser.add_argument("--output", type=Path, help="Metadata query root directory. Defaults to ./output/metadata")
    collect_parser.add_argument("--rows", type=int, default=100, help="How many metadata records to collect")
    collect_parser.add_argument("--from-pub-date", help="Optional lower publication date bound, YYYY-MM-DD")
    collect_parser.add_argument("--until-pub-date", help="Optional upper publication date bound, YYYY-MM-DD")
    collect_parser.add_argument("--provider", help="Optional provider filter such as acs or aip")
    collect_parser.add_argument("--zotero-db", type=Path, help="Optional path to zotero.sqlite for local-library status checks")
    collect_parser.add_argument("--mailto", default="metadata@example.com", help="Contact email passed to metadata APIs")
    collect_parser.add_argument("--crossref-delay", type=float, default=1.0, help="Seconds to sleep between Crossref page requests")
    collect_parser.add_argument("--openalex-delay", type=float, default=0.5, help="Seconds to sleep between OpenAlex lookups")
    collect_parser.add_argument("--openalex-workers", type=int, default=1, help="Number of OpenAlex lookup workers. Default stays at 1.")
    collect_parser.add_argument("--global-index", type=Path, help="Unified paper index path. Defaults to ./output/global.sqlite")
    collect_parser.set_defaults(func=_collect_command)

    hydrate_parser = subparsers.add_parser(
        "fetch",
        aliases=["hydrate"],
        help="Primary: download PDFs and extract full text into the local corpus.",
    )
    _add_hydrate_arguments(hydrate_parser)
    hydrate_parser.set_defaults(func=_hydrate_command)

    search_parser = subparsers.add_parser(
        "search",
        aliases=["search-papers"],
        help="Primary: search papers already known to the local corpus and global index.",
    )
    search_parser.add_argument("--global-index", type=Path, help="Path to the unified paper index. Defaults to ./output/global.sqlite")
    search_parser.add_argument("query", help="Paper-level search query")
    search_parser.add_argument("--limit", type=int, default=10, help="Maximum number of matches")
    search_parser.add_argument("--json", action="store_true", help="Emit JSON results")
    search_parser.set_defaults(func=_search_papers_command)

    build_parser = subparsers.add_parser(
        "import-zotero",
        aliases=["build"],
        help="Secondary: import Zotero attachments and metadata into the local corpus.",
    )
    build_parser.add_argument("--zotero-db", type=Path, help="Path to zotero.sqlite. Auto-discovered if omitted.")
    build_parser.add_argument("--storage", type=Path, help="Path to Zotero storage/. Auto-discovered if omitted.")
    build_parser.add_argument("--output", type=Path, help="Output directory for the canonical corpus. Defaults to ./output/corpus")
    build_parser.add_argument("--global-index", type=Path, help="Unified paper index path. Defaults to ./output/global.sqlite")
    build_parser.add_argument("--chunk-size", type=int, default=1800, help="Target chunk size in characters")
    build_parser.add_argument(
        "--no-attachment-symlinks",
        action="store_true",
        help="Do not create primary attachment symlinks inside paper folders",
    )
    build_parser.set_defaults(func=_build_command)

    refresh_parser = subparsers.add_parser("refresh", help="Secondary: re-import Zotero content and rebuild vector/global indexes.")
    refresh_parser.add_argument("--zotero-db", type=Path, help="Path to zotero.sqlite. Auto-discovered if omitted.")
    refresh_parser.add_argument("--storage", type=Path, help="Path to Zotero storage/. Auto-discovered if omitted.")
    refresh_parser.add_argument("--output", type=Path, help="Output directory for the canonical corpus. Defaults to ./output/corpus")
    refresh_parser.add_argument("--vectors", type=Path, help="Vector output directory. Defaults to ./output/corpus/vectors-lsa")
    refresh_parser.add_argument("--global-index", type=Path, help="Unified paper index path. Defaults to ./output/global.sqlite")
    refresh_parser.add_argument("--chunk-size", type=int, default=1800, help="Target chunk size in characters")
    refresh_parser.add_argument(
        "--no-attachment-symlinks",
        action="store_true",
        help="Do not create primary attachment symlinks inside paper folders",
    )
    refresh_parser.add_argument(
        "--backend",
        choices=["lsa", "sentence-transformers"],
        default="lsa",
        help="Vector backend. 'lsa' works locally with scikit-learn; 'sentence-transformers' requires that package.",
    )
    refresh_parser.add_argument("--dims", type=int, default=256, help="Target vector dimension for the lsa backend")
    refresh_parser.add_argument("--max-features", type=int, default=50000, help="Maximum tf-idf features for the lsa backend")
    refresh_parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Model name for the sentence-transformers backend",
    )
    refresh_parser.add_argument("--batch-size", type=int, default=64, help="Batch size for embedding generation")
    refresh_parser.set_defaults(func=_refresh_command)

    chunk_search_parser = subparsers.add_parser("search-chunks", help="Secondary: search chunk-level fulltext matches inside the local corpus.")
    chunk_search_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    chunk_search_parser.add_argument("query", help="FTS query")
    chunk_search_parser.add_argument("--limit", type=int, default=10, help="Maximum number of matches")
    chunk_search_parser.add_argument("--json", action="store_true", help="Emit JSON results")
    chunk_search_parser.set_defaults(func=_search_command)

    vectorize_parser = subparsers.add_parser("vectorize", help="Secondary: build a vector index from chunk text.")
    vectorize_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    vectorize_parser.add_argument("--output", type=Path, help="Output directory for vectors. Defaults to ./output/corpus/vectors-lsa")
    vectorize_parser.add_argument(
        "--backend",
        choices=["lsa", "sentence-transformers"],
        default="lsa",
        help="Vector backend. 'lsa' works locally with scikit-learn; 'sentence-transformers' requires that package.",
    )
    vectorize_parser.add_argument("--dims", type=int, default=256, help="Target vector dimension for the lsa backend")
    vectorize_parser.add_argument("--max-features", type=int, default=50000, help="Maximum tf-idf features for the lsa backend")
    vectorize_parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Model name for the sentence-transformers backend",
    )
    vectorize_parser.add_argument("--batch-size", type=int, default=64, help="Batch size for embedding generation")
    vectorize_parser.set_defaults(func=_vectorize_command)

    vector_search_parser = subparsers.add_parser("vector-search", help="Secondary: search the vector index only.")
    vector_search_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    vector_search_parser.add_argument("--vectors", type=Path, help="Path to a vector index directory. Defaults to ./output/corpus/vectors-lsa")
    vector_search_parser.add_argument("query", help="Semantic search query")
    vector_search_parser.add_argument("--limit", type=int, default=10, help="Maximum number of matches")
    vector_search_parser.add_argument("--json", action="store_true", help="Emit JSON results")
    vector_search_parser.set_defaults(func=_vector_search_command)

    hybrid_parser = subparsers.add_parser("hybrid-search", help="Secondary: combine FTS and vector search.")
    hybrid_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    hybrid_parser.add_argument("--vectors", type=Path, help="Path to a vector index directory. Defaults to ./output/corpus/vectors-lsa")
    hybrid_parser.add_argument("query", help="Hybrid search query")
    hybrid_parser.add_argument("--limit", type=int, default=10, help="Maximum number of matches")
    hybrid_parser.add_argument("--fts-candidates", type=int, default=30, help="How many FTS hits to fuse")
    hybrid_parser.add_argument("--vector-candidates", type=int, default=30, help="How many vector hits to fuse")
    hybrid_parser.add_argument("--fts-weight", type=float, default=1.0, help="RRF weight for the FTS retriever")
    hybrid_parser.add_argument("--vector-weight", type=float, default=1.0, help="RRF weight for the vector retriever")
    hybrid_parser.add_argument("--rrf-k", type=int, default=60, help="RRF rank constant")
    hybrid_parser.add_argument("--json", action="store_true", help="Emit JSON results")
    hybrid_parser.set_defaults(func=_hybrid_search_command)

    ask_parser = subparsers.add_parser("ask", help="Secondary: return deduplicated paper-level results for a natural-language query.")
    ask_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    ask_parser.add_argument("--vectors", type=Path, help="Path to a vector index directory. Defaults to ./output/corpus/vectors-lsa")
    ask_parser.add_argument("query", help="Natural-language literature query")
    ask_parser.add_argument("--papers", type=int, default=10, help="How many distinct papers to return")
    ask_parser.add_argument("--evidence-per-paper", type=int, default=2, help="How many supporting chunks to show for each paper")
    ask_parser.add_argument("--fts-candidates", type=int, default=80, help="How many FTS hits to consider before paper aggregation")
    ask_parser.add_argument("--vector-candidates", type=int, default=80, help="How many vector hits to consider before paper aggregation")
    ask_parser.add_argument("--fts-weight", type=float, default=1.0, help="RRF weight for the FTS retriever")
    ask_parser.add_argument("--vector-weight", type=float, default=1.0, help="RRF weight for the vector retriever")
    ask_parser.add_argument("--rrf-k", type=int, default=60, help="RRF rank constant")
    ask_parser.add_argument("--json", action="store_true", help="Emit JSON results")
    ask_parser.set_defaults(func=_ask_command)

    show_parser = subparsers.add_parser("show", help="Secondary: show one paper record from the local corpus.")
    show_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    show_parser.add_argument("corpus_id", help="Corpus id such as lib1-ABCD1234")
    show_parser.set_defaults(func=_show_command)
    return parser


def main() -> int:
    parser = build_parser()
    argv = sys.argv[1:]
    argv = _rewrite_collect_acs_alias(argv)
    if argv and argv[0] == "hydrate-acs":
        argv = ["fetch", *argv[1:]]
    args = parser.parse_args(argv)
    return args.func(args)
