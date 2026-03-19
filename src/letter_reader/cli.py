from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .acs_metadata import collect_acs_metadata
from .build import build_corpus
from .paths import (
    discover_zotero_db,
    resolve_acs_output_dir,
    resolve_index_path,
    resolve_output_dir,
    resolve_storage_dir,
    resolve_vectors_dir,
    resolve_vectors_output_dir,
    resolve_zotero_db,
)
from .vector_index import ask_papers, build_vector_index, hybrid_search, search_vectors
from .search import get_paper, search_chunks


def _status(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _build_command(args: argparse.Namespace) -> int:
    zotero_db = resolve_zotero_db(args.zotero_db)
    storage_dir = resolve_storage_dir(args.storage, zotero_db=zotero_db)
    output_dir = resolve_output_dir(args.output)
    _status(f"Using Zotero DB: {zotero_db}")
    _status(f"Using storage: {storage_dir}")
    _status(f"Building corpus into: {output_dir}")
    result = build_corpus(
        zotero_db=zotero_db,
        storage_dir=storage_dir,
        output_dir=output_dir,
        chunk_size=args.chunk_size,
        symlink_attachments=not args.no_attachment_symlinks,
    )
    _status("Corpus build complete")
    print(json.dumps(result, ensure_ascii=False, indent=2))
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


def _vectorize_command(args: argparse.Namespace) -> int:
    index_path = resolve_index_path(args.index)
    output_dir = resolve_vectors_output_dir(args.output)
    _status(f"Using corpus index: {index_path}")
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


def _collect_acs_command(args: argparse.Namespace) -> int:
    zotero_db = None
    if args.zotero_db:
        zotero_db = resolve_zotero_db(args.zotero_db)
    else:
        zotero_db = discover_zotero_db()
    output_dir = resolve_acs_output_dir(args.output)
    _status(f"Collecting ACS metadata for query: {args.query}")
    _status(f"Output directory: {output_dir}")
    if zotero_db:
        _status(f"Checking local Zotero status against: {zotero_db}")
    result = collect_acs_metadata(
        query=args.query,
        output_dir=output_dir,
        rows=args.rows,
        from_pub_date=args.from_pub_date,
        until_pub_date=args.until_pub_date,
        zotero_db=zotero_db,
        mailto=args.mailto,
        crossref_delay=args.crossref_delay,
        openalex_delay=args.openalex_delay,
        openalex_workers=args.openalex_workers,
        progress=_status,
    )
    _status("ACS metadata collection complete")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _refresh_command(args: argparse.Namespace) -> int:
    zotero_db = resolve_zotero_db(args.zotero_db)
    storage_dir = resolve_storage_dir(args.storage, zotero_db=zotero_db)
    output_dir = resolve_output_dir(args.output)
    vector_dir = resolve_vectors_output_dir(args.vectors)

    _status(f"Using Zotero DB: {zotero_db}")
    _status(f"Using storage: {storage_dir}")
    _status(f"Building corpus into: {output_dir}")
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
    _status("Refresh complete")
    print(
        json.dumps(
            {
                "build": build_result,
                "vectorize": vector_result,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an AI-agent-friendly Zotero corpus.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build a corpus from Zotero.")
    build_parser.add_argument("--zotero-db", type=Path, help="Path to zotero.sqlite. Auto-discovered if omitted.")
    build_parser.add_argument("--storage", type=Path, help="Path to Zotero storage/. Auto-discovered if omitted.")
    build_parser.add_argument("--output", type=Path, help="Output directory for the corpus. Defaults to ./output/corpus")
    build_parser.add_argument("--chunk-size", type=int, default=1800, help="Target chunk size in characters")
    build_parser.add_argument(
        "--no-attachment-symlinks",
        action="store_true",
        help="Do not create primary attachment symlinks inside paper folders",
    )
    build_parser.set_defaults(func=_build_command)

    refresh_parser = subparsers.add_parser("refresh", help="Rebuild the corpus and the vector index in one command.")
    refresh_parser.add_argument("--zotero-db", type=Path, help="Path to zotero.sqlite. Auto-discovered if omitted.")
    refresh_parser.add_argument("--storage", type=Path, help="Path to Zotero storage/. Auto-discovered if omitted.")
    refresh_parser.add_argument("--output", type=Path, help="Output directory for the corpus. Defaults to ./output/corpus")
    refresh_parser.add_argument("--vectors", type=Path, help="Vector output directory. Defaults to ./output/corpus/vectors-lsa")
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

    search_parser = subparsers.add_parser("search", help="Search a built corpus.")
    search_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    search_parser.add_argument("query", help="FTS query")
    search_parser.add_argument("--limit", type=int, default=10, help="Maximum number of matches")
    search_parser.add_argument("--json", action="store_true", help="Emit JSON results")
    search_parser.set_defaults(func=_search_command)

    vectorize_parser = subparsers.add_parser("vectorize", help="Build a vector index from chunk text.")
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

    vector_search_parser = subparsers.add_parser("vector-search", help="Search the vector index only.")
    vector_search_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    vector_search_parser.add_argument("--vectors", type=Path, help="Path to a vector index directory. Defaults to ./output/corpus/vectors-lsa")
    vector_search_parser.add_argument("query", help="Semantic search query")
    vector_search_parser.add_argument("--limit", type=int, default=10, help="Maximum number of matches")
    vector_search_parser.add_argument("--json", action="store_true", help="Emit JSON results")
    vector_search_parser.set_defaults(func=_vector_search_command)

    hybrid_parser = subparsers.add_parser("hybrid-search", help="Combine FTS and vector search.")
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

    ask_parser = subparsers.add_parser("ask", help="Return deduplicated paper-level results for a natural-language query.")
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

    acs_parser = subparsers.add_parser("collect-acs", help="Collect ACS article metadata only, without downloading full text.")
    acs_parser.add_argument("query", help="Topic query, for example 'cis-stilbene photodynamics'")
    acs_parser.add_argument("--output", type=Path, help="Output directory for ACS metadata. Defaults to ./output/acs-metadata")
    acs_parser.add_argument("--rows", type=int, default=100, help="How many ACS metadata records to collect")
    acs_parser.add_argument("--from-pub-date", help="Optional lower publication date bound, YYYY-MM-DD")
    acs_parser.add_argument("--until-pub-date", help="Optional upper publication date bound, YYYY-MM-DD")
    acs_parser.add_argument("--zotero-db", type=Path, help="Optional path to zotero.sqlite for local-library status checks")
    acs_parser.add_argument("--mailto", default="metadata@example.com", help="Contact email passed to metadata APIs")
    acs_parser.add_argument("--crossref-delay", type=float, default=1.0, help="Seconds to sleep between Crossref page requests")
    acs_parser.add_argument("--openalex-delay", type=float, default=0.5, help="Seconds to sleep between OpenAlex lookups")
    acs_parser.add_argument("--openalex-workers", type=int, default=1, help="Number of OpenAlex lookup workers. Default stays at 1.")
    acs_parser.set_defaults(func=_collect_acs_command)

    show_parser = subparsers.add_parser("show", help="Show one paper record from the built corpus.")
    show_parser.add_argument("--index", type=Path, help="Path to library.sqlite. Defaults to ./output/corpus/library.sqlite")
    show_parser.add_argument("corpus_id", help="Corpus id such as lib1-ABCD1234")
    show_parser.set_defaults(func=_show_command)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)
