from __future__ import annotations

import json
from collections.abc import Callable
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .search import _connect_index, _load_chunk_details, make_text_snippet, search_chunks


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _fetch_chunk_corpus(index_path: Path) -> list[dict]:
    connection = _connect_index(index_path)
    try:
        rows = connection.execute(
            """
            SELECT
                c.chunk_id,
                c.corpus_id,
                c.order_index,
                COALESCE(c.heading, '') AS heading,
                c.text,
                p.title,
                COALESCE(p.authors_text, '') AS authors_text,
                COALESCE(p.tags_text, '') AS tags_text,
                p.paper_path,
                p.fulltext_path,
                p.metadata_path
            FROM chunks AS c
            JOIN papers AS p
                ON p.corpus_id = c.corpus_id
            ORDER BY c.corpus_id, c.order_index
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def _load_paper_details(index_path: Path, corpus_ids: list[str]) -> dict[str, dict]:
    if not corpus_ids:
        return {}

    connection = _connect_index(index_path)
    try:
        placeholders = ", ".join("?" for _ in corpus_ids)
        rows = connection.execute(
            f"""
            SELECT
                corpus_id,
                title,
                citation,
                year,
                doi,
                item_type,
                publication_title,
                abstract,
                paper_path,
                metadata_path,
                fulltext_path,
                attachment_path,
                source_attachment_path
            FROM papers
            WHERE corpus_id IN ({placeholders})
            """,
            corpus_ids,
        ).fetchall()
        return {row["corpus_id"]: dict(row) for row in rows}
    finally:
        connection.close()


def _document_text(row: dict) -> str:
    parts = [
        row["title"],
        row["authors_text"],
        row["tags_text"],
        row["heading"],
        row["text"],
    ]
    return "\n".join(part for part in parts if part)


def _normalize_rows(vectors):
    import numpy as np

    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def _build_lsa_backend(
    documents: list[str],
    output_dir: Path,
    dims: int,
    max_features: int,
) -> dict:
    import joblib
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        strip_accents="unicode",
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(documents)
    if tfidf.shape[0] < 2 or tfidf.shape[1] < 2:
        raise RuntimeError("Not enough chunk text to build an LSA vector index.")

    component_count = min(dims, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    component_count = max(2, component_count)

    svd = TruncatedSVD(n_components=component_count, random_state=0)
    vectors = _normalize_rows(svd.fit_transform(tfidf))

    np.save(output_dir / "vectors.npy", vectors.astype(np.float32))
    joblib.dump(vectorizer, output_dir / "vectorizer.joblib")
    joblib.dump(svd, output_dir / "svd.joblib")

    return {
        "backend": "lsa",
        "dims": int(vectors.shape[1]),
        "max_features": max_features,
        "explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
    }


def _build_sentence_transformers_backend(
    documents: list[str],
    output_dir: Path,
    model_name: str,
    batch_size: int,
) -> dict:
    import numpy as np

    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Use --backend lsa or install sentence-transformers."
        ) from exc

    model = SentenceTransformer(model_name)
    vectors = model.encode(
        documents,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    vectors = _normalize_rows(vectors)
    np.save(output_dir / "vectors.npy", vectors.astype(np.float32))
    return {
        "backend": "sentence-transformers",
        "dims": int(vectors.shape[1]),
        "model_name": model_name,
        "batch_size": batch_size,
    }


def build_vector_index(
    index_path: Path,
    output_dir: Path,
    backend: str = "lsa",
    dims: int = 256,
    max_features: int = 50000,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    progress: Callable[[str], None] | None = None,
) -> dict:
    if progress:
        progress(f"Loading chunk corpus from {index_path}")
    chunk_rows = _fetch_chunk_corpus(index_path)
    documents = [_document_text(row) for row in chunk_rows]
    output_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(f"Loaded {len(chunk_rows)} chunks, building {backend} vectors")

    if backend == "lsa":
        backend_meta = _build_lsa_backend(documents, output_dir, dims=dims, max_features=max_features)
    elif backend == "sentence-transformers":
        backend_meta = _build_sentence_transformers_backend(
            documents,
            output_dir,
            model_name=model_name,
            batch_size=batch_size,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    chunk_ids = [row["chunk_id"] for row in chunk_rows]
    (output_dir / "chunk_ids.json").write_text(
        json.dumps(chunk_ids, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source_index": str(index_path),
        "document_count": len(chunk_rows),
        **backend_meta,
    }
    _write_json(output_dir / "metadata.json", metadata)
    if progress:
        progress(f"Wrote vector index to {output_dir}")

    return {
        "vector_dir": str(output_dir),
        **metadata,
    }


def _load_chunk_ids(vector_dir: Path) -> list[str]:
    return json.loads((vector_dir / "chunk_ids.json").read_text(encoding="utf-8"))


def _encode_query_lsa(vector_dir: Path, query: str):
    import joblib
    import numpy as np

    vectorizer = joblib.load(vector_dir / "vectorizer.joblib")
    svd = joblib.load(vector_dir / "svd.joblib")
    tfidf = vectorizer.transform([query])
    if tfidf.nnz == 0:
        return np.zeros(svd.n_components, dtype=np.float32)
    vector = svd.transform(tfidf)
    return _normalize_rows(vector)[0]


def _encode_query_sentence_transformers(vector_dir: Path, query: str, model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Install it before using this vector backend."
        ) from exc

    model = SentenceTransformer(model_name)
    vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    return _normalize_rows(vector)[0]


def _load_query_vector(vector_dir: Path, query: str):
    metadata = _load_json(vector_dir / "metadata.json")
    backend = metadata["backend"]

    if backend == "lsa":
        return _encode_query_lsa(vector_dir, query), metadata
    if backend == "sentence-transformers":
        return _encode_query_sentence_transformers(vector_dir, query, metadata["model_name"]), metadata
    raise ValueError(f"Unsupported backend: {backend}")


def search_vectors(
    index_path: Path,
    vector_dir: Path,
    query: str,
    limit: int = 10,
) -> list[dict]:
    import numpy as np

    query_vector, metadata = _load_query_vector(vector_dir, query)
    if not np.any(query_vector):
        return []

    vectors = np.load(vector_dir / "vectors.npy", mmap_mode="r")
    chunk_ids = _load_chunk_ids(vector_dir)
    if vectors.shape[0] != len(chunk_ids):
        raise RuntimeError("Vector index is inconsistent: chunk id count does not match vector rows.")

    limit = max(1, min(limit, len(chunk_ids)))
    scores = vectors @ query_vector
    candidate_indexes = np.argpartition(scores, -limit)[-limit:]
    candidate_indexes = candidate_indexes[np.argsort(scores[candidate_indexes])[::-1]]

    candidate_chunk_ids = [chunk_ids[index] for index in candidate_indexes]
    details = _load_chunk_details(index_path, candidate_chunk_ids)

    results: list[dict] = []
    for rank, index in enumerate(candidate_indexes, start=1):
        chunk_id = chunk_ids[index]
        detail = details.get(chunk_id)
        if not detail:
            continue
        detail = dict(detail)
        detail["vector_score"] = float(scores[index])
        detail["vector_rank"] = rank
        detail["vector_backend"] = metadata["backend"]
        detail["snippet"] = make_text_snippet(detail.get("text", ""), query)
        results.append(detail)
    return results


def hybrid_search(
    index_path: Path,
    vector_dir: Path,
    query: str,
    limit: int = 10,
    fts_candidates: int = 30,
    vector_candidates: int = 30,
    fts_weight: float = 1.0,
    vector_weight: float = 1.0,
    rrf_k: int = 60,
) -> list[dict]:
    fts_results = search_chunks(index_path=index_path, query=query, limit=fts_candidates)
    vector_results = search_vectors(index_path=index_path, vector_dir=vector_dir, query=query, limit=vector_candidates)

    fused_scores: dict[str, float] = defaultdict(float)
    component_info: dict[str, dict] = defaultdict(dict)

    for rank, row in enumerate(fts_results, start=1):
        chunk_id = row["chunk_id"]
        fused_scores[chunk_id] += fts_weight / (rrf_k + rank)
        component_info[chunk_id]["fts_rank"] = rank
        component_info[chunk_id]["fts_score"] = row["score"]

    for rank, row in enumerate(vector_results, start=1):
        chunk_id = row["chunk_id"]
        fused_scores[chunk_id] += vector_weight / (rrf_k + rank)
        component_info[chunk_id]["vector_rank"] = rank
        component_info[chunk_id]["vector_score"] = row["vector_score"]

    ranked_chunk_ids = sorted(fused_scores, key=lambda chunk_id: fused_scores[chunk_id], reverse=True)[:limit]
    details = _load_chunk_details(index_path, ranked_chunk_ids)

    results: list[dict] = []
    for chunk_id in ranked_chunk_ids:
        detail = details.get(chunk_id)
        if not detail:
            continue
        row = dict(detail)
        row["hybrid_score"] = fused_scores[chunk_id]
        row["snippet"] = make_text_snippet(row.get("text", ""), query)
        row.update(component_info[chunk_id])
        results.append(row)
    return results


def ask_papers(
    index_path: Path,
    vector_dir: Path,
    query: str,
    paper_limit: int = 10,
    evidence_per_paper: int = 2,
    fts_candidates: int = 80,
    vector_candidates: int = 80,
    fts_weight: float = 1.0,
    vector_weight: float = 1.0,
    rrf_k: int = 60,
) -> dict:
    chunk_results = hybrid_search(
        index_path=index_path,
        vector_dir=vector_dir,
        query=query,
        limit=max(fts_candidates, vector_candidates),
        fts_candidates=fts_candidates,
        vector_candidates=vector_candidates,
        fts_weight=fts_weight,
        vector_weight=vector_weight,
        rrf_k=rrf_k,
    )

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in chunk_results:
        grouped[row["corpus_id"]].append(row)

    paper_ids = list(grouped)
    paper_details = _load_paper_details(index_path, paper_ids)

    paper_rows: list[dict] = []
    for corpus_id, rows in grouped.items():
        rows = sorted(rows, key=lambda row: row["hybrid_score"], reverse=True)
        evidence_rows = rows[: max(1, evidence_per_paper)]
        lead = rows[0]
        paper_score = sum(row["hybrid_score"] / (rank + 1) for rank, row in enumerate(rows[:5]))
        detail = paper_details.get(corpus_id, {})
        paper_rows.append(
            {
                "corpus_id": corpus_id,
                "paper_score": paper_score,
                "title": lead["title"],
                "citation": detail.get("citation", lead["title"]),
                "year": detail.get("year", ""),
                "doi": detail.get("doi", ""),
                "item_type": detail.get("item_type", ""),
                "publication_title": detail.get("publication_title", ""),
                "abstract": detail.get("abstract", ""),
                "paper_path": detail.get("paper_path", lead["paper_path"]),
                "metadata_path": detail.get("metadata_path", lead["metadata_path"]),
                "fulltext_path": detail.get("fulltext_path", lead["fulltext_path"]),
                "attachment_path": detail.get("attachment_path", ""),
                "source_attachment_path": detail.get("source_attachment_path", ""),
                "evidence": [
                    {
                        "chunk_id": row["chunk_id"],
                        "order_index": row["order_index"],
                        "heading": row.get("heading", ""),
                        "start_line": row["start_line"],
                        "end_line": row["end_line"],
                        "hybrid_score": row["hybrid_score"],
                        "fts_rank": row.get("fts_rank"),
                        "vector_rank": row.get("vector_rank"),
                        "snippet": row["snippet"],
                    }
                    for row in evidence_rows
                ],
                "matched_chunk_count": len(rows),
            }
        )

    paper_rows.sort(key=lambda row: row["paper_score"], reverse=True)
    return {
        "query": query,
        "paper_count": min(paper_limit, len(paper_rows)),
        "papers": paper_rows[:paper_limit],
    }
