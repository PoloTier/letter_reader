# Research Notes

Date: 2026-03-19

## Question

How should a Zotero-backed literature library be reorganized so that AI agents can search it quickly, open the right source file, and keep every answer traceable back to the original paper?

## Current approaches

### 1. Keep Zotero as the source of truth, and export metadata only

This is the lightest approach. Zotero exposes standard data formats such as CSL JSON, BibTeX, BibLaTeX, RIS, and RDF, which makes it easy to export bibliographic metadata into other systems.

Use cases:

- citation management
- bibliography generation
- syncing metadata into other tools

Limit:

- metadata export alone is not enough for AI reading, because agents still need stable access to full text, notes, annotations, and chunk spans

Source:

- Zotero data formats: https://www.zotero.org/support/dev/data_formats

### 2. Use Zotero directly as a search interface

Zotero already stores attachments in its data directory and can index PDF and text content for full-text search. This is good for human search inside Zotero itself.

Use cases:

- quick lookup in the desktop client
- existing PDF full-text cache

Limit:

- the storage layout is not agent-oriented
- agents do not get a stable corpus manifest, chunk ids, or machine-friendly per-paper folders

Sources:

- Zotero data directory: https://www.zotero.org/support/zotero_data
- Zotero attachments: https://www.zotero.org/support/attaching_files
- Zotero full-text search preferences: https://www.zotero.org/support/preferences/search

### 3. Plugin-style AI on top of Zotero

Some newer tools integrate AI directly into Zotero. PapersGPT for Zotero is a concrete example: it indexes title, author, abstract, collections, annotations, notes, and tags for BM25-style retrieval.

Use cases:

- ask questions inside Zotero
- annotation-aware retrieval

Limit:

- good as an interface layer, but still not a general-purpose local corpus format that any agent can inspect with normal file and SQL tools

Source:

- PapersGPT for Zotero: https://github.com/papersgpt/papersgpt-for-zotero

### 4. Parse documents into richer Markdown / JSON structures

Tools like Docling focus on converting documents into structured outputs such as Markdown and JSON, preserving more of the document structure than raw PDF extraction.

Use cases:

- higher quality document parsing
- layout-aware or OCR-aware pipelines
- downstream RAG systems that benefit from structured blocks

Limit:

- parsing quality can be better, but the cost and complexity are higher
- for a Zotero library that already has full-text caches, reparsing every file is often unnecessary as a first pass

Source:

- Docling project: https://github.com/docling-project/docling

### 5. Pure vector database ingestion

Another common approach is to push everything into an embedding index such as pgvector or Weaviate. This improves semantic recall, especially on larger corpora.

Use cases:

- semantic similarity
- cross-terminology retrieval
- large-scale RAG

Limits:

- a vector store alone is a poor source-of-truth format
- it is harder to audit, diff, and inspect than plain files plus SQLite
- exact lexical matching, citation lookup, and provenance are often weaker if vector search is the only layer

Sources:

- pgvector: https://github.com/pgvector/pgvector
- Weaviate hybrid search: https://docs.weaviate.io/weaviate/search/hybrid

### 6. Hybrid retrieval: lexical first, embeddings optional

Modern retrieval systems increasingly combine BM25-style lexical search with vector search. For a personal literature library, this is usually the strongest design, but only if the lexical layer remains explicit and inspectable.

Use cases:

- precise lookup of titles, symbols, methods, equations, abbreviations
- semantic backup when terminology varies

Tradeoff:

- more moving parts than plain SQLite FTS
- requires an embedding model or remote API

Sources:

- SQLite FTS5 and BM25: https://sqlite.org/fts5.html
- Weaviate hybrid search: https://docs.weaviate.io/weaviate/search/hybrid

## Recommendation

The best base architecture for this Zotero library is:

1. Zotero remains the metadata source of truth
2. A local exported corpus becomes the AI-facing read layer
3. Each paper gets a stable folder with metadata, readable markdown, normalized full text, and chunk spans
4. SQLite FTS5 provides fast, local, inspectable lexical search
5. Embeddings remain optional and can be added later without changing the exported corpus format

That is exactly what this project implements.
