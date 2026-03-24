# Letter Reader

`letter-reader` is a local literature collector. It gathers metadata, fetches PDFs and full text, materializes a canonical paper corpus on disk, and builds indexes that are easy for both humans and agents to search.

Zotero is still supported, but it is now an optional importer rather than the center of the workflow.

## What It Produces

The canonical corpus lives under `output/corpus/` by default and keeps a stable paper folder for each imported or fetched paper:

- `metadata.json`: normalized paper metadata and provenance
- `paper.md`: concise reading view
- `fulltext.txt`: normalized attachment text
- `chunks.jsonl`: stable chunk spans into `fulltext.txt`
- `source.pdf`: downloaded or imported PDF when available

At the corpus root it also writes:

- `manifest.jsonl`: one paper per line
- `chunks.jsonl`: one chunk per line across the whole corpus
- `library.sqlite`: corpus-level SQLite index for chunk search
- `stats.json`: corpus build summary
- `AGENT_README.md`: retrieval notes for agents

At the workspace root it also maintains:

- `output/metadata/<query>/...`: collected metadata per query
- `output/global.sqlite`: paper-level search index across metadata-only and fulltext records

## Default Workflow

The collector-first path is:

1. `collect`: gather metadata for a topic
2. `fetch`: download PDFs and extract full text for supported providers
3. `search`: search papers in the unified global index

Everything else in the repository should be treated as secondary to that path.

## Canonical Record Fields

Across collected metadata rows, fetched fulltext papers, and Zotero-imported papers, the project now tries to preserve the same core envelope:

- `paper_key`: stable paper identity, DOI-first with a hashed fallback
- `record_type`: currently `paper`
- `availability`: `metadata_only` or `fulltext`
- `provenance`: how the record entered the corpus, for example collection query, fetch stage, or Zotero import details

## Install

```bash
cd /home/lhc/letter_reader
python3 -m pip install -e .
```

## Default Paths

- canonical corpus: `./output/corpus`
- vector index: `./output/corpus/vectors-lsa`
- metadata query folders: `./output/metadata`
- unified paper index: `./output/global.sqlite`

Older `./output/library` paths are still recognized for compatibility.

## Directory Layout

```text
output/
  corpus/
    AGENT_README.md
    chunks.jsonl
    library.sqlite
    manifest.jsonl
    stats.json
    vectors-lsa/
    papers/
      <paper-id>/
        metadata.json
        paper.md
        fulltext.txt
        chunks.jsonl
        source.pdf
  metadata/
    <query-slug>/
      summary.json
      items.json
      items.jsonl
  global.sqlite
```

## Core Workflow

### Collect Metadata

```bash
cd /home/lhc/letter_reader
letter-reader collect "cis-stilbene photodynamics" --rows 50
```

This creates `output/metadata/<query-slug>/` and refreshes `output/global.sqlite`.

Provider inference is broad, but native fulltext fetching is currently implemented for:

- `acs`
- `arxiv`
- `chemrxiv`
- `scihub`

### Fetch Full Text

```bash
cd /home/lhc/letter_reader
letter-reader fetch output/metadata/cis-stilbene-photodynamics --workers 1 --delay 2.0
```

`fetch` reads one collected metadata folder, groups items by provider, downloads PDFs where supported, extracts text, writes canonical paper folders under `output/corpus/papers/`, and refreshes indexes unless you pass `--no-reindex`.

Legacy alias:

- `letter-reader hydrate ...`

### Search Papers

```bash
cd /home/lhc/letter_reader
letter-reader search "cis-stilbene photodynamics"
```

`search` is now paper-level by default and queries `output/global.sqlite`. This is the best first stop when using the project as a collector.

Legacy alias:

- `letter-reader search-papers ...`

## Secondary Commands

### Ask for Top Papers

```bash
cd /home/lhc/letter_reader
letter-reader vectorize
letter-reader ask "find key papers after 2023 about cis-stilbene photodynamics" --papers 10
```

`ask` uses the chunk index plus the vector index to aggregate evidence back to distinct papers. If you have not built vectors yet, run `letter-reader vectorize` first or use `letter-reader fetch --rebuild-vectors`.

### Import from Zotero

```bash
cd /home/lhc/letter_reader
letter-reader import-zotero
```

This imports Zotero attachments and metadata into the same `output/corpus/` structure.

Legacy alias:

- `letter-reader build`

### Search Chunks

```bash
letter-reader search-chunks "nonadiabatic dynamics"
```

Use this when you need exact chunk-level matches instead of paper-level discovery.

### Vector Index

```bash
letter-reader vectorize --backend lsa --dims 256
letter-reader vector-search "charge separation excited-state relaxation"
letter-reader hybrid-search "charge separation excited-state relaxation"
```

The default `lsa` backend is local and offline. If you install `sentence-transformers`, you can switch to a neural embedding backend.

### Show One Paper

```bash
letter-reader show lib1-Z59RTKQ9
```

### Refresh

```bash
letter-reader refresh
```

`refresh` is still available as a convenience command for the Zotero-import path. It re-imports Zotero content and rebuilds the vector and global indexes in one run.

## Provider Notes

### ACS

If ACS access requires a logged-in browser session, use:

- `--cookie-file`
- `--cookie-header`
- `--curl-file`

The most reliable workflow is still `--curl-file`: copy one accessible PDF request as `cURL (bash)` from the browser and reuse that captured request context.

### arXiv

`arXiv` is open and normally downloads directly.

### ChemRxiv

`ChemRxiv` may require browser-like headers or cookies. If direct download returns `403`, retry with `--curl-file` or cookies exported from your browser session.

### Sci-Hub

`Sci-Hub` support exists as a fallback path in the current codebase. It is not part of the core collector narrative and should be treated as an implementation detail, not the primary workflow.

## Zotero Integration

Zotero remains useful when you already have a curated local library:

- metadata is read from `zotero.sqlite` in read-only mode
- attachment paths are resolved from `storage/`
- `.zotero-ft-cache` is preferred when present
- HTML stripping and `pdftotext` remain fallbacks when cache text is missing

The key difference is product positioning:

- before: Zotero was the center, everything else was auxiliary
- now: the canonical local corpus is the center, and Zotero is one ingestion source

## Product Focus

Right now the product focus is intentionally narrow:

1. Search remote metadata
2. Download supported PDFs into a local corpus
3. Search that local corpus for later reading and follow-up work

If a feature does not clearly support that loop, it should stay secondary.
