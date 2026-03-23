# Letter Reader

`letter-reader` builds an AI-agent-friendly library from a Zotero library. It treats Zotero as the bibliographic source of truth, then emits a second read layer that is easier for agents to search, open, chunk, and trace back to the original attachment.

The generated library keeps four views of each paper:

- `metadata.json`: structured metadata, paths, notes, annotations, and attachment inventory
- `paper.md`: concise human-and-agent reading view
- `fulltext.txt`: normalized attachment text only
- `chunks.jsonl`: stable chunk spans into `fulltext.txt`

At the library root it also writes:

- `manifest.jsonl`: one paper per line
- `chunks.jsonl`: one chunk per line across the whole library
- `library.sqlite`: SQLite tables plus FTS5 indexes
- `stats.json`: build summary
- `AGENT_README.md`: retrieval instructions for agents

## Why this structure

For small and medium personal libraries, the most robust base layer is not "PDFs into a vector DB". The practical base layer is:

1. Canonical local files that agents can open directly
2. Structured metadata that is easy to diff and cache
3. Chunk-level spans that are traceable back to source text
4. A fast local lexical index for precise retrieval
5. Optional embeddings layered on top later if semantic recall is needed

This repository implements that base layer.

## Install

```bash
cd /home/lhc/letter_reader
python3 -m pip install -e .
```

After editable install, the `letter-reader` command is available on your shell path.

Path defaults:

- `build` and `refresh` try to auto-discover your Zotero database and storage directory
- library output defaults to `./output/library`
- vector output defaults to `./output/library/vectors-lsa`
- metadata query output defaults to `./output/metadata`
- canonical shared paper library defaults to `./output/library`
- unified paper index defaults to `./output/global.sqlite`

That means you usually do not need to pass absolute paths anymore.

## Directory Layout

The storage layout is split into query-level views and one shared canonical library:

```text
output/
  library/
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
```

Design rule:

- `output/metadata/<query>/...` stores one metadata result set per search
- `hydrate` updates that same `output/metadata/<query>/...` folder in place
- `output/library/papers/...` stores the canonical paper-level records shared across Zotero-backed and imported papers

Each item inside `items.json` carries its own `provider`, so one search can mix ACS, AIP, RSC, Wiley, or other sources without creating provider-specific directory trees.

## Build

```bash
cd /home/lhc/letter_reader
letter-reader build
```

`build` is the explicit Zotero import step: it reads the Zotero database and attachments, then materializes Zotero papers into the AI-friendly on-disk format under `output/library/papers`.

## Refresh

```bash
cd /home/lhc/letter_reader
letter-reader refresh
```

## Search

```bash
cd /home/lhc/letter_reader
letter-reader search "nonadiabatic dynamics"
```

The `search` command uses SQLite FTS and now sanitizes user queries, so inputs such as `GW/BSE`, `QM/MM`, or `cis-stilbene` do not need manual escaping.

## Search Papers Globally

```bash
cd /home/lhc/letter_reader
letter-reader search-papers "cis-stilbene photodynamics"
```

`search-papers` searches a unified paper index that merges:

- local Zotero papers with full text
- metadata-only source records collected into `output/metadata/<query-slug>`

If a metadata-only source record and a local Zotero paper share the same DOI, the local fulltext record wins in the global index so the same paper does not appear twice.

## Build a Local Vector Index

```bash
cd /home/lhc/letter_reader
letter-reader vectorize --backend lsa --dims 256
```

The default `lsa` backend is a local semantic vectorization layer built from chunk text using TF-IDF plus truncated SVD. It works offline with `numpy` and `scikit-learn`. If you later install `sentence-transformers`, you can switch to a neural embedding backend without changing the library format.

## Vector Search

```bash
cd /home/lhc/letter_reader
letter-reader vector-search "charge separation excited-state relaxation"
```

## Hybrid Search

```bash
cd /home/lhc/letter_reader
letter-reader hybrid-search "charge separation excited-state relaxation"
```

`hybrid-search` fuses the lexical FTS ranking with the vector ranking using reciprocal-rank fusion. In practice this is the most robust mode for literature work: exact terms still match, but concept-level retrieval gets a second signal.

## Ask for Top 10 Papers

```bash
cd /home/lhc/letter_reader
letter-reader ask "find key papers after 2023 about cis-stilbene photodynamics" --papers 10
```

`ask` runs hybrid retrieval first, then aggregates chunk matches back to distinct papers. It shows the top papers, citation metadata, and a few evidence snippets for each paper. The default is already `10` papers.

## Collect Metadata Across Providers

```bash
cd /home/lhc/letter_reader
letter-reader collect \
  "cis-stilbene photodynamics" \
  --rows 50 \
  --from-pub-date 2020-01-01 \
  --openalex-workers 1
```

This command collects metadata across relevant providers, without downloading PDFs. It uses public metadata sources, records title / abstract / DOI / journal / authors / URL, infers a `provider` for each paper, and flags whether the DOI is already present in your Zotero library and whether a local PDF already exists.

It writes one search folder per query:

- `output/metadata/<query-slug>/summary.json`
- `output/metadata/<query-slug>/items.json`
- `output/metadata/<query-slug>/items.jsonl`

Different providers are no longer split into separate directories. Instead, each record inside `items.json` includes its own `provider` and `download_supported` fields.

Each metadata record also includes `download_supported`. Right now the downloader supports:

- `acs`
- `arxiv`
- `chemrxiv`

So the intended workflow is:

- `collect` gathers metadata broadly across providers
- `hydrate` only downloads PDFs for providers with implemented and permitted download support

If you want slightly faster abstract backfilling, you can raise `--openalex-workers` above `1`. The default stays at `1`, and requests still share a global OpenAlex rate limiter controlled by `--openalex-delay`.

Each `build`, `refresh`, and `collect` run also refreshes the unified paper index at `output/global.sqlite`, so metadata-only papers become searchable with `search-papers`.

If you want to intentionally restrict metadata collection to one provider, use:

```bash
letter-reader collect "cis-stilbene photodynamics" --provider acs
```

## Hydrate Fulltext

```bash
cd /home/lhc/letter_reader
letter-reader hydrate \
  output/metadata/cis-stilbene-photodynamics \
  --workers 1 \
  --delay 2.0
```

This command reads one mixed-provider metadata folder such as `output/metadata/<query-dir>/items.json`, groups rows by each item's `provider`, downloads full text only for supported providers, and stores fulltext in the shared canonical library under `output/library/papers`.

Currently implemented provider support:

- `acs`
- `arxiv`
- `chemrxiv`

Hydration status is written back into:

- `output/metadata/<query-dir>/items.json`
- `output/metadata/<query-dir>/items.jsonl`
- `output/metadata/<query-dir>/summary.json`

That means:

- each downloaded ACS paper has one canonical physical location
- different searches can point to the same paper without duplicating files
- unsupported providers remain visible in the metadata manifest as skipped rows instead of disappearing
- the library build reads from the canonical library, not from per-query folders

Each successfully downloaded paper gets:

- `metadata.json`
- `paper.md`
- `fulltext.txt`
- `chunks.jsonl`
- `source.pdf`

inside `output/library/papers/<doi-slug>/`.

By default it rebuilds the search indexes from the current materialized library on disk, without rescanning Zotero, so the imported ACS fulltext becomes searchable through:

- `letter-reader search`
- `letter-reader ask`
- `letter-reader hybrid-search`
- `letter-reader search-papers`

If you only want to fetch files first, add `--no-reindex`.

If you later want to resync Zotero-backed papers into the same saved format, run `letter-reader build` explicitly. `hydrate` itself no longer rescans Zotero.

Provider access notes:

- The downloader assumes you already have authorized ACS access.
- If ACS access is tied to a logged-in browser session, pass `--cookie-file` with a Netscape/Mozilla cookie jar, or pass a raw `--cookie-header`.
- The most reliable session-based workflow is `--curl-file`: open one ACS PDF in the browser, copy that request as `cURL (bash)`, save it to a text file, and hand that file to `hydrate`. The tool will reuse the captured headers and also infer the PDF URL template, including query parameters such as `?ref=article_openPDF`.
- If ACS access is tied to an allowlisted institutional IP range, run the command from that network or through the appropriate proxy/VPN.
- The default is intentionally conservative: `--workers 1` plus a shared request delay. Raise `--workers` only if your contract allows it.
- `arXiv` is open and usually downloads directly without extra headers or cookies.
- `ChemRxiv` may block non-browser requests with HTTP 403. If that happens, pass `--curl-file` or cookies captured from a browser session for ChemRxiv as well.

Example with cookies:

```bash
letter-reader hydrate \
  output/metadata/cis-stilbene-photodynamics \
  --cookie-file ~/acs-cookies.txt \
  --workers 1 \
  --delay 2.0
```

Recommended browser cURL workflow:

1. Open any ACS paper PDF that you can access normally in Chrome or Edge.
2. Open DevTools, switch to the Network tab, reload the PDF request.
3. Right-click the PDF request and choose `Copy` -> `Copy as cURL (bash)`.
4. Paste that into a text file, for example `~/acs-request.curl`.
5. Run:

```bash
letter-reader hydrate \
  output/metadata/cis-stilbene-photodynamics \
  --curl-file ~/acs-request.curl \
  --workers 1 \
  --delay 2.0
```

`hydrate` will reuse the `Cookie`, `User-Agent`, and other request headers from that captured browser request.

If you want imported ACS fulltext included in semantic retrieval as well, rebuild vectors after hydration:

```bash
letter-reader vectorize
```

Or let the hydration command do it in one step:

```bash
letter-reader hydrate \
  output/metadata/cis-stilbene-photodynamics \
  --cookie-file ~/acs-cookies.txt \
  --rebuild-vectors
```

## Show One Paper

```bash
letter-reader show \
  --index /home/lhc/letter_reader/output/library/library.sqlite \
  lib1-Z59RTKQ9
```

## Notes on Zotero specifics

- The loader reads Zotero metadata from `zotero.sqlite` in read-only mode.
- It resolves attachment paths from the Zotero `storage/` layout.
- It prefers Zotero's `.zotero-ft-cache` text when present, which is faster and more stable than re-extracting every PDF.
- If a full-text cache is missing, it falls back to HTML stripping or `pdftotext` when available.
- Imported external PDFs are indexed as external fulltext records, so they can coexist with Zotero-backed papers without needing to be moved into Zotero first.
- When multiple attachments exist for one parent item, it chooses a primary attachment by content type and text availability, while still preserving the full attachment inventory in `metadata.json`.
- The vector index is a separate optional layer; rebuilding vectors does not require rebuilding the entire library unless the underlying chunk set changed.
