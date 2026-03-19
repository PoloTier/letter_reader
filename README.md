# Letter Reader

`letter-reader` builds an AI-agent-friendly corpus from a Zotero library. It treats Zotero as the bibliographic source of truth, then emits a second read layer that is easier for agents to search, open, chunk, and trace back to the original attachment.

The generated corpus keeps four views of each paper:

- `metadata.json`: structured metadata, paths, notes, annotations, and attachment inventory
- `paper.md`: concise human-and-agent reading view
- `fulltext.txt`: normalized attachment text only
- `chunks.jsonl`: stable chunk spans into `fulltext.txt`

At the corpus root it also writes:

- `manifest.jsonl`: one paper per line
- `chunks.jsonl`: one chunk per line across the whole corpus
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
- corpus output defaults to `./output/corpus`
- vector output defaults to `./output/corpus/vectors-lsa`
- ACS metadata output defaults to `./output/acs-metadata`

That means you usually do not need to pass absolute paths anymore.

## Build

```bash
cd /home/lhc/letter_reader
letter-reader build
```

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

## Build a Local Vector Index

```bash
cd /home/lhc/letter_reader
letter-reader vectorize --backend lsa --dims 256
```

The default `lsa` backend is a local semantic vectorization layer built from chunk text using TF-IDF plus truncated SVD. It works offline with `numpy` and `scikit-learn`. If you later install `sentence-transformers`, you can switch to a neural embedding backend without changing the corpus format.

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

## Collect ACS Metadata Only

```bash
cd /home/lhc/letter_reader
letter-reader collect-acs \
  "cis-stilbene photodynamics" \
  --rows 50 \
  --from-pub-date 2020-01-01 \
  --openalex-workers 1
```

This command collects ACS metadata only, without downloading PDFs. It uses public metadata sources, records title / abstract / DOI / journal / authors / URL, and flags whether the DOI is already present in your Zotero library and whether a local PDF already exists.

If you want slightly faster abstract backfilling, you can raise `--openalex-workers` above `1`. The default stays at `1`, and requests still share a global OpenAlex rate limiter controlled by `--openalex-delay`.

## Show One Paper

```bash
letter-reader show \
  --index /home/lhc/letter_reader/output/corpus/library.sqlite \
  lib1-Z59RTKQ9
```

## Notes on Zotero specifics

- The loader reads Zotero metadata from `zotero.sqlite` in read-only mode.
- It resolves attachment paths from the Zotero `storage/` layout.
- It prefers Zotero's `.zotero-ft-cache` text when present, which is faster and more stable than re-extracting every PDF.
- If a full-text cache is missing, it falls back to HTML stripping or `pdftotext` when available.
- When multiple attachments exist for one parent item, it chooses a primary attachment by content type and text availability, while still preserving the full attachment inventory in `metadata.json`.
- The vector index is a separate optional layer; rebuilding vectors does not require rebuilding the entire corpus unless the underlying chunk set changed.
