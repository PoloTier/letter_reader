from __future__ import annotations

import glob
import os
from pathlib import Path


def _expand(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    return Path(path).expanduser().resolve()


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return _expand(value)


def _first_existing(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def discover_zotero_db() -> Path | None:
    env_path = _env_path("LETTER_READER_ZOTERO_DB")
    if env_path and env_path.exists():
        return env_path

    candidates: list[Path] = []
    for pattern in [
        "/mnt/c/Users/*/Zotero/zotero.sqlite",
        str(Path.home() / "Zotero" / "zotero.sqlite"),
    ]:
        for match in glob.glob(pattern):
            candidates.append(Path(match))
    return _first_existing(candidates)


def discover_storage(zotero_db: Path | None = None) -> Path | None:
    env_path = _env_path("LETTER_READER_STORAGE")
    if env_path and env_path.exists():
        return env_path

    if zotero_db:
        sibling = zotero_db.parent / "storage"
        if sibling.exists():
            return sibling

    candidates: list[Path] = []
    for pattern in [
        "/mnt/c/Users/*/Zotero/storage",
        str(Path.home() / "Zotero" / "storage"),
    ]:
        for match in glob.glob(pattern):
            candidates.append(Path(match))
    return _first_existing(candidates)


def default_output_dir(cwd: Path | None = None) -> Path:
    base = cwd or Path.cwd()
    env_path = _env_path("LETTER_READER_OUTPUT")
    if env_path:
        return env_path
    return (base / "output" / "corpus").resolve()


def legacy_output_dir(cwd: Path | None = None) -> Path:
    base = cwd or Path.cwd()
    return (base / "output" / "library").resolve()


def default_index_path(cwd: Path | None = None) -> Path:
    env_path = _env_path("LETTER_READER_INDEX")
    if env_path:
        return env_path
    return default_output_dir(cwd) / "library.sqlite"


def default_vectors_dir(cwd: Path | None = None) -> Path:
    env_path = _env_path("LETTER_READER_VECTORS")
    if env_path:
        return env_path
    return default_output_dir(cwd) / "vectors-lsa"


def default_acs_output_dir(cwd: Path | None = None) -> Path:
    env_path = _env_path("LETTER_READER_ACS_OUTPUT")
    if env_path:
        return env_path
    base = cwd or Path.cwd()
    return (base / "output" / "sources" / "acs" / "metadata" / "queries").resolve()


def default_acs_fulltext_dir(cwd: Path | None = None) -> Path:
    env_path = _env_path("LETTER_READER_ACS_FULLTEXT")
    if env_path:
        return env_path
    base = cwd or Path.cwd()
    return (base / "output" / "sources" / "acs" / "fulltext" / "queries").resolve()


def default_external_library_dir(cwd: Path | None = None) -> Path:
    env_path = _env_path("LETTER_READER_EXTERNAL_LIBRARY")
    if env_path:
        return env_path
    return default_output_dir(cwd)


def default_global_index_path(cwd: Path | None = None) -> Path:
    env_path = _env_path("LETTER_READER_GLOBAL_INDEX")
    if env_path:
        return env_path
    base = cwd or Path.cwd()
    return (base / "output" / "global.sqlite").resolve()


def resolve_zotero_db(path: Path | None = None) -> Path:
    resolved = _expand(path) if path else discover_zotero_db()
    if resolved and resolved.exists():
        return resolved
    raise FileNotFoundError(
        "Could not find zotero.sqlite. Pass --zotero-db or set LETTER_READER_ZOTERO_DB."
    )


def resolve_storage_dir(path: Path | None = None, zotero_db: Path | None = None) -> Path:
    resolved = _expand(path) if path else discover_storage(zotero_db=zotero_db)
    if resolved and resolved.exists():
        return resolved
    raise FileNotFoundError(
        "Could not find the Zotero storage directory. Pass --storage or set LETTER_READER_STORAGE."
    )


def resolve_output_dir(path: Path | None = None, cwd: Path | None = None) -> Path:
    return _expand(path) if path else default_output_dir(cwd)


def resolve_index_path(path: Path | None = None, cwd: Path | None = None) -> Path:
    resolved = _expand(path) if path else default_index_path(cwd)
    if resolved.exists():
        return resolved
    if path is None:
        legacy = legacy_output_dir(cwd) / "library.sqlite"
        if legacy.exists():
            return legacy
    raise FileNotFoundError(
        f"Could not find corpus index at {resolved}. Pass --index or run `letter-reader import-zotero` first."
    )


def resolve_vectors_dir(path: Path | None = None, cwd: Path | None = None) -> Path:
    resolved = _expand(path) if path else default_vectors_dir(cwd)
    if resolved.exists():
        return resolved
    if path is None:
        legacy = legacy_output_dir(cwd) / "vectors-lsa"
        if legacy.exists():
            return legacy
    raise FileNotFoundError(
        f"Could not find vector directory at {resolved}. Pass --vectors or run `letter-reader vectorize` first."
    )


def resolve_vectors_output_dir(path: Path | None = None, cwd: Path | None = None) -> Path:
    return _expand(path) if path else default_vectors_dir(cwd)


def resolve_acs_output_dir(path: Path | None = None, cwd: Path | None = None) -> Path:
    return _expand(path) if path else default_acs_output_dir(cwd)


def resolve_acs_fulltext_output_dir(path: Path | None = None, cwd: Path | None = None) -> Path:
    return _expand(path) if path else default_acs_fulltext_dir(cwd)


def resolve_external_library_output_dir(path: Path | None = None, cwd: Path | None = None) -> Path:
    return _expand(path) if path else default_external_library_dir(cwd)


def resolve_global_index_path(path: Path | None = None, cwd: Path | None = None) -> Path:
    resolved = _expand(path) if path else default_global_index_path(cwd)
    if resolved.exists():
        return resolved
    raise FileNotFoundError(
        f"Could not find global index at {resolved}. Run `letter-reader collect`, `letter-reader fetch`, `letter-reader import-zotero`, or `letter-reader refresh` first."
    )


def resolve_global_index_output_path(path: Path | None = None, cwd: Path | None = None) -> Path:
    return _expand(path) if path else default_global_index_path(cwd)
