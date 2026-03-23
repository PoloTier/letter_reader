from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path


def metadata_queries_dir(output_root: Path) -> Path:
    return output_root / "metadata"


def metadata_query_dir(metadata_root: Path, query_slug: str) -> Path:
    return metadata_root / query_slug


def iter_metadata_items(metadata_root: Path) -> Iterator[Path]:
    if not metadata_root.exists():
        return

    for items_path in sorted(metadata_root.glob("*/items.json")):
        yield items_path


def sources_dir(output_root: Path) -> Path:
    return output_root / "sources"


def provider_dir(sources_root: Path, provider: str) -> Path:
    return sources_root / provider


def provider_metadata_queries_dir(sources_root: Path, provider: str) -> Path:
    return provider_dir(sources_root, provider) / "metadata" / "queries"


def iter_provider_metadata_items(sources_root: Path) -> Iterator[tuple[str, Path]]:
    if not sources_root.exists():
        return

    for provider_root in sorted(child for child in sources_root.iterdir() if child.is_dir()):
        queries_dir = provider_metadata_queries_dir(sources_root, provider_root.name)
        if not queries_dir.exists():
            continue
        for items_path in sorted(queries_dir.glob("*/items.json")):
            yield provider_root.name, items_path
