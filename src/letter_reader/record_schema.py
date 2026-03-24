from __future__ import annotations

import hashlib
import urllib.parse


def _text(value: object) -> str:
    return str(value or "").strip()


def _host_from_url(url: str) -> str:
    value = _text(url)
    if not value:
        return ""
    return urllib.parse.urlsplit(value).netloc.strip().lower()


def compact_dict(payload: dict[str, object]) -> dict[str, object]:
    compacted: dict[str, object] = {}
    for key, value in payload.items():
        if value in ("", None, [], {}, ()):
            continue
        compacted[key] = value
    return compacted


def canonical_paper_key(
    *,
    doi: str = "",
    title: str = "",
    journal: str = "",
    year: str = "",
    provider: str = "",
    url: str = "",
    fallback_id: str = "",
) -> str:
    doi_value = _text(doi).lower()
    if doi_value:
        return f"doi:{doi_value}"

    payload = "||".join(
        value
        for value in [
            _text(provider).lower(),
            _text(title).lower(),
            _text(journal).lower(),
            _text(year).lower(),
            _host_from_url(url),
            _text(fallback_id).lower(),
        ]
        if value
    ) or "empty"
    return f"fallback:{hashlib.sha1(payload.encode('utf-8')).hexdigest()[:20]}"


def materialized_corpus_id(
    *,
    provider: str = "",
    doi: str = "",
    title: str = "",
    journal: str = "",
    year: str = "",
    url: str = "",
    fallback_id: str = "",
) -> str:
    provider_slug = _text(provider).lower() or "external"
    doi_value = _text(doi).lower()
    if doi_value:
        identity = doi_value
    else:
        identity = canonical_paper_key(
            title=title,
            journal=journal,
            year=year,
            provider=provider_slug,
            url=url,
            fallback_id=fallback_id,
        )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"{provider_slug}-{digest}"


def normalize_record_envelope(
    record: dict,
    *,
    availability: str,
    source: str,
    provider: str = "",
    download_via: str = "",
    provenance: dict[str, object] | None = None,
    fallback_id: str = "",
) -> dict:
    normalized = dict(record)
    normalized["record_type"] = _text(normalized.get("record_type") or "paper") or "paper"
    normalized["availability"] = _text(normalized.get("availability") or availability) or availability
    normalized["source"] = _text(normalized.get("source") or source) or source

    provider_value = _text(provider or normalized.get("provider")).lower()
    if provider_value:
        normalized["provider"] = provider_value

    download_via_value = _text(download_via or normalized.get("download_via")).lower()
    if download_via_value:
        normalized["download_via"] = download_via_value

    normalized["paper_key"] = _text(
        normalized.get("paper_key")
        or canonical_paper_key(
            doi=_text(normalized.get("doi")),
            title=_text(normalized.get("title")),
            journal=_text(normalized.get("publication_title") or normalized.get("journal") or normalized.get("venue")),
            year=_text(normalized.get("year")),
            provider=provider_value,
            url=_text(normalized.get("url") or normalized.get("landing_page_url") or normalized.get("doi_url")),
            fallback_id=fallback_id or _text(normalized.get("corpus_id")),
        )
    )

    existing_provenance = dict(normalized.get("provenance") or {})
    merged_provenance = compact_dict({**existing_provenance, **compact_dict(provenance or {})})
    if merged_provenance:
        normalized["provenance"] = merged_provenance

    return normalized
