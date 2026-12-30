"""Select representations from ranked hits, then fit them to the research budgets."""
from dataclasses import dataclass
from itertools import chain

from ..core.models import Evidence, Source
from ..core.storage.assets import AssetStore
from ..retrieval_engine.models import SearchHit


@dataclass(frozen=True)
class Packet:
    ref: str
    source: Source
    evidence: Evidence
    text: str
    image: bytes | None
    supplemental: bool = False


@dataclass(frozen=True)
class Candidate:
    source: Source
    evidence: Evidence
    supplemental: bool = False
    fallback: Evidence | None = None
    visual_match: bool = False


def hit_items(hit: SearchHit) -> tuple[Evidence, ...]:
    """Include directly matched regions even when another region won the page rank."""
    items = [hit.evidence, *(m.evidence for m in hit.matches.values()),
             *(m.evidence for _, m in hit.region_matches), *hit.regions, *hit.following_regions]
    if hit.page:
        items.append(hit.page)
    return tuple({item.id: item for item in items}.values())


def _page_key(hit: SearchHit) -> tuple[str, int | str]:
    anchor = hit.page or hit.evidence
    if hit.source.kind == ".pdf":
        for loc in anchor.locations:
            if loc.page is not None:
                return hit.source.id, loc.page
    return hit.source.id, anchor.id


def _substantial_figure(item: Evidence) -> bool:
    # A small decorative picture is weak evidence for sending a whole page.
    return item.kind == "figure" and bool(item.asset) and any(
        (x1 - x0) * (y1 - y0) >= 0.05
        for x0, y0, x1, y1 in (loc.bounds for loc in item.locations if loc.bounds)
    )


def _select_page(hits: list[SearchHit], required: set[str]) -> list[Candidate]:
    source = hits[0].source
    page = next((hit.page or hit.evidence for hit in hits
                 if hit.page or hit.evidence.kind == "page"), None)
    if not page:
        return [Candidate(source, hit.evidence) for hit in hits]

    visual = any("visual" in hit.matches or hit.evidence.kind == "page" for hit in hits)
    regions = {item.id: item for hit in hits for item in hit.regions}
    matched: dict[str, Evidence] = {}
    for hit in hits:
        if hit.evidence.kind != "page":
            matched.setdefault(hit.evidence.id, hit.evidence)
        for route, match in (*hit.matches.items(), *hit.region_matches):
            if route != "visual" and match.evidence.kind != "page":
                matched.setdefault(match.evidence.id, match.evidence)
    if "table" in required:
        table = next((item for item in regions.values() if item.kind == "table"), None)
        if table:
            matched.setdefault(table.id, table)

    # A single passage and its chart can share a page reference. Retain independently
    # matched passages and structured tables when the pixels alone would lose detail.
    items = list(matched.values())
    figures = [item for item in regions.values() if _substantial_figure(item)]
    following = [item for hit in hits for item in hit.following_regions if item.id not in matched]
    tables = [item for item in regions.values() if item.kind == "table" and item.id not in matched]
    single_passage = (len(items) == 1 and items[0].kind == "text" and not following
                      and not tables and sum(item.kind == "text" for item in regions.values()) <= 1)
    if page.asset and single_passage and (visual or figures):
        return [Candidate(source, page, fallback=items[0], visual_match=visual)]

    selected = [Candidate(source, item) for item in items]
    if visual or not items:
        selected.insert(0, Candidate(source, page, visual_match=True))
    elif figures:
        selected.extend(Candidate(source, item, supplemental=True) for item in figures)
    selected.extend(Candidate(source, item, supplemental=True) for item in (*tables, *following))
    return selected


def select_evidence(hits: list[SearchHit], required: set[str]) -> list[Candidate]:
    """Keep first retrieval rank per page and combine route evidence across searches."""
    groups: dict[tuple[str, int | str], list[SearchHit]] = {}
    for hit in hits:
        groups.setdefault(_page_key(hit), []).append(hit)
    primary, supplemental = [], []
    seen = set()
    for group in groups.values():
        for candidate in _select_page(group, required):
            item = candidate.evidence
            if item.source_id != candidate.source.id or (
                candidate.fallback and candidate.fallback.source_id != candidate.source.id
            ):
                raise ValueError("Evidence does not belong to the retrieved source")
            if item.id in seen:
                continue
            seen.add(item.id)
            (supplemental if candidate.supplemental else primary).append(candidate)
    return primary + supplemental


def _read_image(assets: AssetStore, asset: str, remaining: int) -> bytes | None:
    path = assets.path(asset)
    if path.stat().st_size > remaining:
        return None
    with path.open("rb") as stream:
        data = stream.read(remaining + 1)
    return data if 0 < len(data) <= remaining else None


def _supports(item: Evidence, kind: str) -> bool:
    if kind == "visual":
        return bool(item.asset) and item.kind in {"page", "figure", "image", "table"}
    if kind == "document":
        return item.kind in {"text", "table", "page"}
    return item.kind == kind


def pack_context(
    candidates: list[Candidate], assets: AssetStore, *,
    max_chars: int, max_images: int, max_image_bytes: int, max_packets: int,
    required: set[str], searches: list[set[str]] | None = None,
) -> list[Packet]:
    if any(type(n) is not int or n < 0 for n in (max_chars, max_images, max_image_bytes, max_packets)):
        raise ValueError("Context budgets must be nonnegative integers")

    # Give distinct searches a turn before spending scarce slots on lower ranks.
    primary = [c for c in candidates if not c.supplemental]
    images = {c.evidence.asset for c in primary if c.evidence.asset}
    image_limit = (len(images) > max_images or
                   sum(assets.path(path).stat().st_size for path in images) > max_image_bytes)
    constrained = (len(primary) > max_packets or image_limit
                   or sum(len(c.evidence.content or "") for c in primary) > max_chars)
    priority = []
    if constrained:
        for kind in sorted(required, key=lambda name: (name != "visual", name)):
            matches = [c for c in primary if _supports(c.evidence, kind)]
            if kind == "visual":
                matches.sort(key=lambda c: not c.visual_match)
            elif kind == "document" and image_limit:
                matches.sort(key=lambda c: bool(c.evidence.asset) and not c.visual_match)
            if matches:
                priority.append(matches[0])
        covered = set()
        for search in searches or ():
            first = next((c for c in primary if c.evidence.id in search - covered), None)
            if first:
                priority.append(first)
            covered.update(search)
    # Explicit visual matches take precedence over optional illustrations.
    if image_limit:
        priority.extend(c for c in primary if c.visual_match)
    packets: list[Packet] = []
    seen: set[str] = set()
    for candidate in chain(priority, candidates):
        if len(packets) >= max_packets:
            break
        item = candidate.evidence
        if item.id in seen:
            continue
        seen.add(item.id)
        image = None
        if item.asset and max_images and max_image_bytes and (not candidate.supplemental or not item.content):
            image = _read_image(assets, item.asset, max_image_bytes)
        if not image and candidate.fallback:
            item = candidate.fallback
        text = item.content or ""
        if len(text) > max_chars or not text.strip():
            text = ""
        if text or image:
            packets.append(Packet(f"E{len(packets) + 1}", candidate.source, item, text, image,
                                  candidate.supplemental))
            max_chars -= len(text)
            if image:
                max_images -= 1
                max_image_bytes -= len(image)
    return packets


def build_context(
    hits: list[SearchHit], assets: AssetStore, *,
    max_chars: int, max_images: int, max_image_bytes: int, max_packets: int,
    required: set[str] | None = None,
) -> list[Packet]:
    """Build context for callers with a single ranked hit list."""
    required = required or set()
    return pack_context(select_evidence(hits, required), assets, required=required,
                        max_chars=max_chars, max_images=max_images,
                        max_image_bytes=max_image_bytes, max_packets=max_packets)
