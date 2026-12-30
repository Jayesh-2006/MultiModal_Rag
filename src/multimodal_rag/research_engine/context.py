"""Build citable context from ranked evidence and its stored PNG assets."""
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


def _items(hit: SearchHit, required: set[str]) -> list[Evidence]:
    # Keep a page render under its own reference, never a text region's bounds.
    primary = [hit.evidence]
    if hit.page and "table" in required:
        table = next((match.evidence for _, match in hit.region_matches if match.evidence.kind == "table"), None)
        if table is None:
            table = next((item for item in hit.regions if item.kind == "table"), None)
        if table and table.id != hit.evidence.id:
            primary.insert(0, table)
    if hit.page and ("visual" in hit.matches or "visual" in required) and hit.evidence.id != hit.page.id:
        if "visual" in hit.matches and len(hit.matches) == 1:
            primary.insert(0, hit.page)
        else:
            primary.append(hit.page)
    return primary


def _read_image(assets: AssetStore, asset: str, remaining: int) -> bytes | None:
    path = assets.path(asset)
    if path.stat().st_size > remaining:
        return None
    with path.open("rb") as stream:
        data = stream.read(remaining + 1)
    return data if 0 < len(data) <= remaining else None


def build_context(
    hits: list[SearchHit], assets: AssetStore, *,
    max_chars: int, max_images: int, max_image_bytes: int, max_packets: int,
    required: set[str] | None = None,
) -> list[Packet]:
    """Fit ranked evidence first, then add following PDF text where space remains."""
    if any(type(n) is not int or n < 0 for n in (max_chars, max_images, max_image_bytes, max_packets)):
        raise ValueError("Context budgets must be nonnegative integers")

    packets: list[Packet] = []
    seen: set[str] = set()
    required = required or set()
    primary = [(hit.source, item, False) for hit in hits for item in _items(hit, required)]
    # Give each requested modality one opportunity before filling remaining slots.
    reserved = []
    images = {item.asset for _, item, _ in primary if item.asset}
    constrained = (len(primary) > max_packets or sum(len(item.content or "") for _, item, _ in primary) > max_chars
                   or len(images) > max_images or sum(assets.path(path).stat().st_size for path in images) > max_image_bytes)
    for kind in sorted(required) if constrained else ():
        for source, item, _ in primary:
            if (item.kind == kind or (kind == "document" and item.kind in {"text", "table", "page"})
                    or (kind == "visual" and item.asset and item.kind in {"page", "figure", "image"})):
                reserved.append((source, item, False))
                break
    regions = ((hit.source, item, True) for hit in hits for item in hit.regions
               if item.kind in {"table", "figure"} or any(m.evidence.id == item.id for _, m in hit.region_matches))
    following = ((hit.source, item, True) for hit in hits for item in hit.following_regions)
    for source, item, supplemental in chain(reserved, primary, regions, following):
        if len(packets) >= max_packets:
            break
        if item.source_id != source.id:
            raise ValueError("Evidence does not belong to the retrieved source")
        if item.id in seen:
            continue
        seen.add(item.id)
        text = item.content or ""
        if len(text) > max_chars or not text.strip():
            text = ""
        image = None
        if item.asset and max_images and max_image_bytes and (not supplemental or not text):
            image = _read_image(assets, item.asset, max_image_bytes)
            if image:
                max_images -= 1
                max_image_bytes -= len(image)
        if text or image:
            packets.append(Packet(f"E{len(packets) + 1}", source, item, text, image, supplemental))
            max_chars -= len(text)
    return packets
