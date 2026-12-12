"""Build citable context from ranked evidence and its stored PNG assets."""
from dataclasses import dataclass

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


def _items(hit: SearchHit) -> list[Evidence]:
    # Keep a page render under its own reference, never a text region's bounds.
    if "visual" in hit.matches and hit.page and not hit.evidence.asset:
        if len(hit.matches) == 1:
            return [hit.page, hit.evidence]
        return [hit.evidence, hit.page]
    return [hit.evidence]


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
) -> list[Packet]:
    """Keep complete text chunks and images in rank order within aggregate budgets."""
    if any(type(n) is not int or n < 0 for n in (max_chars, max_images, max_image_bytes, max_packets)):
        raise ValueError("Context budgets must be nonnegative integers")

    packets: list[Packet] = []
    seen: set[str] = set()
    for hit in hits:
        for item in _items(hit):
            if len(packets) >= max_packets:
                return packets
            if item.source_id != hit.source.id:
                raise ValueError("Evidence does not belong to the retrieved source")
            if item.id in seen:
                continue
            seen.add(item.id)
            text = item.content or ""
            if len(text) > max_chars or not text.strip():
                text = ""
            image = None
            if item.asset and max_images and max_image_bytes:
                image = _read_image(assets, item.asset, max_image_bytes)
                if image:
                    max_images -= 1
                    max_image_bytes -= len(image)
            if text or image:
                packets.append(Packet(f"E{len(packets) + 1}", hit.source, item, text, image))
                max_chars -= len(text)
    return packets
