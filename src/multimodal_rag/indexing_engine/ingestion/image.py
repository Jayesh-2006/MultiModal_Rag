from io import BytesIO
from pathlib import Path

from ...core.models import Evidence, ImageArtifact, ParsedOutput, Source, stable_id


def png_bytes(image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def parse_image(path: str | Path, *, source: Source | None = None) -> ParsedOutput:
    from PIL import Image, ImageOps

    source = source or Source.from_path(path)
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("Supported images are PNG, JPEG and WebP")
        media_type = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[image.format]
        image.load()
        normalized = ImageOps.exif_transpose(image).convert("RGB")
    item = Evidence(stable_id(source.id, "image"), source.id, "image",
                    metadata={"size": list(normalized.size), "original_path": source.path})
    return ParsedOutput(source, [item], [ImageArtifact(item.id, "original", Path(path).read_bytes(), media_type),
                         ImageArtifact(item.id, "normalized", png_bytes(normalized))])
