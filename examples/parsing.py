"""Run an individual parser with a file path inside the app container."""
import sys
from pathlib import Path

from multimodal_rag.indexing_engine.ingestion.code import parse_code
from multimodal_rag.indexing_engine.ingestion.image import parse_image
from multimodal_rag.indexing_engine.ingestion.pdf import parse_pdf
from multimodal_rag.indexing_engine.ingestion.text import parse_text

path = Path(sys.argv[1])
parser = {".pdf": parse_pdf, ".md": parse_text, ".txt": parse_text,
          ".png": parse_image, ".jpg": parse_image, ".jpeg": parse_image,
          ".webp": parse_image}.get(path.suffix.lower(), parse_code)
output = parser(path)
print(output.source)
for item in output.evidence[:10]:
    print(item.kind, item.locations, (item.content or "")[:100])
print("evidence", len(output.evidence), "artifacts", len(output.artifacts))
