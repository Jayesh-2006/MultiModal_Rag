from pathlib import Path

import pytest

from multimodal_rag.core.models import Embedding, EmbeddingProfile, SourceLocation
from multimodal_rag.core.storage.assets import AssetStore
from multimodal_rag.indexing_engine.ingestion.code import parse_code
from multimodal_rag.indexing_engine.ingestion.image import parse_image
from multimodal_rag.indexing_engine.ingestion.text import parse_text


def test_locations_and_text_lines(tmp_path):
    file = tmp_path / "sample.md"
    file.write_text("# Heading\nFirst paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
    result = parse_text(file)
    assert result.evidence[0].locations[0].lines == (1, 2)
    assert result.evidence[-1].locations[0].lines == (4, 4)


def test_vectors_and_paths(tmp_path):
    with pytest.raises(ValueError):
        Embedding(EmbeddingProfile("x", "1", "text", 2), [float("nan"), 1.0])
    with pytest.raises(ValueError):
        SourceLocation(page=1, bounds=(0, 0, 2, 1))
    with pytest.raises(ValueError):
        AssetStore(tmp_path).write("../escape", b"bad")


def test_code_offsets_and_image_normalization(tmp_path):
    from PIL import Image

    code = tmp_path / "sample.py"
    code.write_text("def square(value):\n    return value * value\n", encoding="utf-8")
    chunks = parse_code(code).evidence
    assert chunks and chunks[0].locations[0].lines[0] == 1
    start, end = chunks[0].metadata["offsets"]
    assert code.read_text(encoding="utf-8")[start:end] == chunks[0].content

    path = tmp_path / "sample.webp"
    Image.new("RGBA", (16, 12), "red").save(path)
    output = parse_image(path)
    assert output.evidence[0].metadata["size"] == [16, 12]
    assert len(output.artifacts) == 2
