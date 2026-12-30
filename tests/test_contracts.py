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


@pytest.mark.parametrize("status", ["FAILURE", "PARTIAL_SUCCESS", "SUCCESS"])
def test_pdf_rejects_failed_or_empty_conversion(tmp_path, monkeypatch, status):
    from types import SimpleNamespace

    from docling.datamodel.base_models import ConversionStatus
    from docling.document_converter import DocumentConverter
    from multimodal_rag.indexing_engine.ingestion.pdf import parse_pdf

    result = SimpleNamespace(status=ConversionStatus[status], document=SimpleNamespace(pages={}))
    monkeypatch.setattr(DocumentConverter, "convert", lambda *args, **kwargs: result)
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="PDF conversion"):
        parse_pdf(path)


def test_evaluation_run_isolation(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evaluation"))
    import common
    import summarize
    from prepare import save_json

    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setenv("RAG_EVAL_RUN", "first")
    mixed, _, engine = common.load_run("mixed")
    quality, _, extended = common.load_run("quality")
    assert mixed != quality
    assert engine._settings.namespace != extended._settings.namespace
    mixed.mkdir()
    quality.mkdir()
    path = mixed / "results.json"
    save_json(path, {"id": "first"}, exclusive=True)
    with pytest.raises(FileExistsError):
        save_json(path, {"id": "second"}, exclusive=True)
    for root in (mixed, quality):
        row = {
            "id": "case", "error": "blocked", "citations": [], "model": "mock", "calls": [],
            "retrieved_recall": 0, "supplied_recall": 0, "cited_recall": 0, "searches": [],
            "result": None, "answer": None,
        }
        (root / "research_gemini.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    summarize.main()

    summary = json.loads((mixed.parent / "summary.json").read_text())
    assert set(summary["research"]) == {"mixed", "quality"}
    assert all(report["gemini"]["first_pass"]["cases"] == 1 for report in summary["research"].values())
    monkeypatch.setenv("RAG_EVAL_RUN", "second")
    other, _, engine2 = common.load_run("mixed")
    assert other != mixed and engine2._settings.namespace != engine._settings.namespace
    monkeypatch.setenv("RAG_EVAL_RUN", "../mixed")
    with pytest.raises(ValueError, match="RAG_EVAL_RUN"):
        common.run_root()
