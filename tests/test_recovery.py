from dataclasses import replace
from uuid import uuid4

import pytest

from multimodal_rag import RAGEngine
from multimodal_rag.core.config import Settings
from multimodal_rag.core.models import Embedding, EmbeddingProfile


@pytest.fixture
def engine(tmp_path, monkeypatch):
    engine = RAGEngine(replace(Settings.load(), data_root=str(tmp_path), namespace="test_" + uuid4().hex))
    encoders = engine._indexing.encoders
    dense = Embedding(EmbeddingProfile("test", "1", "text", 2), [1.0, 0.0])
    sparse = Embedding(EmbeddingProfile("test", "1", "sparse", 0, {"idf": "qdrant"}), [1.0], [1])
    monkeypatch.setattr(encoders.text, "documents", lambda texts: [dense] * len(texts))
    monkeypatch.setattr(encoders.text, "document_spans", lambda text: [(0, len(text))])
    monkeypatch.setattr(encoders.sparse, "documents", lambda texts: [sparse] * len(texts))
    engine._retrieval._encode.update(text=lambda query: dense, sparse=lambda query: sparse)
    yield engine
    for space in ("text", "visual"):
        name = engine.vectors.collection(space)
        if engine.vectors.client.collection_exists(name):
            engine.vectors.client.delete_collection(name)


def test_failed_update_and_recovery(engine, tmp_path, monkeypatch):
    path = tmp_path / "notes.txt"
    path.write_text("original")
    assert engine.index(path).indexed
    previous = engine.inspect(path).entry
    path.write_text("replacement")
    upsert = engine.vectors.client.upsert

    def interrupted(*args, **kwargs):
        upsert(*args, **kwargs)
        raise OSError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(engine.vectors.client, "upsert", interrupted)
        assert engine.index(path).failures
    assert engine.inspect(path).entry == previous
    assert [h.evidence.content for h in engine.search("original")] == ["original"]
    assert engine.index(path).indexed
    assert engine.index(path).skipped
    assert engine.search("replacement")[0].evidence.content == "replacement"
    assert not engine.check_integrity()
    engine.vectors.delete_source("text", previous.source.id)
    assert engine.check_integrity()
    assert not engine.check_integrity(repair=True)
    assert engine.search("replacement")
    path.unlink()
    assert engine.sync(tmp_path).removed
    assert not engine.search("replacement")


def test_missing_artifact_and_removal_retry(engine, tmp_path, monkeypatch):
    from PIL import Image

    path = tmp_path / "image.png"
    Image.new("RGB", (12, 12)).save(path)
    visual = Embedding(EmbeddingProfile("test", "1", "visual", 2), [[1.0, 0.0]])
    monkeypatch.setattr(engine._indexing.encoders.visual, "document", lambda image: visual)
    assert engine.index(path).indexed
    engine.assets.path(engine.inspect(path).evidence[0].asset).unlink()
    assert engine.index(path).indexed
    assert not engine.check_integrity()
    with monkeypatch.context() as patch:
        patch.setattr(engine.vectors, "delete_source", lambda *a, **kw: pytest.fail("interrupted"))
        with pytest.raises(pytest.fail.Exception):
            engine.remove(path)
    assert engine.inspect(path).entry.status == "removing"
    assert not engine.check_integrity(repair=True)
    assert engine.inspect(path) is None


def test_writer_exclusion_and_missing_collection(engine, tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("original")
    with engine.assets.snapshot():
        with pytest.raises(RuntimeError, match="in use"):
            engine.index(path)
    assert engine.index(path).indexed
    engine.vectors.client.delete_collection(engine.vectors.collection("text"))
    assert engine.check_integrity()
    assert engine.index(path).indexed
    assert not engine.check_integrity()


def test_silent_missing_write_does_not_publish(engine, tmp_path, monkeypatch):
    path = tmp_path / "notes.txt"
    path.write_text("original")
    assert engine.index(path).indexed
    path.write_text("replacement")
    monkeypatch.setattr(engine.vectors.client, "upsert", lambda *args, **kwargs: None)
    result = engine.index(path)
    assert "Missing vectors" in next(iter(result.failures.values()))
    assert engine.inspect(path).evidence[0].content == "original"


def test_interrupted_manifest_publication(engine, tmp_path, monkeypatch):
    path = tmp_path / "notes.txt"
    path.write_text("original")
    assert engine.index(path).indexed
    path.write_text("new")
    with monkeypatch.context() as patch:
        patch.setattr(engine.assets, "write", fail_publication(engine.assets.write))
        assert engine.index(path).failures
    assert engine.search("original")[0].evidence.content == "original"
    assert engine.check_integrity()
    assert not engine.check_integrity(repair=True)
    assert engine.index(path).indexed
    assert engine.search("new")[0].evidence.content == "new"


def fail_publication(write):
    def publish(path, data):
        if path == "manifest.json":
            raise OSError("interrupted publication")
        return write(path, data)
    return publish
