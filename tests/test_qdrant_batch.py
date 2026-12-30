from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from multimodal_rag.core.models import Embedding, EmbeddingProfile, Evidence
from multimodal_rag.core.storage.qdrant import VectorStore


@pytest.fixture
def store():
    vectors = VectorStore("http://qdrant:6333", "test")
    vectors.client = Mock()
    vectors.client.scroll.return_value = ([], None)
    vectors.create_or_validate = Mock()
    return vectors


def test_write_scope(store):
    dense = Embedding(EmbeddingProfile("model", "rev", "text", 1), [1.0])
    sparse = Embedding(EmbeddingProfile("bm25", "rev", "sparse", 0, {"idf": "qdrant"}), [1.0], [5])
    rows = [(Evidence(str(uuid4()), "s", "text", content="text"), dense, sparse) for _ in range(3)]
    validated = {}
    store.upsert_batch(rows[:2], validated=validated)
    store.upsert_batch(rows[2:], validated=validated)
    assert store.create_or_validate.call_count == store.client.scroll.call_count == 1
    calls = store.client.upsert.call_args_list
    assert [len(c.kwargs["points"]) for c in calls] == [2, 1]
    assert all(c.kwargs["wait"] for c in calls)
    point = calls[0].kwargs["points"][0]
    assert point.id == rows[0][0].id
    assert set(point.payload) == {"source_id", "evidence_hash", "model_profile", "sparse_profile"}
    assert point.payload["sparse_profile"] == asdict(sparse.profile)
    assert point.vector["sparse"].indices == [5]
    other = Embedding(EmbeddingProfile("other", "rev", "text", 1), [1.0])
    with pytest.raises(ValueError, match="profiles changed"):
        store.upsert_batch([(rows[0][0], other, sparse)], validated=validated)
    assert store.client.upsert.call_count == 2


def test_independent_filters_and_empty_sparse(store):
    dense = Embedding(EmbeddingProfile("model", "rev", "text", 1), [1.0])
    profile = EmbeddingProfile("bm25", "rev", "sparse", 0, {"idf": "qdrant"})
    sparse = Embedding(profile, [1.0], [5])
    empty = Embedding(profile, [], [])
    first = SimpleNamespace(payload={"model_profile": asdict(dense.profile)})
    second = SimpleNamespace(payload={"sparse_profile": asdict(profile)})
    store.client.query_batch_points.return_value = [
        SimpleNamespace(points=[first]), SimpleNamespace(points=[second]),
    ]
    queries = [(dense, ["a"]), (empty, ["a"]), (sparse, ["b"])]
    assert store.query_batch("text", queries, limit=7) == [[first], [], [second]]
    requests = store.client.query_batch_points.call_args.kwargs["requests"]
    assert [r.using for r in requests] == ["text", "sparse"]
    assert [r.filter.must[0].match.any for r in requests] == [["a"], ["b"]]
    assert all(r.limit == 7 for r in requests)
    second.payload.clear()
    with pytest.raises(ValueError, match="Query profile"):
        store.query_batch("text", queries, limit=7)
