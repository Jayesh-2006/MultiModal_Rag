from collections.abc import Collection
from dataclasses import asdict
from typing import TYPE_CHECKING
from uuid import UUID

from ..models import Evidence, Embedding, EmbeddingProfile

if TYPE_CHECKING:
    from qdrant_client.models import ScoredPoint


class VectorStore:
    def __init__(self, url: str, namespace: str):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(url=url)
        self.namespace = namespace

    def collection(self, space: str) -> str:
        if space not in {"text", "code", "visual"}:
            raise ValueError("Unknown vector space")
        return f"{self.namespace}_{space}_evidence"

    def create_or_validate(self, profile: EmbeddingProfile):
        from qdrant_client import models as m
        name = self.collection(profile.space)
        vector = m.VectorParams(size=profile.dimensions, distance=m.Distance.COSINE)
        sparse = None
        if profile.space == "visual":
            vector.multivector_config = m.MultiVectorConfig(comparator=m.MultiVectorComparator.MAX_SIM)
            vector.hnsw_config = m.HnswConfigDiff(m=0)
        else:
            sparse = {"sparse": m.SparseVectorParams(modifier=m.Modifier.IDF)}
        if not self.client.collection_exists(name):
            self.client.create_collection(name, vectors_config={profile.space: vector}, sparse_vectors_config=sparse)
        actual = self.client.get_collection(name).config.params
        stored = actual.vectors.get(profile.space)
        if stored is None or stored.size != vector.size or stored.distance != vector.distance or stored.multivector_config != vector.multivector_config:
            raise ValueError("Existing collection vector configuration is incompatible")
        if profile.space == "visual" and (stored.hnsw_config is None or stored.hnsw_config.m != 0):
            raise ValueError("Existing visual collection must use exact multivector scoring")
        if sparse and (not actual.sparse_vectors or actual.sparse_vectors.get("sparse") != sparse["sparse"]):
            raise ValueError("Existing collection sparse configuration is incompatible")

    def upsert(self, evidence: Evidence, dense: Embedding, sparse: Embedding | None = None):
        from qdrant_client import models as m
        UUID(evidence.id)
        if dense.profile.space == "visual":
            if evidence.kind not in {"page", "image"} or sparse is not None:
                raise ValueError("Visual points require page or image evidence without sparse vectors")
        elif evidence.kind not in {"text", "table", "figure", "code"}:
            raise ValueError("Text and code points require textual evidence")
        if dense.profile.space == "code" and evidence.kind != "code":
            raise ValueError("Code vectors require code evidence")
        if dense.profile.space == "text" and evidence.kind == "code":
            raise ValueError("Code evidence belongs in the code collection")
        self.create_or_validate(dense.profile)
        existing, _ = self.client.scroll(self.collection(dense.profile.space), limit=1, with_payload=True)
        if existing and existing[0].payload.get("model_profile") != asdict(dense.profile):
            raise ValueError("Existing collection contains a different embedding profile")
        if dense.indices is not None:
            raise ValueError("Dense or visual embedding required")
        vectors = {dense.profile.space: dense.values}
        if dense.profile.space != "visual":
            if sparse is None or sparse.indices is None or sparse.profile.config.get("idf") != "qdrant":
                raise ValueError("Text and code require compatible BM25 vectors")
            if existing and existing[0].payload.get("sparse_profile") != asdict(sparse.profile):
                raise ValueError("Existing collection contains a different sparse profile")
            vectors["sparse"] = m.SparseVector(indices=sparse.indices, values=sparse.values)
        payload = asdict(evidence)
        payload["model_profile"] = asdict(dense.profile)
        if sparse:
            payload["sparse_profile"] = asdict(sparse.profile)
        self.client.upsert(self.collection(dense.profile.space), points=[m.PointStruct(id=evidence.id, vector=vectors, payload=payload)], wait=True)

    def read(self, space: str, evidence_id: str):
        return self.client.retrieve(self.collection(space), [evidence_id], with_vectors=True)

    def query(
        self,
        space: str,
        embedding: Embedding,
        *,
        source_ids: Collection[str],
        limit: int,
    ) -> list["ScoredPoint"]:
        """Query a named vector for the supplied sources without modifying collections."""
        from qdrant_client import models as m

        if not source_ids:
            return []
        vector_space = embedding.profile.space
        query: list | m.SparseVector = embedding.values
        if vector_space == "sparse":
            if space not in {"text", "code"}:
                raise ValueError("Sparse queries require a text or code collection")
            if not embedding.indices:
                return []
            query = m.SparseVector(indices=embedding.indices, values=embedding.values)
        elif vector_space != space:
            raise ValueError("Query vector and collection spaces must match")

        name = self.collection(space)
        profile_key = "sparse_profile" if vector_space == "sparse" else "model_profile"
        hits = self.client.query_points(
            name,
            query=query,
            using=vector_space,
            query_filter=m.Filter(must=[
                m.FieldCondition(key="source_id", match=m.MatchAny(any=list(source_ids)))
            ]),
            search_params=m.SearchParams(exact=True) if space == "visual" else None,
            limit=limit,
            with_payload=["source_id", profile_key],
            with_vectors=False,
        ).points
        profile = asdict(embedding.profile)
        if any((hit.payload or {}).get(profile_key) != profile for hit in hits):
            raise ValueError(f"Query profile differs from stored vectors in {name}")
        return hits

    def by_source(self, space: str, source_id: str):
        from qdrant_client import models as m
        return self.client.scroll(self.collection(space), scroll_filter=m.Filter(must=[
            m.FieldCondition(key="source_id", match=m.MatchValue(value=source_id))]), with_vectors=True)

    def delete_source(self, space: str, source_id: str, *, keep: Collection[str] = ()):
        from qdrant_client import models as m
        source_filter = m.Filter(
            must=[m.FieldCondition(key="source_id", match=m.MatchValue(value=source_id))],
            must_not=[m.HasIdCondition(has_id=list(keep))] if keep else None,
        )
        self.client.delete(self.collection(space), m.FilterSelector(filter=source_filter), wait=True)
