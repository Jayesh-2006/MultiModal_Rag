from collections.abc import Collection, Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING
from uuid import UUID

from ..models import Evidence, Embedding, EmbeddingProfile, stable_id

if TYPE_CHECKING:
    from qdrant_client.models import ScoredPoint


WriteProfiles = dict[str, tuple[EmbeddingProfile, EmbeddingProfile | None]]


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
        self.validate_collection(profile)

    def validate_collection(self, profile: EmbeddingProfile):
        from qdrant_client import models as m
        name = self.collection(profile.space)
        actual = self.client.get_collection(name).config.params
        stored = actual.vectors.get(profile.space)
        expected = m.MultiVectorConfig(comparator=m.MultiVectorComparator.MAX_SIM) if profile.space == "visual" else None
        if (stored is None or stored.size != profile.dimensions or stored.distance != m.Distance.COSINE
                or stored.multivector_config != expected):
            raise ValueError("Existing collection vector configuration is incompatible")
        if profile.space == "visual" and (stored.hnsw_config is None or stored.hnsw_config.m != 0):
            raise ValueError("Existing visual collection must use exact multivector scoring")
        sparse = m.SparseVectorParams(modifier=m.Modifier.IDF)
        if profile.space != "visual" and (not actual.sparse_vectors or actual.sparse_vectors.get("sparse") != sparse):
            raise ValueError("Existing collection sparse configuration is incompatible")

    def upsert(self, evidence: Evidence, dense: Embedding, sparse: Embedding | None = None):
        self.upsert_batch([(evidence, dense, sparse)], validated={})

    def upsert_batch(
        self, rows: Sequence[tuple[Evidence, Embedding, Embedding | None]], *, validated: WriteProfiles,
        generation: str | None = None,
    ):
        """Validate a collection once per indexing run and acknowledge each source batch."""
        if not rows:
            return
        _, dense, sparse = rows[0]
        space = dense.profile.space
        name = self.collection(space)
        profiles = (dense.profile, sparse.profile if sparse is not None else None)
        if any((d.profile, s.profile if s is not None else None) != profiles for _, d, s in rows):
            raise ValueError("Mixed embedding profiles in a write batch")
        points = [self._point(*row) for row in rows]
        if generation:
            for point in points:
                point.payload["generation"] = generation
                point.id = stable_id(generation, str(point.id))
        if space not in validated:
            self.create_or_validate(dense.profile)
            existing, _ = self.client.scroll(name, limit=1, with_payload=True, with_vectors=False)
            if existing:
                payload = existing[0].payload or {}
                if payload.get("model_profile") != asdict(dense.profile):
                    raise ValueError("Existing collection contains a different embedding profile")
                if sparse and payload.get("sparse_profile") != asdict(sparse.profile):
                    raise ValueError("Existing collection contains a different sparse profile")
            validated[space] = profiles
        if validated[space] != profiles:
            raise ValueError("Embedding profiles changed during indexing")
        self.client.upsert(name, points=points, wait=True)

    @staticmethod
    def _point(evidence: Evidence, dense: Embedding, sparse: Embedding | None):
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
        if dense.indices is not None:
            raise ValueError("Dense or visual embedding required")
        vectors = {dense.profile.space: dense.values}
        if dense.profile.space != "visual":
            if sparse is None or sparse.indices is None or sparse.profile.config.get("idf") != "qdrant":
                raise ValueError("Text and code require compatible BM25 vectors")
            vectors["sparse"] = m.SparseVector(indices=sparse.indices, values=sparse.values)
        payload = asdict(evidence)
        payload["model_profile"] = asdict(dense.profile)
        if sparse:
            payload["sparse_profile"] = asdict(sparse.profile)
        return m.PointStruct(id=evidence.id, vector=vectors, payload=payload)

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
        return self.query_batch(space, [(embedding, source_ids)], limit=limit)[0]

    def query_batch(
        self, space: str, queries: Sequence[tuple[Embedding, Collection[str]]], *, limit: int,
        generations: dict[str, str | None] | None = None,
    ) -> list[list["ScoredPoint"]]:
        from qdrant_client import models as m

        name = self.collection(space)
        results = [[] for _ in queries]
        requests = []
        active = []
        for index, (embedding, source_ids) in enumerate(queries):
            if not source_ids:
                continue
            vector_space = embedding.profile.space
            query = embedding.values
            if vector_space == "sparse":
                if space not in {"text", "code"}:
                    raise ValueError("Sparse queries require a text or code collection")
                if not embedding.indices:
                    continue
                query = m.SparseVector(indices=embedding.indices, values=embedding.values)
            elif vector_space != space:
                raise ValueError("Query vector and collection spaces must match")

            key = "sparse_profile" if vector_space == "sparse" else "model_profile"
            active.append((index, key, asdict(embedding.profile)))
            source_filter = m.Filter(must=[
                m.FieldCondition(key="source_id", match=m.MatchAny(any=list(source_ids)))
            ])
            if generations is not None:
                versions = [generations[s] for s in source_ids if generations[s]]
                legacy = [s for s in source_ids if not generations[s]]
                choices = []
                if versions:
                    choices.append(m.FieldCondition(key="generation", match=m.MatchAny(any=versions)))
                if legacy:
                    choices.append(m.Filter(must=[
                        m.FieldCondition(key="source_id", match=m.MatchAny(any=legacy)),
                        m.IsEmptyCondition(is_empty=m.PayloadField(key="generation")),
                    ]))
                source_filter.should = choices
            requests.append(m.QueryRequest(
                query=query, using=vector_space, limit=limit,
                filter=source_filter,
                params=m.SearchParams(exact=True) if space == "visual" else None,
                with_payload=["source_id", "id", "generation", key], with_vector=False,
            ))
        if not requests:
            return results
        if len(requests) == 1 or space == "visual":
            responses = [self.client.query_points(
                name, query=request.query, using=request.using, query_filter=request.filter,
                search_params=request.params, limit=limit, with_payload=request.with_payload, with_vectors=False,
            ) for request in requests]
        else:
            responses = self.client.query_batch_points(name, requests=requests)
        for (index, key, profile), response in zip(active, responses, strict=True):
            if any((hit.payload or {}).get(key) != profile for hit in response.points):
                raise ValueError(f"Query profile differs from stored vectors in {name}")
            results[index] = response.points
        return results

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
