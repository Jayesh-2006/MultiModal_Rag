"""Independent searches with each route's matching query embedding."""
from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

from ..core.models import Embedding, EmbeddingProfile
from ..core.storage.qdrant import VectorStore

Route = Literal["text", "sparse", "code", "code_sparse", "visual"]

ROUTE_SPACES: dict[Route, str] = {
    "text": "text",
    "sparse": "text",
    "code": "code",
    "code_sparse": "code",
    "visual": "visual",
}


@dataclass(frozen=True)
class RawHit:
    evidence_id: str
    source_id: str
    score: float


def run_route(
    route: Route,
    embedding: Embedding,
    *,
    vectors: VectorStore,
    limit: int,
    source_ids: Collection[str],
    expected_profile: EmbeddingProfile,
) -> list[RawHit]:
    """Search one route without relying on the other routes' matches."""
    if not source_ids:
        return []
    space = ROUTE_SPACES[route]
    vector_space = "sparse" if route in {"sparse", "code_sparse"} else space
    if embedding.profile.space != vector_space:
        raise ValueError(f"Query vector must use {vector_space!r} for {route!r}")
    if embedding.profile != expected_profile:
        raise ValueError(f"Query profile for {route!r} differs from the index profile")

    hits = vectors.query(space, embedding, source_ids=source_ids, limit=limit)
    return [RawHit(str(hit.id), (hit.payload or {})["source_id"], hit.score) for hit in hits]
