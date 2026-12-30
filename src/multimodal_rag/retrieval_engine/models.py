"""Public search results and route diagnostics."""
from dataclasses import dataclass
from typing import Literal

from ..core.models import Evidence, Source
from .routes import Route

SearchMode = Literal["auto", "hybrid", "text", "sparse", "code", "visual"]


@dataclass(frozen=True)
class RouteMatch:
    evidence: Evidence
    rank: int
    score: float


@dataclass(frozen=True)
class SearchHit:
    evidence: Evidence
    source: Source
    page: Evidence | None
    matches: dict[Route, RouteMatch]
    fusion_score: float
    rerank_score: float
    term_coverage: float
    following_regions: tuple[Evidence, ...] = ()
    regions: tuple[Evidence, ...] = ()
    region_matches: tuple[tuple[Route, RouteMatch], ...] = ()
