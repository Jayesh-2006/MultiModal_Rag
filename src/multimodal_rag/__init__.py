"""Multimodal evidence indexing, retrieval and research SDK."""

from .engine import IndexResult, RAGEngine, SourceInspection
from .research_engine.gemini import GenerationError
from .research_engine.models import Citation, Claim, Hop, ResearchLimits, ResearchResult
from .retrieval_engine import RouteMatch, SearchHit, SearchMode

__all__ = [
    "Citation", "Claim", "GenerationError", "Hop", "IndexResult", "RAGEngine", "ResearchLimits",
    "ResearchResult", "RouteMatch", "SearchHit", "SearchMode", "SourceInspection",
]
