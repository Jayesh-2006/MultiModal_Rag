"""Multimodal evidence indexing, retrieval and research SDK."""

from .core.config import Settings
from .engine import IndexResult, RAGEngine, SourceInspection
from .research_engine.gemini import GenerationError
from .research_engine.models import (
    Citation, Claim, Hop, ResearchDiagnostics, ResearchLimits, ResearchResult,
)
from .retrieval_engine import RouteMatch, SearchHit, SearchMode

__all__ = [
    "Citation", "Claim", "GenerationError", "Hop", "IndexResult", "Settings", "RAGEngine",
    "ResearchDiagnostics", "ResearchLimits", "ResearchResult", "RouteMatch",
    "SearchHit", "SearchMode", "SourceInspection",
]
