"""Multimodal evidence indexing, retrieval and research SDK."""

from .engine import IndexResult, RAGEngine, SourceInspection
from .research_engine.gemini import GenerationError
from .research_engine.models import (
    Citation, Claim, Hop, IntentPrediction, ResearchDiagnostics, ResearchLimits, ResearchResult, ResearchStrategy,
)
from .retrieval_engine import RouteMatch, SearchHit, SearchMode

__all__ = [
    "Citation", "Claim", "GenerationError", "Hop", "IndexResult", "IntentPrediction", "RAGEngine",
    "ResearchDiagnostics", "ResearchLimits", "ResearchResult", "ResearchStrategy", "RouteMatch",
    "SearchHit", "SearchMode", "SourceInspection",
]
