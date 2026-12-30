"""Public SDK entry point."""
from collections.abc import Collection
from copy import copy
from dataclasses import replace
from pathlib import Path

from .core.config import Settings
from .core.storage.assets import AssetStore
from .core.storage.qdrant import VectorStore
from .indexing_engine.pipeline import IndexingPipeline, IndexResult, SourceInspection
from .research_engine.gemini import Gemini
from .research_engine.intent import IntentPredictor
from .research_engine.models import ResearchLimits, ResearchResult, ResearchStrategy
from .research_engine.pipeline import research
from .retrieval_engine.models import SearchHit, SearchMode
from .retrieval_engine.pipeline import RetrievalPipeline


class RAGEngine:
    def __init__(self, settings: Settings | None = None):
        self._settings = settings if settings is not None else Settings.load()
        self._indexing = IndexingPipeline(self._settings)
        encoders = self._indexing.encoders
        self._retrieval = RetrievalPipeline(encoders.text, encoders.code, encoders.sparse, encoders.visual)
        self._intent = IntentPredictor(encoders.text)

    def with_namespace(self, namespace: str) -> "RAGEngine":
        """Open an independent index using this engine's encoder instances and configuration.

        Serialize operations between engines that share encoders.
        """
        engine = copy(self)
        engine._settings = replace(self._settings, namespace=namespace)
        engine._indexing = IndexingPipeline(engine._settings, share_encoders=self._indexing)
        return engine

    @property
    def assets(self) -> AssetStore:
        return self._indexing.assets

    @assets.setter
    def assets(self, store: AssetStore) -> None:
        self._indexing.assets = store

    @property
    def vectors(self) -> VectorStore:
        return self._indexing.vectors

    @vectors.setter
    def vectors(self, store: VectorStore) -> None:
        self._indexing.vectors = store

    def index(self, path: str | Path, *, ignore: tuple[str, ...] = (), ocr: bool = False) -> IndexResult:
        """Index a file or directory without removing missing sources."""
        return self._indexing.index(path, ignore=ignore, ocr=ocr)

    def sync(self, path: str | Path, *, ignore: tuple[str, ...] = (), ocr: bool = False) -> IndexResult:
        """Index a directory and remove missing, non-ignored sources within it."""
        return self._indexing.sync(path, ignore=ignore, ocr=ocr)

    def remove(self, path: str | Path) -> bool:
        """Remove one registered source, including one whose input file is gone."""
        return self._indexing.remove(path)

    def inspect(self, path: str | Path) -> SourceInspection | None:
        """Read a source's manifest entry and committed evidence."""
        with self.assets.snapshot():
            return self._indexing.inspect(path)

    def check_integrity(self, *, repair: bool = False) -> dict[str, str]:
        """Report unresolved source problems, optionally repairing from originals."""
        return self._indexing.check_integrity(repair=repair)

    def stats(self) -> dict[str, int]:
        """Count sources by status and committed evidence records."""
        return self._indexing.stats()

    def search(
        self, query: str, *, mode: SearchMode = "auto", limit: int = 10, candidate_limit: int = 30,
        source_ids: Collection[str] | None = None,
    ) -> list[SearchHit]:
        """Retrieve ranked evidence from the committed index or the selected source IDs."""
        with self.assets.snapshot():
            return self._retrieval.search(
                query, assets=self.assets, vectors=self.vectors, mode=mode, limit=limit,
                candidate_limit=candidate_limit, source_ids=source_ids,
            )

    def research(
        self, question: str, *, limits: ResearchLimits = ResearchLimits(), strategy: ResearchStrategy = "gemini",
        source_ids: Collection[str] | None = None,
    ) -> ResearchResult:
        """Generate cited claims or abstain, optionally limiting every hop to selected source IDs."""
        if strategy not in {"gemini", "adaptive"}:
            raise ValueError(f"Unknown research strategy: {strategy!r}")
        with self.assets.snapshot():
            return research(
                question, retrieval=self._retrieval, assets=self.assets, vectors=self.vectors,
                client=Gemini(self._settings), limits=limits, strategy=strategy, predictor=self._intent,
                source_ids=source_ids,
            )
