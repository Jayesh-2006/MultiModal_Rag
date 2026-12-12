"""Public SDK entry point."""
from pathlib import Path

from .core.config import Settings
from .core.storage.assets import AssetStore
from .core.storage.qdrant import VectorStore
from .indexing_engine.pipeline import IndexingPipeline, IndexResult, SourceInspection


class RAGEngine:
    def __init__(self, settings: Settings | None = None):
        self._indexing = IndexingPipeline(settings)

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
        return self._indexing.inspect(path)

    def stats(self) -> dict[str, int]:
        """Count sources by status and committed evidence records."""
        return self._indexing.stats()
