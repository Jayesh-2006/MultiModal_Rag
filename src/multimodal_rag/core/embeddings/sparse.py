from functools import cached_property

from ..models import Embedding, EmbeddingProfile


class SparseEncoder:
    @cached_property
    def model(self):
        from fastembed import SparseTextEmbedding
        from pathlib import Path
        local = Path("/reference/bm25")
        return SparseTextEmbedding(model_name="Qdrant/bm25", specific_model_path=str(local) if (local / "english.txt").exists() else None,
                                   cache_dir="/models/fastembed")

    @property
    def profile(self):
        return EmbeddingProfile("Qdrant/bm25", "22b8d2af71a76161e18dd432d2cee0eefa66e412", "sparse", 0,
                                {"idf": "qdrant", "implementation": "fastembed-0.7.4"})

    def _convert(self, row):
        return Embedding(self.profile, row.values.tolist(), row.indices.tolist())

    def documents(self, texts: list[str]) -> list[Embedding]:
        return [self._convert(row) for row in self.model.embed(texts)]

    def query(self, text: str) -> Embedding:
        return self._convert(next(self.model.query_embed(text)))
