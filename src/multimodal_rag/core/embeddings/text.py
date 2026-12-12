from functools import cached_property

from ..models import Embedding, EmbeddingProfile


class TextEncoder:
    model_id = "BAAI/bge-small-en-v1.5"
    dimensions = 384
    space = "text"
    query_prefix = "Represent this sentence for searching relevant passages: "

    @cached_property
    def model(self):
        from huggingface_hub import snapshot_download
        from pathlib import Path
        from sentence_transformers import SentenceTransformer
        self.revision = Path(snapshot_download(self.model_id)).name
        model = SentenceTransformer(self.model_id, revision=self.revision, device="cpu")
        if model.get_sentence_embedding_dimension() != self.dimensions:
            raise ValueError("Text model dimension differs from collection profile")
        return model

    @property
    def profile(self):
        model = self.model
        return EmbeddingProfile(self.model_id, self.revision, self.space, self.dimensions,
                                {"normalized": True, "query_prefix": self.query_prefix,
                                 "max_tokens": model.max_seq_length})

    def _encode(self, texts: list[str], prefix: str) -> list[Embedding]:
        import torch
        if not texts:
            return []
        lengths = self.model.tokenizer([prefix + text for text in texts], truncation=False, return_length=True)["length"]
        if max(lengths) > self.model.max_seq_length:
            raise ValueError("Input exceeds encoder token limit")
        with torch.inference_mode():
            rows = self.model.encode(texts, prompt=prefix, batch_size=1, normalize_embeddings=True,
                                     show_progress_bar=False)
        return [Embedding(self.profile, row.tolist()) for row in rows]

    def documents(self, texts: list[str]) -> list[Embedding]:
        return self._encode(texts, "")

    def query(self, text: str) -> Embedding:
        return self._encode([text], self.query_prefix)[0]
