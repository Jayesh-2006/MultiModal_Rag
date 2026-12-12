from functools import cached_property
from hashlib import sha256
from pathlib import Path

from .text import TextEncoder


class CodeEncoder(TextEncoder):
    model_id = "nomic-ai/CodeRankEmbed"
    revision = "3c4b60807d71f79b43f3c4363786d9493691f8b1"
    dimensions = 768
    space = "code"
    query_prefix = "Represent this query for searching relevant code: "

    @cached_property
    def model(self):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        path = Path("/reference/coderank")
        if not (path / "model.safetensors").is_file():
            path = Path(snapshot_download(self.model_id, revision=self.revision, allow_patterns=[
                "*.json", "*.py", "*.safetensors", "vocab.txt", "1_Pooling/*"], token=False))
        hashes = {
            "configuration_hf_nomic_bert.py": "8632792e922e62ab1a6feaab15baf406e223c0547a21de23ab4f520b2b36d674",
            "modeling_hf_nomic_bert.py": "502ccfb9c2d5dac976109ac2f04dc3125d8540329e5d4af92bc587d6dc65edcd",
        }
        for name, expected in hashes.items():
            if sha256((path / name).read_bytes()).hexdigest() != expected:
                raise ValueError("CodeRankEmbed custom code differs from reviewed files")
        if (path / "pytorch_model.bin").exists():
            raise ValueError("CodeRankEmbed requires safetensors weights")
        model = SentenceTransformer(str(path), device="cpu", trust_remote_code=True, local_files_only=True)
        if model.get_sentence_embedding_dimension() != self.dimensions or model.prompts.get("query") != self.query_prefix:
            raise ValueError("CodeRankEmbed configuration is incompatible")
        return model
