import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_root: str = "data"
    namespace: str = "multimodal"
    qdrant_url: str = "http://qdrant:6333"
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_timeout: float = 45
    gemini_max_output_tokens: int = 2048

    @classmethod
    def load(cls, path: str = "config.toml"):
        values = tomllib.loads(Path(path).read_text())
        values["qdrant_url"] = os.getenv("QDRANT_URL", values["qdrant_url"])
        return cls(**values)
