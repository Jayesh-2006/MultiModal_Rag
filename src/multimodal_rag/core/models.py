"""Explicit records shared by parsers, encoders and storage."""
from dataclasses import dataclass, field
from hashlib import file_digest
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid5

NAMESPACE = UUID("64a67983-6ae5-48a3-bcab-46151d6054d0")


def stable_id(source: str, key: str) -> str:
    return str(uuid5(NAMESPACE, source + "\n" + key))


@dataclass(frozen=True)
class Source:
    id: str
    path: str
    kind: str
    content_hash: str

    @classmethod
    def from_path(cls, path: str | Path):
        path = Path(path)
        name = path.as_posix()
        with path.open("rb") as file:
            content_hash = file_digest(file, "sha256").hexdigest()
        return cls(stable_id("source", name), name, path.suffix.lower(), content_hash)


@dataclass(frozen=True)
class SourceLocation:
    page: int | None = None
    bounds: tuple[float, float, float, float] | None = None
    lines: tuple[int, int] | None = None

    def __post_init__(self):
        if self.page is not None and self.page < 1:
            raise ValueError("Page numbers start at one")
        if self.lines and not 1 <= self.lines[0] <= self.lines[1]:
            raise ValueError("Invalid inclusive line range")
        if self.bounds:
            x0, y0, x1, y1 = self.bounds
            if self.page is None or not (0 <= x0 <= x1 <= 1 and 0 <= y0 <= y1 <= 1):
                raise ValueError("Invalid normalized page bounds")


@dataclass
class Evidence:
    id: str
    source_id: str
    kind: Literal["text", "code", "table", "figure", "page", "image"]
    content: str | None = None
    locations: list[SourceLocation] = field(default_factory=list)
    parent_id: str | None = None
    asset: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class ImageArtifact:
    evidence_id: str
    role: str
    data: bytes
    media_type: str = "image/png"


@dataclass
class ParsedOutput:
    source: Source
    evidence: list[Evidence]
    artifacts: list[ImageArtifact] = field(default_factory=list)


@dataclass(frozen=True)
class EmbeddingProfile:
    model: str
    revision: str
    space: str
    dimensions: int
    config: dict = field(default_factory=dict)


@dataclass
class Embedding:
    profile: EmbeddingProfile
    values: list
    indices: list[int] | None = None

    def __post_init__(self):
        if self.profile.space not in {"text", "code", "visual", "sparse"}:
            raise ValueError("Unknown embedding space")
        if self.indices is None and self.profile.space == "sparse":
            raise ValueError("Sparse embedding requires indices")
        if self.indices is not None and self.profile.space != "sparse":
            raise ValueError("Sparse indices require sparse profile")
        rows = self.values if self.profile.space == "visual" else [self.values]
        if not rows or any(not isinstance(row, list) or (not row and self.indices is None) or
                           any(not isinstance(v, Real) or not isfinite(v) for v in row) for row in rows):
            raise ValueError("Embedding must contain finite values and nonempty dense vectors")
        if self.indices is not None:
            if (len(self.indices) != len(self.values) or len(set(self.indices)) != len(self.indices)
                    or any(not isinstance(i, int) or i < 0 for i in self.indices)):
                raise ValueError("Invalid sparse indices")
            if self.profile.dimensions != 0:
                raise ValueError("Sparse profile dimensions must be zero")
        elif any(len(row) != self.profile.dimensions for row in rows):
            raise ValueError("Embedding dimensions disagree with profile")
