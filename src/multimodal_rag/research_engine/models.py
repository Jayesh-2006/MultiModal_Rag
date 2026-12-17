"""Research budgets, source-resolving results and structured model responses."""
from dataclasses import dataclass
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..core.models import Source, SourceLocation
from ..retrieval_engine.models import SearchMode
from ..retrieval_engine.routes import ROUTE_SPACES, Route

ResearchStrategy = Literal["gemini", "adaptive"]
QueryComplexity = Literal["direct", "independent", "dependent", "uncertain"]
EvidenceKind = Literal["general", "document", "code", "visual", "table"]


@dataclass(frozen=True)
class ResearchLimits:
    max_hops: int = 3
    max_calls: int = 4
    hits_per_hop: int = 4
    max_packets: int = 12
    max_chars: int = 12000
    max_images: int = 4
    max_image_bytes: int = 8_000_000

    def __post_init__(self):
        for key, value in vars(self).items():
            minimum = 0 if key in {"max_images", "max_image_bytes", "max_chars"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        if self.hits_per_hop > 30:
            raise ValueError("hits_per_hop exceeds the search candidate limit of 30")


@dataclass(frozen=True)
class Citation:
    ref: str
    source: Source
    evidence_id: str
    kind: str
    locations: tuple[SourceLocation, ...]
    asset: str | None


@dataclass(frozen=True)
class Claim:
    text: str
    citations: tuple[Citation, ...]


def attach_citations(text: str, markers: str) -> str:
    """Place citations within the Markdown block without disrupting its structure."""
    text = text.rstrip()
    block = re.search(r"\n[ \t]*\n(?=[ \t]*(?:\||```|~~~))", text)
    if block:
        return text[:block.start()].rstrip() + " " + markers + text[block.start():]
    if re.match(r"[^\n]*\|[^\n]*\n[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\||\n)", text):
        header, _, rows = text.partition("\n")
        header = header.rstrip()
        if header.endswith("|"):
            return f"{header[:-1].rstrip()} {markers} |\n{rows}"
        return f"{header} {markers}\n{rows}"
    if text.startswith(("```", "~~~")):
        return f"Sources {markers}\n\n{text}"
    return f"{text} {markers}"


@dataclass(frozen=True)
class Hop:
    query: str
    mode: SearchMode | None
    evidence_ids: tuple[str, ...]
    routes: tuple[Route, ...] = ()
    requested_routes: tuple[str, ...] = ()
    fallback_reason: str | None = None


@dataclass(frozen=True)
class IntentPrediction:
    routes: tuple[Route, ...]
    kind: EvidenceKind
    complexity: QueryComplexity
    similarity: float
    route_margin: float
    complexity_margin: float
    reason: str

    @property
    def use_local(self) -> bool:
        return self.reason == "direct_agreement"


@dataclass(frozen=True)
class ResearchDiagnostics:
    strategy: ResearchStrategy
    decision: str
    prediction: IntentPrediction | None
    local_seconds: float | None
    total_seconds: float
    initial_planning: bool
    planning_calls: int
    replan_reason: str | None = None


@dataclass(frozen=True)
class ResearchResult:
    claims: tuple[Claim, ...]
    hops: tuple[Hop, ...]
    calls: int
    reason: str | None = None
    diagnostics: ResearchDiagnostics | None = None

    @property
    def abstained(self) -> bool:
        return not self.claims

    @property
    def answer(self) -> str:
        if self.abstained:
            return "Insufficient evidence."
        return "\n\n".join(
            attach_citations(claim.text, " ".join(f"[{c.ref}]" for c in claim.citations))
            for claim in self.claims
        )


class Requirement(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(min_length=1, max_length=512)
    kind: EvidenceKind
    # Constrain Gemini's schema but retain unexpected names for per-hop validation and diagnostics.
    routes: list[str] = Field(json_schema_extra={"items": {"type": "string", "enum": list(ROUTE_SPACES)}})


class Plan(BaseModel):
    requirements: list[Requirement] = Field(min_length=1, max_length=4)


class DraftClaim(BaseModel):
    text: str
    citations: list[str]


class Draft(BaseModel):
    sufficient: bool
    claims: list[DraftClaim]
    missing: str
    follow_up: Requirement | None
