"""Number citation groups for display while retaining every SDK citation."""
from dataclasses import dataclass, field

from multimodal_rag.research_engine.models import Citation, Claim


@dataclass
class CitationGroup:
    number: int
    page: int | None
    citations: dict[str, Citation] = field(default_factory=dict)


def group_citations(claims: tuple[Claim, ...]) -> tuple[list[tuple[int, ...]], list[CitationGroup]]:
    groups: dict[tuple[str, int | str], CitationGroup] = {}
    blocks = []
    for claim in claims:
        numbers = {}
        for citation in claim.citations:
            pages = [loc.page for loc in citation.locations
                     if citation.source.kind == ".pdf" and loc.page is not None]
            for page in pages or [None]:
                key = (citation.source.id, page if page is not None else citation.evidence_id)
                if key not in groups:
                    groups[key] = CitationGroup(len(groups) + 1, page)
                group = groups[key]
                group.citations[citation.evidence_id] = citation
                numbers[group.number] = None
        blocks.append(tuple(numbers))
    return blocks, list(groups.values())
