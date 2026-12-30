"""Search the committed index and assemble source-resolving evidence."""
from collections.abc import Collection, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path, PurePosixPath
import re

from ..core.embeddings.code import CodeEncoder
from ..core.embeddings.sparse import SparseEncoder
from ..core.embeddings.text import TextEncoder
from ..core.embeddings.visual import VisualEncoder
from ..core.models import Embedding, Evidence, stable_id
from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore
from ..indexing_engine.ingestion.discovery import source_type
from ..indexing_engine.manifest import Manifest, ManifestEntry
from .models import RouteMatch, SearchHit, SearchMode
from .ranking import query_terms, reciprocal_rank_fusion, term_coverage
from .routes import ROUTE_SPACES, Route, query_space

_MODE_ROUTES: dict[str, tuple[Route, ...]] = {
    "hybrid": tuple(ROUTE_SPACES),
    "text": ("text",),
    "sparse": ("sparse", "code_sparse"),
    "code": ("code",),
    "visual": ("visual",),
}
_CODE_CUES = re.compile(
    r"\b(?:code|class|constant|function|method|module|implementation|implement|source code|symbol|"
    r"repository|repo|python|javascript|typescript)\b|\b\w+_\w+\b|`",
    re.IGNORECASE,
)
_VISUAL_CUES = re.compile(
    r"\b(?:chart|plot|graph|diagram|figure|illustration|image|photo|picture|"
    r"screenshot|table|page|color|colour|visual|look(?:s)? like)\b", re.IGNORECASE,
)


def routes_for(query: str, mode: SearchMode) -> tuple[Route, ...]:
    if mode != "auto":
        if mode not in _MODE_ROUTES:
            raise ValueError(f"Unknown search mode: {mode!r}")
        return _MODE_ROUTES[mode]
    routes: list[Route] = ["text", "sparse"]
    if _CODE_CUES.search(query) or any(
        source_type(Path(name)) == "code" for name in re.findall(r"[\w.-]+\.\w+", query)
    ):
        routes.extend(("code", "code_sparse"))
    if _VISUAL_CUES.search(query):
        routes.append("visual")
    return tuple(routes)


def indexed_entries(assets: AssetStore) -> dict[str, ManifestEntry]:
    return {key: entry for key, entry in Manifest(assets).entries.items() if entry.status == "indexed"}


def restrict_sources(entries: dict[str, ManifestEntry], source_ids: Collection[str] | None) -> dict[str, ManifestEntry]:
    if source_ids is None:
        return entries
    if isinstance(source_ids, (str, bytes, dict)) or not isinstance(source_ids, Collection) or any(
        not isinstance(key, str) or not key.strip() for key in source_ids
    ):
        raise ValueError("source_ids must be a collection of nonempty source ID strings")
    return {key: entries[key] for key in source_ids if key in entries}


def named_sources(query: str, entries: dict[str, ManifestEntry]) -> tuple[str, dict[str, ManifestEntry]]:
    """Resolve exact indexed paths and unambiguous basenames in the query."""
    aliases: dict[str, set[str]] = {}
    for key, entry in entries.items():
        path = entry.source.path.casefold()
        for name in {path, PurePosixPath(path).name}:
            aliases.setdefault(name, set()).add(key)

    matches: dict[str, ManifestEntry] = {}
    content_query = query.replace("\\", "/")
    for name, keys in aliases.items():
        if len(keys) != 1:
            continue
        pattern = rf"(?<![\w./-]){re.escape(name)}(?![\w/-]|\.\w)"
        if re.search(pattern, content_query, re.IGNORECASE):
            key = next(iter(keys))
            matches[key] = entries[key]
            content_query = re.sub(pattern, " ", content_query, flags=re.IGNORECASE)
    if len(matches) == 1 and re.search(r"\b(?:compare|versus|vs|and|both|other|across|between|also)\b", content_query, re.I):
        matches = {}
    if matches and query_terms(content_query):
        return " ".join(content_query.split()), matches
    return query, matches


def _supports(entry: ManifestEntry, route: Route) -> bool:
    space = ROUTE_SPACES[route]
    return space in entry.profiles and query_space(route) in entry.profiles


def available_routes(entries: dict[str, ManifestEntry]) -> tuple[Route, ...]:
    return tuple(route for route in ROUTE_SPACES if any(_supports(e, route) for e in entries.values()))


def _page_id(evidence: Evidence, entry: ManifestEntry) -> str | None:
    if evidence.kind == "page":
        return evidence.id
    if entry.source.kind == ".pdf":
        for location in evidence.locations:
            if location.page is not None:
                key = stable_id(evidence.source_id, f"page:{location.page}")
                return key if key in entry.evidence else None
    return None


def _select_evidence(
    matches: dict[Route, RouteMatch],
    page: Evidence | None,
    regions: Sequence[Evidence],
    terms: set[str],
) -> tuple[Evidence, float]:
    matched: dict[str, list[RouteMatch]] = {}
    for match in matches.values():
        if match.evidence.kind != "page":
            matched.setdefault(match.evidence.id, []).append(match)
    candidates = {key: rows[0].evidence for key, rows in matched.items()}
    for region in regions:
        if region.id not in candidates and term_coverage(terms, region.content) > 0:
            candidates[region.id] = region
    if not candidates and page is not None:
        return page, 0.0

    def priority(item: Evidence) -> tuple[float, float, str]:
        return (-term_coverage(terms, item.content),
                -reciprocal_rank_fusion(matched.get(item.id, ())), item.id)

    evidence = min(candidates.values(), key=priority)
    return evidence, term_coverage(terms, evidence.content)


class RetrievalPipeline:
    def __init__(self, text: TextEncoder, code: CodeEncoder, sparse: SparseEncoder, visual: VisualEncoder):
        self._encode = {"text": text.query, "code": code.query, "sparse": sparse.query, "visual": visual.query}

    def search(
        self,
        query: str,
        *,
        assets: AssetStore,
        vectors: VectorStore,
        mode: SearchMode = "auto",
        limit: int = 10,
        candidate_limit: int = 30,
        source_ids: Collection[str] | None = None,
    ) -> list[SearchHit]:
        entries = restrict_sources(indexed_entries(assets), source_ids)
        content_query, named = named_sources(query, entries)
        routes = routes_for(query, mode)
        if mode == "auto":
            available = available_routes(named or entries)
            if not set(routes).intersection(available):
                routes = available
        return self.search_routes(
            content_query, routes, entries=named or entries, assets=assets, vectors=vectors,
            rerank=mode in {"auto", "hybrid"}, limit=limit, candidate_limit=candidate_limit,
        )

    def search_routes(
        self, query: str, routes: tuple[Route, ...], *, entries: dict[str, ManifestEntry],
        assets: AssetStore, vectors: VectorStore, rerank: bool, limit: int, candidate_limit: int = 30,
        include_following_regions: bool = False,
    ) -> list[SearchHit]:
        """Run exact routes against the committed sources used for route validation."""
        query = query.strip()
        if not query:
            raise ValueError("Search query must contain text")
        if type(limit) is not int or type(candidate_limit) is not int or not 1 <= limit <= candidate_limit:
            raise ValueError("Search limits must be integers with 1 <= limit <= candidate_limit")

        @cache
        def read(relative: str) -> Evidence:
            return assets.read_evidence(relative)

        @cache
        def regions_by_page(source_id: str) -> dict[str, list[Evidence]]:
            entry = entries[source_id]
            pages: dict[str, list[Evidence]] = {}
            for path in entry.evidence.values():
                item = read(path)
                if item.kind in {"text", "figure", "table"} and (item.content or item.asset):
                    page_id = _page_id(item, entry)
                    if page_id is not None and any(location.bounds for location in item.locations):
                        pages.setdefault(page_id, []).append(item)
            return pages

        def page_regions(entry: ManifestEntry, page_id: str) -> list[Evidence]:
            if entry.pages:
                return [read(entry.evidence[key]) for key in entry.pages.get(page_id, ())]
            return regions_by_page(entry.source.id).get(page_id, [])

        @cache
        def encode(space: str) -> Embedding:
            return self._encode[space](query)

        groups: dict[str, dict[Route, RouteMatch]] = {}
        matched_regions: dict[str, list[tuple[Route, RouteMatch]]] = {}
        batches: dict[str, dict[Route, tuple[Embedding, Collection[str]]]] = {}
        for route in routes:
            space = query_space(route)
            indexed = {key: entry.profiles[space] for key, entry in entries.items()
                       if _supports(entry, route)}
            if not indexed:
                continue
            profile = next(iter(indexed.values()))
            if any(stored != profile for stored in indexed.values()):
                raise ValueError(f"Inconsistent index profiles for {route!r}")
            embedding = encode(space)
            if embedding.profile.space != space or embedding.profile != profile:
                raise ValueError(f"Query profile for {route!r} differs from the index profile")
            batches.setdefault(ROUTE_SPACES[route], {})[route] = (embedding, indexed.keys())

        results_by_route = {}
        for collection, requests in batches.items():
            responses = vectors.query_batch(collection, list(requests.values()), limit=candidate_limit)
            results_by_route.update(zip(requests, responses, strict=True))

        for route in routes:
            for rank, row in enumerate(results_by_route.get(route, ()), start=1):
                entry = entries[row.payload["source_id"]]
                if (path := entry.evidence.get(str(row.id))) is None:
                    continue
                evidence = read(path)
                key = _page_id(evidence, entry) or evidence.id
                match = RouteMatch(evidence, rank, row.score)
                groups.setdefault(key, {}).setdefault(route, match)
                if key != evidence.id:
                    matched_regions.setdefault(key, []).append((route, match))

        terms = query_terms(query)
        results = []
        for key, matches in groups.items():
            entry = entries[next(iter(matches.values())).evidence.source_id]
            anchor = read(entry.evidence[key])
            page = anchor if anchor.kind == "page" else None
            regions = [match.evidence for _, match in matched_regions.get(key, ())]
            selected, coverage = _select_evidence(matches, page, regions, terms)
            fused = reciprocal_rank_fusion(matches.values())
            reranked = fused * (1 + 0.25 * coverage) if rerank else fused
            results.append(SearchHit(selected, entry.source, page, matches, fused, reranked, coverage,
                                     region_matches=tuple(matched_regions.get(key, ()))))

        ranked = sorted(results, key=lambda hit: (-hit.rerank_score, -hit.fusion_score, hit.evidence.id))[:limit]
        for index, hit in enumerate(ranked):
            if not hit.page:
                continue
            entry = entries[hit.source.id]
            regions = page_regions(entry, hit.page.id)
            selected = hit.evidence
            if "visual" in hit.matches:
                selected, _ = _select_evidence(hit.matches, hit.page, regions, terms)
            following = ()
            if include_following_regions and selected.kind == "text":
                for position, item in enumerate(regions):
                    if item.id == selected.id:
                        following = tuple(region for region in regions[position + 1:position + 3]
                                          if region.kind == "text")
                        break
            candidates = tuple(sorted(regions, key=lambda item: -term_coverage(terms, item.content)))
            ranked[index] = replace(hit, evidence=selected, regions=candidates, following_regions=following)
        return ranked
