"""Run bounded, evidence-dependent retrieval through the shared retrieval pipeline."""

from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore
from ..retrieval_engine.pipeline import RetrievalPipeline, available_routes, indexed_entries
from .context import build_context
from .generation import generate_answer, resolve_claims
from .gemini import Gemini
from .models import Hop, ResearchLimits, ResearchResult
from .planning import plan_query, select_routes


def research(
    question: str, *, retrieval: RetrievalPipeline, assets: AssetStore, vectors: VectorStore,
    client: Gemini, limits: ResearchLimits,
) -> ResearchResult:
    question = question.strip()
    if not 1 <= len(question) <= 512:
        raise ValueError("Research questions must contain 1 to 512 characters")
    entries = indexed_entries(assets)
    available = available_routes(entries)
    if not available:
        return ResearchResult((), (), 0, "No indexed evidence is available.")
    file_types = sorted({entry.source.kind for entry in entries.values()})
    plan, calls, plan_fallback = plan_query(question, client, available, file_types, limits)
    pending = list(plan.requirements)
    hits = []
    hops = []
    seen = set()
    supplied = set()
    reason = "No usable evidence within the context limits."

    while pending and len(hops) < limits.max_hops and calls < limits.max_calls:
        need = pending.pop(0)
        entries = indexed_entries(assets)
        available = available_routes(entries)
        routes, mode, fallback = select_routes(need, available)
        key = (routes, " ".join(need.query.casefold().split()))
        if key in seen:
            continue
        seen.add(key)
        hits.extend(retrieval.search_routes(
            need.query, routes, entries=entries, assets=assets, vectors=vectors,
            rerank=len(routes) > 1 if mode is None else mode in {"auto", "hybrid"},
            limit=limits.hits_per_hop,
        ))
        packets = build_context(
            hits, assets, max_chars=limits.max_chars, max_images=limits.max_images,
            max_image_bytes=limits.max_image_bytes, max_packets=limits.max_packets,
        )
        added = tuple(p.evidence.id for p in packets if p.evidence.id not in supplied)
        hops.append(Hop(need.query, mode, added, routes, tuple(need.routes), plan_fallback or fallback))
        plan_fallback = None
        if not added:
            continue
        supplied.update(added)
        calls += 1
        can_search = (len(hops) < limits.max_hops and calls < limits.max_calls
                      and len(packets) < limits.max_packets)
        draft = generate_answer(client, question, plan, packets, can_search, available, hops[-1])
        if draft.sufficient:
            claims = resolve_claims(draft, packets, plan)
            if claims:
                return ResearchResult(claims, tuple(hops), calls)
            reason = "Incomplete or invalid claim citations for the required evidence."
        else:
            reason = draft.missing.strip() or "The retrieved evidence is insufficient."
            if can_search and draft.follow_up:
                pending.insert(0, draft.follow_up)
        if not can_search:
            break

    return ResearchResult((), tuple(hops), calls, reason)
