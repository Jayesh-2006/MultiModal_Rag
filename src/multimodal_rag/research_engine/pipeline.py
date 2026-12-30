"""Run bounded, evidence-dependent retrieval through the shared retrieval pipeline."""
from collections.abc import Collection
from dataclasses import replace
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..retrieval_engine.models import SearchHit
from ..indexing_engine.manifest import ManifestEntry
from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore
from ..retrieval_engine.pipeline import (
    RetrievalPipeline, available_routes, indexed_entries, named_sources, restrict_sources,
)
from .context import Packet, hit_items, pack_context, select_evidence
from .generation import generate_answer, resolve_claims
from .gemini import Gemini
from .models import Draft, Hop, Plan, Requirement, ResearchDiagnostics, ResearchLimits, ResearchResult
from .planning import plan_query, select_routes


class ResearchState(TypedDict, total=False):
    entries: dict[str, ManifestEntry]
    plan: Plan
    pending: list[Requirement]
    new_evidence: bool
    planning_calls: int
    calls: int
    fallback: str | None
    hits: list[SearchHit]
    hops: list[Hop]
    packets: list[Packet]
    seen: set[tuple]
    reason: str
    draft: Draft
    result: ResearchResult


def research(
    question: str, *, retrieval: RetrievalPipeline, assets: AssetStore, vectors: VectorStore,
    client: Gemini, limits: ResearchLimits, source_ids: Collection[str] | None = None,
) -> ResearchResult:
    start = perf_counter()
    question = question.strip()
    if not 1 <= len(question) <= 512:
        raise ValueError("Research questions must contain 1 to 512 characters")

    def plan_initial(state: ResearchState):
        entries = restrict_sources(indexed_entries(assets), source_ids)
        available = available_routes(entries)
        if not available:
            return dict(entries=entries, reason="No indexed evidence is available.")
        file_types = sorted({entry.source.kind for entry in entries.values()})
        planned, calls, fallback = plan_query(question, client, available, file_types, limits)
        return dict(entries=entries, plan=planned, pending=planned.requirements, calls=calls,
                    planning_calls=calls, fallback=fallback)

    def retrieve(state: ResearchState):
        entries = state["entries"]
        hits, hops, seen = list(state["hits"]), list(state["hops"]), set(state["seen"])
        fallback = state.get("fallback")
        # The plan is bounded at creation. Follow-ups consume one remaining hop.
        original = {}
        if len(state["plan"].requirements) == 1:
            _, original = named_sources(question, entries)
        for need in state["pending"]:
            query, named = named_sources(need.query, entries)
            if not named and len(original) == 1:
                named = original
            scope = named or entries
            routes, mode, reason = select_routes(need, available_routes(scope))
            key = (routes, tuple(sorted(scope)), " ".join(query.casefold().split()))
            if key in seen:
                continue
            seen.add(key)
            found = retrieval.search_routes(
                query, routes, entries=scope, assets=assets, vectors=vectors,
                rerank=len(routes) > 1 if mode is None else mode in {"auto", "hybrid"},
                limit=limits.hits_per_hop, include_following_regions=True,
            )
            hits.extend(found)
            candidates = tuple(item.id for hit in found for item in hit_items(hit))
            hops.append(Hop(need.query, mode, (), routes, tuple(need.routes), fallback or reason,
                            retrieved_ids=candidates))
            fallback = None
        return dict(hits=hits, hops=hops, seen=seen, pending=[], fallback=None)

    def pack(state: ResearchState):
        required = {need.kind for need in state["plan"].requirements}
        selected = select_evidence(state["hits"], required)
        packets = pack_context(
            selected, assets, max_chars=limits.max_chars, max_images=limits.max_images,
            max_image_bytes=limits.max_image_bytes, max_packets=limits.max_packets,
            required=required, searches=[set(hop.retrieved_ids) for hop in state["hops"]],
        )
        previous = {p.evidence.id for p in state["packets"]}
        packed = {p.evidence.id for p in packets}
        chosen = {c.evidence.id for c in selected} | packed
        # Recompute the trace after every follow-up so displaced packets disappear.
        hops, seen = [], set()
        for hop in state["hops"]:
            unique, duplicates = [], []
            for key in hop.retrieved_ids:
                (duplicates if key in seen else unique).append(key)
                seen.add(key)
            hops.append(replace(hop, duplicate_ids=tuple(duplicates),
                                selected_ids=tuple(key for key in unique if key in chosen),
                                evidence_ids=tuple(key for key in unique if key in packed)))
        return dict(packets=packets, new_evidence=bool(packed - previous), hops=hops)

    def can_search(state: ResearchState, calls: int) -> bool:
        packets = state["packets"]
        full = len(packets) >= limits.max_packets and not packets[-1].supplemental
        return not full and len(state["hops"]) < limits.max_hops and calls < limits.max_calls

    def answer(state: ResearchState):
        calls = state["calls"] + 1
        draft = generate_answer(
            client, question, state["plan"], state["packets"], can_search(state, calls),
            available_routes(state["entries"]), state["hops"][-1],
        )
        return dict(draft=draft, calls=calls, reason=draft.missing.strip() or "The retrieved evidence is insufficient.")

    def follow_up(state: ResearchState):
        draft = state["draft"]
        if not draft.sufficient and draft.follow_up and can_search(state, state["calls"]):
            return dict(pending=[draft.follow_up])
        return {}

    def finish(state: ResearchState):
        claims = ()
        reason = state["reason"]
        if (draft := state.get("draft")) and draft.sufficient:
            claims = resolve_claims(draft, state["packets"], state["plan"])
            reason = "Incomplete or invalid claim citations for the required evidence."
        diagnostics = ResearchDiagnostics(
            perf_counter() - start, state["planning_calls"],
            sum(bool(p.text) for p in state["packets"]), sum(bool(p.image) for p in state["packets"]),
        )
        return dict(result=ResearchResult(claims, tuple(state["hops"]), state["calls"],
                                          None if claims else reason, diagnostics))

    graph = StateGraph(ResearchState)
    for node in (plan_initial, retrieve, pack, answer, follow_up, finish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan_initial")
    graph.add_conditional_edges("plan_initial", lambda s: "retrieve" if s["pending"] else "finish")
    graph.add_edge("retrieve", "pack")
    graph.add_conditional_edges("pack", lambda s: "answer" if s["new_evidence"] else "finish")
    graph.add_edge("answer", "follow_up")
    graph.add_conditional_edges("follow_up", lambda s: "retrieve" if s["pending"] else "finish")
    graph.add_edge("finish", END)
    initial = ResearchState(hits=[], hops=[], packets=[], seen=set(), pending=[], calls=0, planning_calls=0,
                            reason="No usable evidence within the context limits.")
    return graph.compile().invoke(initial, config={"recursion_limit": 10 + 4 * limits.max_hops})["result"]
