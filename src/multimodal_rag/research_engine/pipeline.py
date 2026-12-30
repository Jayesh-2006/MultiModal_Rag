"""Run bounded, evidence-dependent retrieval through the shared retrieval pipeline."""
from collections.abc import Collection
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..retrieval_engine.models import SearchHit, SearchMode
from ..retrieval_engine.routes import Route
from ..indexing_engine.manifest import ManifestEntry
from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore
from ..retrieval_engine.pipeline import (
    RetrievalPipeline, available_routes, indexed_entries, named_sources, restrict_sources,
)
from .context import Packet, build_context
from .generation import generate_answer, resolve_claims
from .gemini import Gemini
from .intent import IntentPredictor
from .models import (
    Claim, Draft, Hop, IntentPrediction, Plan, Requirement, ResearchDiagnostics, ResearchLimits, ResearchResult, ResearchStrategy,
)
from .planning import plan_query, select_routes


class ResearchState(TypedDict, total=False):
    entries: dict[str, ManifestEntry]
    available: tuple[Route, ...]
    prediction: IntentPrediction | None
    decision: str
    local_seconds: float | None
    locally_routed: bool
    plan: Plan
    pending: list[Requirement]
    plan_fallback: str | None
    initial_planning: bool
    planning_calls: int
    replan_reason: str | None
    calls: int
    hits: list[SearchHit]
    hops: list[Hop]
    packets: list[Packet]
    seen: set[tuple]
    supplied: set[str]
    reason: str
    need: Requirement | None
    can_search: bool
    query: str
    scope: dict[str, ManifestEntry]
    routes: tuple[Route, ...]
    mode: SearchMode | None
    fallback: str | None
    draft: Draft
    claims: tuple[Claim, ...]
    result: ResearchResult


def research(
    question: str, *, retrieval: RetrievalPipeline, assets: AssetStore, vectors: VectorStore,
    client: Gemini, limits: ResearchLimits, strategy: ResearchStrategy = "gemini",
    predictor: IntentPredictor | None = None,
    source_ids: Collection[str] | None = None,
) -> ResearchResult:
    start = perf_counter()
    question = question.strip()
    if not 1 <= len(question) <= 512:
        raise ValueError("Research questions must contain 1 to 512 characters")

    def initialize(state: ResearchState):
        entries = restrict_sources(indexed_entries(assets), source_ids)
        available = available_routes(entries)
        prediction = None
        local_seconds = None
        if not available:
            return dict(result=ResearchResult((), (), 0, "No indexed evidence is available.", ResearchDiagnostics(
                strategy, "no_indexed_routes", None, None, perf_counter() - start, False, 0,
            )))
        decision = "gemini_strategy"
        if strategy == "adaptive":
            decision = "predictor_unavailable"
            if predictor is not None:
                prediction_start = perf_counter()
                try:
                    prediction = predictor.predict(question, available)
                except (OSError, RuntimeError, ValueError):
                    decision = "predictor_error"
                else:
                    decision = prediction.reason
                    if prediction.use_local and prediction.kind == "visual" and not (
                        limits.max_images and limits.max_image_bytes
                    ):
                        decision = "visual_context_disabled"
                local_seconds = perf_counter() - prediction_start
        return dict(entries=entries, available=available, prediction=prediction,
                    local_seconds=local_seconds, decision=decision)

    def plan_initial(state: ResearchState):
        entries, available = state["entries"], state["available"]
        prediction, decision = state["prediction"], state["decision"]
        file_types = sorted({entry.source.kind for entry in entries.values()})
        locally_routed = prediction is not None and prediction.use_local and decision == prediction.reason
        if locally_routed:
            plan = Plan(requirements=[Requirement(query=question, kind=prediction.kind, routes=list(prediction.routes))])
            calls, plan_fallback = 0, None
        else:
            plan, calls, plan_fallback = plan_query(question, client, available, file_types, limits)
        return dict(plan=plan, pending=list(plan.requirements), calls=calls, planning_calls=calls,
                    initial_planning=bool(calls), locally_routed=locally_routed, plan_fallback=plan_fallback)

    def context_full(state: ResearchState) -> bool:
        packets = state["packets"]
        return len(packets) >= limits.max_packets and not packets[-1].supplemental

    def select(state: ResearchState):
        if len(state["hops"]) >= limits.max_hops or state["calls"] >= limits.max_calls:
            return {}
        entries = restrict_sources(indexed_entries(assets), source_ids)
        available = available_routes(entries)
        if not state["pending"]:
            return dict(entries=entries, available=available)
        need, *pending = state["pending"]
        content_query, named = named_sources(need.query, entries)
        _, original_sources = named_sources(question, entries)
        scope = original_sources if len(state["plan"].requirements) == len(original_sources) == 1 else named
        search_entries = scope or entries
        routes, mode, fallback = select_routes(need, available_routes(search_entries) if scope else available)
        key = (routes, tuple(sorted(scope)), " ".join(content_query.casefold().split()))
        updates = dict(entries=entries, available=available, pending=pending)
        if key in state["seen"]:
            return updates
        return dict(updates, need=need, query=content_query, scope=search_entries, routes=routes,
                    mode=mode, fallback=fallback, seen=state["seen"] | {key})

    def next_step(state: ResearchState):
        if len(state["hops"]) >= limits.max_hops or state["calls"] >= limits.max_calls:
            return "finish"
        if state["need"] is not None:
            return "retrieve"
        if state["pending"]:
            return "select"
        if (state["locally_routed"] and state["available"] and state["calls"] + 1 < limits.max_calls
                and not context_full(state)):
            return "replan"
        return "finish"

    def replan(state: ResearchState):
        remaining = ResearchLimits(
            max_hops=limits.max_hops - len(state["hops"]), max_calls=limits.max_calls - state["calls"],
            hits_per_hop=limits.hits_per_hop,
        )
        file_types = sorted({entry.source.kind for entry in state["entries"].values()})
        plan, used, fallback = plan_query(question, client, state["available"], file_types, remaining)
        return dict(plan=plan, pending=list(plan.requirements), plan_fallback=fallback,
                    calls=state["calls"] + used, planning_calls=state["planning_calls"] + used,
                    locally_routed=False, replan_reason="local_evidence_insufficient")

    def retrieve(state: ResearchState):
        mode, routes = state["mode"], state["routes"]
        hits = retrieval.search_routes(
            state["query"], routes, entries=state["scope"], assets=assets, vectors=vectors,
            rerank=len(routes) > 1 if mode is None else mode in {"auto", "hybrid"},
            limit=limits.hits_per_hop, include_following_regions=True,
        )
        return dict(hits=state["hits"] + hits)

    def pack(state: ResearchState):
        packets = build_context(
            state["hits"], assets, max_chars=limits.max_chars, max_images=limits.max_images,
            max_image_bytes=limits.max_image_bytes, max_packets=limits.max_packets,
            required={need.kind for need in state["plan"].requirements},
        )
        added = tuple(p.evidence.id for p in packets if p.evidence.id not in state["supplied"])
        need = state["need"]
        hop = Hop(need.query, state["mode"], added, state["routes"], tuple(need.routes),
                  state["plan_fallback"] or state["fallback"])
        return dict(packets=packets, hops=state["hops"] + [hop], supplied=state["supplied"] | set(added),
                    plan_fallback=None, need=None)

    def answer(state: ResearchState):
        calls = state["calls"] + 1
        can_search = (len(state["hops"]) < limits.max_hops and calls < limits.max_calls
                      and not context_full(state))
        draft = generate_answer(client, question, state["plan"], state["packets"], can_search,
                                state["available"], state["hops"][-1])
        return dict(draft=draft, calls=calls, can_search=can_search)

    def validate(state: ResearchState):
        draft = state["draft"]
        if draft.sufficient:
            claims = resolve_claims(draft, state["packets"], state["plan"])
            return dict(claims=claims, reason="Incomplete or invalid claim citations for the required evidence.")
        pending = state["pending"]
        if state["can_search"] and draft.follow_up:
            pending = [draft.follow_up, *pending]
        return dict(pending=pending, reason=draft.missing.strip() or "The retrieved evidence is insufficient.")

    def finish(state: ResearchState):
        diagnostics = ResearchDiagnostics(
            strategy, state["decision"], state["prediction"], state["local_seconds"], perf_counter() - start,
            state["initial_planning"], state["planning_calls"], state["replan_reason"],
        )
        result = ResearchResult(state["claims"], tuple(state["hops"]), state["calls"],
                                None if state["claims"] else state["reason"], diagnostics)
        return dict(result=result)

    graph = StateGraph(ResearchState)
    for node in (initialize, plan_initial, select, replan, retrieve, pack, answer, validate, finish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "initialize")
    graph.add_conditional_edges("initialize", lambda s: END if "result" in s else "plan_initial")
    graph.add_edge("plan_initial", "select")
    graph.add_conditional_edges("select", next_step, ["finish", "retrieve", "select", "replan"])
    graph.add_edge("replan", "select")
    graph.add_edge("retrieve", "pack")
    graph.add_conditional_edges("pack", lambda s: "answer" if s["hops"][-1].evidence_ids else "select")
    graph.add_edge("answer", "validate")
    graph.add_conditional_edges("validate", lambda s: "finish" if s["claims"] or not s["can_search"] else "select")
    graph.add_edge("finish", END)
    initial = ResearchState(hits=[], hops=[], packets=[], seen=set(), supplied=set(), claims=(),
                            need=None, replan_reason=None, reason="No usable evidence within the context limits.")
    return graph.compile().invoke(initial, config={"recursion_limit": 10 + 10 * limits.max_hops})["result"]
