"""Run bounded, evidence-dependent retrieval through the shared retrieval pipeline."""
from collections.abc import Collection
from time import perf_counter

from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore
from ..retrieval_engine.pipeline import (
    RetrievalPipeline, available_routes, indexed_entries, named_sources, restrict_sources,
)
from .context import build_context
from .generation import generate_answer, resolve_claims
from .gemini import Gemini
from .intent import IntentPredictor
from .models import (
    Hop, Plan, Requirement, ResearchDiagnostics, ResearchLimits, ResearchResult, ResearchStrategy,
)
from .planning import plan_query, select_routes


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
    entries = restrict_sources(indexed_entries(assets), source_ids)
    available = available_routes(entries)
    prediction = None
    local_seconds = None
    if not available:
        return ResearchResult((), (), 0, "No indexed evidence is available.", ResearchDiagnostics(
            strategy, "no_indexed_routes", None, None, perf_counter() - start, False, 0,
        ))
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

    file_types = sorted({entry.source.kind for entry in entries.values()})
    locally_routed = prediction is not None and prediction.use_local and decision == prediction.reason
    if locally_routed:
        plan = Plan(requirements=[Requirement(query=question, kind=prediction.kind, routes=list(prediction.routes))])
        calls, plan_fallback = 0, None
    else:
        plan, calls, plan_fallback = plan_query(question, client, available, file_types, limits)
    initial_planning = bool(calls)
    planning_calls = calls
    replan_reason = None
    pending = list(plan.requirements)
    hits = []
    hops = []
    packets = []
    seen = set()
    supplied = set()
    reason = "No usable evidence within the context limits."

    def diagnostics() -> ResearchDiagnostics:
        return ResearchDiagnostics(
            strategy, decision, prediction, local_seconds, perf_counter() - start,
            initial_planning, planning_calls, replan_reason,
        )

    def context_full() -> bool:
        return len(packets) >= limits.max_packets and not packets[-1].supplemental

    while (pending or locally_routed) and len(hops) < limits.max_hops and calls < limits.max_calls:
        entries = restrict_sources(indexed_entries(assets), source_ids)
        available = available_routes(entries)
        if not pending:
            if not locally_routed or not available or calls + 1 >= limits.max_calls or context_full():
                break
            # An empty retrieval, rejected citation or failed follow-up can reopen the plan.
            remaining = ResearchLimits(
                max_hops=limits.max_hops - len(hops), max_calls=limits.max_calls - calls,
                hits_per_hop=limits.hits_per_hop,
            )
            file_types = sorted({entry.source.kind for entry in entries.values()})
            plan, used, plan_fallback = plan_query(question, client, available, file_types, remaining)
            calls += used
            planning_calls += used
            replan_reason = "local_evidence_insufficient"
            locally_routed = False
            pending = list(plan.requirements)
        need = pending.pop(0)
        content_query, named = named_sources(need.query, entries)
        _, original_sources = named_sources(question, entries)
        scope = original_sources if len(plan.requirements) == len(original_sources) == 1 else named
        search_entries = scope or entries
        routes, mode, fallback = select_routes(need, available_routes(search_entries) if scope else available)
        key = (routes, tuple(sorted(scope)), " ".join(content_query.casefold().split()))
        if key in seen:
            continue
        seen.add(key)
        hits.extend(retrieval.search_routes(
            content_query, routes, entries=search_entries, assets=assets, vectors=vectors,
            rerank=len(routes) > 1 if mode is None else mode in {"auto", "hybrid"},
            limit=limits.hits_per_hop, include_following_regions=True,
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
                      and not context_full())
        draft = generate_answer(client, question, plan, packets, can_search, available, hops[-1])
        if draft.sufficient:
            claims = resolve_claims(draft, packets, plan)
            if claims:
                return ResearchResult(claims, tuple(hops), calls, diagnostics=diagnostics())
            reason = "Incomplete or invalid claim citations for the required evidence."
        else:
            reason = draft.missing.strip() or "The retrieved evidence is insufficient."
            if can_search and draft.follow_up:
                pending.insert(0, draft.follow_up)
        if not can_search:
            break

    return ResearchResult((), tuple(hops), calls, reason, diagnostics())
