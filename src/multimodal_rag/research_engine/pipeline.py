"""Run bounded, evidence-dependent retrieval through the existing search SDK."""
from collections.abc import Callable

from ..core.storage.assets import AssetStore
from ..retrieval_engine.models import SearchHit
from .context import build_context
from .generation import generate_answer, resolve_claims
from .gemini import Gemini
from .models import Hop, ResearchLimits, ResearchResult
from .planning import plan_query, search_mode


def research(
    question: str, *, search: Callable[..., list[SearchHit]], assets: AssetStore,
    client: Gemini, limits: ResearchLimits,
) -> ResearchResult:
    question = question.strip()
    if not 1 <= len(question) <= 512:
        raise ValueError("Research questions must contain 1 to 512 characters")
    plan, calls = plan_query(question, client, limits)
    pending = list(plan.requirements)
    hits = []
    hops = []
    seen = set()
    supplied = set()
    reason = "No usable evidence within the context limits."

    while pending and len(hops) < limits.max_hops and calls < limits.max_calls:
        need = pending.pop(0)
        mode = search_mode(need)
        key = (mode, " ".join(need.query.casefold().split()))
        if key in seen:
            continue
        seen.add(key)
        hits.extend(search(need.query, mode=mode, limit=limits.hits_per_hop))
        packets = build_context(
            hits, assets, max_chars=limits.max_chars, max_images=limits.max_images,
            max_image_bytes=limits.max_image_bytes, max_packets=limits.max_packets,
        )
        added = tuple(p.evidence.id for p in packets if p.evidence.id not in supplied)
        hops.append(Hop(need.query, mode, added))
        if not added:
            continue
        supplied.update(added)
        calls += 1
        can_search = (len(hops) < limits.max_hops and calls < limits.max_calls
                      and len(packets) < limits.max_packets and len(plan.requirements) > 1)
        draft = generate_answer(client, question, plan, packets, can_search)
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
