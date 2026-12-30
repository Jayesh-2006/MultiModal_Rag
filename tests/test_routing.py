from unittest.mock import Mock

import pytest

from multimodal_rag.core.models import Evidence, Source
from multimodal_rag.research_engine import pipeline
from multimodal_rag.research_engine.gemini import GenerationError, InvalidModelOutput
from multimodal_rag.research_engine.models import Draft, Plan, Requirement, ResearchLimits
from multimodal_rag.research_engine.planning import select_routes
from multimodal_rag.retrieval_engine.models import SearchHit


def test_validate_routes_without_expanding_modes():
    def select(*routes):
        need = Requirement(query="diagram.py", kind="document", routes=list(routes))
        return select_routes(need, ("text", "sparse", "code_sparse"))

    assert select("code_sparse", "sparse", "bad", "visual", "sparse") == (
        ("sparse", "code_sparse"), None, None,
    )
    assert select("sparse") == (("sparse",), None, None)
    assert select() == (("text",), "text", "empty_routes")
    assert select("bad") == (("text",), "text", "invalid_routes")
    assert select("visual") == (("text",), "text", "unavailable_routes")


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(pipeline, "indexed_entries", lambda assets: {})
    monkeypatch.setattr(pipeline, "available_routes", lambda entries: ("text", "sparse", "code_sparse"))
    source = Source("s", "file", ".txt", "hash")

    def search(query, routes, **kwargs):
        kind = "code" if routes == ("code_sparse",) else "text"
        item = Evidence(kind, source.id, kind, content="lookup")
        return [SearchHit(item, source, None, {}, 1, 1, 1)]

    def execute(*responses, **limits):
        client = Mock()
        client.generate.side_effect = responses
        result = pipeline.research(
            "lookup", retrieval=Mock(search_routes=search), assets=Mock(), vectors=Mock(),
            client=client, limits=ResearchLimits(**limits),
        )
        assert client.generate.call_count == result.calls == len(responses)
        return result

    return execute


def answer(ref):
    return Draft(sufficient=True, missing="", follow_up=None, claims=[{"text": "Found", "citations": [ref]}])


def test_direct_plan_follow_up_and_kind_coverage(run):
    plan = Plan(requirements=[Requirement(query="lookup", kind="code", routes=["text"])])
    gap = Draft(sufficient=False, missing="implementation", claims=[],
                follow_up=Requirement(query="lookup", kind="code", routes=["code_sparse"]))
    result = run(plan, gap, answer("E2"), max_calls=3)
    assert [h.routes for h in result.hops] == [("text",), ("code_sparse",)]
    assert result.claims[0].citations[0].kind == "code"
    assert run(plan, answer("E1"), max_hops=1).abstained
    assert run(plan, gap, max_calls=2).abstained
    assert run(plan, gap, max_packets=1).abstained


def test_budget_fallback_and_planner_errors(run):
    result = run(answer("E1"), max_calls=1)
    assert not result.abstained and result.hops[0].fallback_reason == "call_budget"
    result = run(InvalidModelOutput(), answer("E9"), max_calls=2)
    assert result.abstained and result.hops[0].fallback_reason == "invalid_plan"
    with pytest.raises(GenerationError, match="provider"):
        run(GenerationError("provider"))


def test_all_planned_searches_before_answer_with_two_calls(run):
    plan = Plan(requirements=[
        Requirement(query="first", kind="document", routes=["text"]),
        Requirement(query="second", kind="code", routes=["code_sparse"]),
    ])
    draft = Draft(sufficient=True, missing="", follow_up=None,
                  claims=[{"text": "Both facts", "citations": ["E1", "E2"]}])
    result = run(plan, draft, max_calls=2, max_hops=2)
    assert [hop.query for hop in result.hops] == ["first", "second"]
    assert not result.abstained
    assert result.calls == 2
