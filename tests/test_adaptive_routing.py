from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from multimodal_rag.core.models import Evidence, Source
from multimodal_rag.research_engine import intent, pipeline
from multimodal_rag.research_engine.models import Draft, Plan, Requirement, ResearchLimits
from multimodal_rag.retrieval_engine.models import SearchHit


@pytest.fixture
def predictor(monkeypatch):
    monkeypatch.setattr(intent, "_EXAMPLES", (
        ("direct", "code", ("code", "code_sparse"), ("code1", "code2")),
        ("direct", "document", ("text",), ("prose1", "prose2")),
        ("dependent", "general", ("code", "text"), ("link1", "link2")),
    ))
    vectors = {"code": (1, 0, 0), "prose": (0, 1, 0), "link": (0, 0, 1), "tie": (0.707, 0.707, 0)}
    encoder = Mock(documents=lambda rows: [SimpleNamespace(values=vectors[row.rstrip("12")]) for row in rows])
    return intent.IntentPredictor(encoder)


def test_predictor_abstains_on_ties_and_missing_routes(predictor):
    routes = ("code", "code_sparse", "text")
    assert predictor.predict("code", routes).use_local
    assert predictor.predict("code", ("code", "text")).reason == "unavailable_prediction"
    assert predictor.predict("tie", routes).reason == "ambiguous_intent"
    dependent = predictor.predict("link", routes)
    assert dependent.complexity == "dependent" and not dependent.use_local


@pytest.mark.parametrize("recover", ["none", "follow_up", "empty", "budget"])
def test_local_route_can_recover_within_limits(monkeypatch, predictor, recover):
    monkeypatch.setattr(pipeline, "indexed_entries", lambda assets: {})
    monkeypatch.setattr(pipeline, "available_routes", lambda entries: ("code", "code_sparse", "text"))
    source = Source("s", "file", ".py", "hash")

    def search(query, routes, **kwargs):
        if recover in {"empty", "budget"} and routes == ("code", "code_sparse"):
            return []
        kind = "code" if "code" in routes else "text"
        return [SearchHit(Evidence(kind, source.id, kind, content="lookup"), source, None, {}, 1, 1, 1)]

    need = Requirement(query="more", kind="general", routes=["text"])
    answer = Draft(sufficient=True, claims=[{"text": "Found", "citations": ["E1"]}], missing="", follow_up=None)
    responses = {
        "none": [answer],
        "follow_up": [Draft(sufficient=False, claims=[], missing="more", follow_up=need), answer],
        "empty": [Plan(requirements=[need]), answer],
        "budget": [],
    }[recover]
    client = Mock()
    client.generate.side_effect = responses
    result = pipeline.research(
        "code", retrieval=Mock(search_routes=search), assets=Mock(), vectors=Mock(), client=client,
        limits=ResearchLimits(max_calls=1 if recover == "budget" else 3), strategy="adaptive", predictor=predictor,
    )
    assert result.diagnostics.decision == "direct_agreement"
    assert not result.diagnostics.initial_planning
    assert result.diagnostics.planning_calls == int(recover == "empty")
    assert result.calls == client.generate.call_count == len(responses)
    assert result.abstained == (recover == "budget")
    assert result.hops[0].routes == ("code", "code_sparse")
    if recover in {"empty", "follow_up"}:
        assert result.hops[1].routes == ("text",)
