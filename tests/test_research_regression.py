from unittest.mock import Mock

import pytest

from multimodal_rag.core.models import EmbeddingProfile, Evidence, Source, SourceLocation
from multimodal_rag.indexing_engine.manifest import ManifestEntry
from multimodal_rag.research_engine import pipeline
from multimodal_rag.research_engine.context import build_context
from multimodal_rag.research_engine.models import Draft, Plan, Requirement, ResearchLimits
from multimodal_rag.retrieval_engine.models import SearchHit


@pytest.mark.parametrize("kind,ref,accepted", [
    ("document", "E1", True), ("code", "E1", False), ("document", "E9", False),
])
def test_named_scan_citation(monkeypatch, tmp_path, kind, ref, accepted):
    source = Source("scan", "Field_Portfolio.pdf", ".pdf", "hash")
    page = Evidence("render", source.id, "page", asset="page.png", locations=[SourceLocation(page=1)])
    (tmp_path / page.asset).write_bytes(b"render")
    profile = EmbeddingProfile("visual", "rev", "visual", 1)
    entries = {
        source.id: ManifestEntry(source, "v", "indexed", profiles={"visual": profile}),
        "other": ManifestEntry(Source("other", "other.pdf", ".pdf", "hash"), "v", "indexed",
                               profiles={"visual": profile}),
    }
    monkeypatch.setattr(pipeline, "indexed_entries", lambda assets: entries)
    need = Requirement(query="projects", kind=kind, routes=["visual"])
    plan = Plan(requirements=[need])
    draft = Draft(sufficient=True, missing="", follow_up=None,
                  claims=[{"text": "Cedar Beacon and Quartz Survey", "citations": [ref]}])
    client = Mock()
    client.generate.side_effect = [plan, draft]
    search = Mock(return_value=[SearchHit(page, source, page, {}, 1, 1, 0)])
    result = pipeline.research(
        "Projects in Field_Portfolio.pdf", retrieval=Mock(search_routes=search),
        assets=Mock(path=lambda name: tmp_path / name), vectors=Mock(), client=client,
        limits=ResearchLimits(),
    )
    assert list(search.call_args.kwargs["entries"]) == ["scan"]
    assert result.calls == client.generate.call_count == 2
    assert result.hops[0].evidence_ids == ("render",)
    assert result.hops[0].routes == ("visual",)
    packet, = client.generate.call_args.args[2]
    assert (packet.ref, packet.image) == ("E1", b"render")
    assert result.abstained != accepted
    if accepted:
        assert result.claims[0].citations[0].evidence_id == "render"


def test_duplicate_follow_up(monkeypatch):
    source = Source("doc", "notes.txt", ".txt", "hash")
    profile = EmbeddingProfile("text", "rev", "text", 1)
    entry = ManifestEntry(source, "v", "indexed", profiles={"text": profile})
    monkeypatch.setattr(pipeline, "indexed_entries", lambda assets: {"doc": entry})
    need = Requirement(query="lookup", kind="document", routes=["text"])
    client = Mock()
    client.generate.side_effect = [
        Plan(requirements=[need]),
        Draft(sufficient=False, missing="gap", claims=[],
              follow_up=need.model_copy(update={"query": "LOOKUP"})),
    ]
    item = Evidence("text", "doc", "text", content="lookup")
    search = Mock(return_value=[SearchHit(item, source, None, {}, 1, 1, 1)])
    result = pipeline.research(
        "lookup", retrieval=Mock(search_routes=search), assets=Mock(), vectors=Mock(),
        client=client, limits=ResearchLimits(),
    )
    assert result.abstained and result.reason == "gap"
    assert search.call_count == len(result.hops) == 1
    assert result.calls == client.generate.call_count == 2


def test_pdf_following_regions_after_primary_hits():
    source = Source("resume", "resume.pdf", ".pdf", "hash")
    loc = [SourceLocation(page=1, bounds=(0, 0, 1, 0.4))]
    first = Evidence("first", source.id, "text", "Projects\nAurora Queue", loc)
    second = Evidence("second", source.id, "text", "Marigold Maps", loc)
    page = Evidence("render", source.id, "page", locations=loc)
    unrelated = Source("handbook", "handbook.md", ".md", "hash")
    other = Evidence("other", unrelated.id, "text", "handbook")
    hits = [
        SearchHit(first, source, page, {}, 1, 1, 1, following_regions=(second,)),
        SearchHit(other, unrelated, None, {}, 1, 1, 1),
    ]
    budgets = dict(max_chars=100, max_images=0, max_image_bytes=0)
    packets = build_context(hits, Mock(), max_packets=3, **budgets)
    assert [(p.ref, p.evidence.id, p.supplemental) for p in packets] == [
        ("E1", "first", False), ("E2", "other", False), ("E3", "second", True),
    ]
    assert build_context(hits, Mock(), max_packets=2, **budgets) == packets[:2]


def test_table_and_code_take_priority_over_unrelated_prose():
    pdf = Source("pdf", "ledger.pdf", ".pdf", "hash")
    page = Evidence("page", "pdf", "page", locations=[SourceLocation(page=1)])
    prose = Evidence("prose", "pdf", "text", "Published figures", page.locations)
    table = Evidence("table", "pdf", "table", "Sable | 72", page.locations, "page")
    code = Source("code", "relay.py", ".py", "hash")
    function = Evidence("function", "code", "code", "threshold = 37")
    hits = [
        SearchHit(prose, pdf, page, {}, 1, 1, 1, regions=(prose, table)),
        SearchHit(function, code, None, {}, 1, 1, 1),
    ]
    packets = build_context(hits, Mock(), max_chars=100, max_images=0, max_image_bytes=0,
                            max_packets=2, required={"code", "table"})
    assert {p.evidence.id for p in packets} == {"table", "function"}


def test_named_scan_auto_search(monkeypatch):
    from multimodal_rag.retrieval_engine import pipeline as retrieval

    source = Source("scan", "portfolio.pdf", ".pdf", "hash")
    entry = ManifestEntry(source, "v", "indexed", profiles={"visual": EmbeddingProfile("visual", "rev", "visual", 1)})
    monkeypatch.setattr(retrieval, "indexed_entries", lambda assets: {"scan": entry})
    encoder = Mock()
    search = retrieval.RetrievalPipeline(encoder, encoder, encoder, encoder)
    monkeypatch.setattr(search, "search_routes", Mock())
    search.search("Projects in portfolio.pdf", assets=Mock(), vectors=Mock())
    assert search.search_routes.call_args.args == ("Projects in", ("visual",))
    search.search("Projects in portfolio.pdf", assets=Mock(), vectors=Mock(), mode="text")
    assert search.search_routes.call_args.args[1] == ("text",)
