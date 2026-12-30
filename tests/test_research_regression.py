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


@pytest.mark.parametrize("invalid", ["source", b"id", [1], [""], {"id": True}, 1])
def test_invalid_source_ids(invalid):
    from multimodal_rag.retrieval_engine.pipeline import restrict_sources

    with pytest.raises(ValueError, match="source_ids"):
        restrict_sources({}, invalid)


def test_named_code_and_cross_source_scope(monkeypatch):
    from multimodal_rag.retrieval_engine import pipeline as retrieval

    entries = {
        "code": ManifestEntry(Source("code", "Worker.java", ".java", "hash"), "v", "indexed",
                              profiles={"code": EmbeddingProfile("code", "v", "code", 1)}),
        "doc": ManifestEntry(Source("doc", "guide.md", ".md", "hash"), "v", "indexed",
                             profiles={"text": EmbeddingProfile("text", "v", "text", 1)}),
    }
    monkeypatch.setattr(retrieval, "indexed_entries", lambda assets: entries)
    encoder = Mock()
    search = retrieval.RetrievalPipeline(encoder, encoder, encoder, encoder)
    search.search_routes = Mock()
    options = dict(assets=Mock(), vectors=Mock())
    search.search("What does Worker.java return?", **options)
    assert "code" in search.search_routes.call_args.args[1]
    assert set(search.search_routes.call_args.kwargs["entries"]) == {"code"}
    query = "Compare Worker.java with the documented behavior"
    search.search(query, **options)
    assert set(search.search_routes.call_args.kwargs["entries"]) == {"code", "doc"}
    search.search(query, source_ids=["doc"], **options)
    assert set(search.search_routes.call_args.kwargs["entries"]) == {"doc"}


def test_visual_match_and_table_both_supplied(tmp_path):
    from multimodal_rag.retrieval_engine.models import RouteMatch

    source = Source("pdf", "ledger.pdf", ".pdf", "hash")
    page = Evidence("page", "pdf", "page", asset="render.png")
    (tmp_path / page.asset).write_bytes(b"render")
    table = Evidence("table", "pdf", "table", "Sable | 72")
    hit = SearchHit(table, source, page, {"visual": RouteMatch(page, 1, 1)}, 1, 1, 1, regions=(table,))
    packets = build_context([hit], Mock(path=lambda path: tmp_path / path), max_chars=100, max_images=1,
                            max_image_bytes=100, max_packets=2, required={"table", "visual"})
    assert {p.evidence.id for p in packets} == {"table", "page"}


@pytest.mark.parametrize("kind,required,accepted", [("image", "table", False), ("page", "table", False),
                                                    ("table", "document", True)])
def test_citation_kind_compatibility(kind, required, accepted):
    from multimodal_rag.research_engine.context import Packet
    from multimodal_rag.research_engine.generation import resolve_claims

    source = Source("s", "file.pdf", ".pdf", "hash")
    item = Evidence("item", "s", kind)
    packet = Packet("E1", source, item, "values" if kind == "table" else "", b"image")
    draft = Draft(sufficient=True, missing="", follow_up=None, claims=[{"text": "Value", "citations": ["E1"]}])
    plan = Plan(requirements=[Requirement(query="value", kind=required, routes=["visual"])])
    assert bool(resolve_claims(draft, [packet], plan)) == accepted


def test_only_retained_pdf_page_regions_are_expanded():
    from multimodal_rag.core.models import Embedding, stable_id
    from multimodal_rag.retrieval_engine.pipeline import RetrievalPipeline

    source = Source("pdf", "report.pdf", ".pdf", "hash")
    profile = EmbeddingProfile("visual", "v", "visual", 1)
    records, pages, points = {}, {}, []
    for number in (1, 2, 3):
        key = stable_id(source.id, f"page:{number}")
        region = f"region{number}"
        records[key] = Evidence(key, source.id, "page", locations=[SourceLocation(page=number)])
        records[region] = Evidence(region, source.id, "text", "needle", [SourceLocation(page=number)])
        pages[key] = [region]
        points.append(Mock(id=key, payload={"source_id": source.id}, score=1.0))
    entry = ManifestEntry(source, "v", "indexed", {key: key for key in records}, {"visual": profile}, pages=pages)
    assets, vectors, encoder = Mock(), Mock(), Mock()
    assets.read_evidence.side_effect = records.__getitem__
    vectors.query_batch.return_value = [points[:2]]
    encoder.query.return_value = Embedding(profile, [[1.0]])
    search = RetrievalPipeline(encoder, encoder, encoder, encoder)
    hits = search.search_routes("needle", ("visual",), entries={source.id: entry}, assets=assets,
                                vectors=vectors, rerank=False, limit=1)
    assert hits[0].evidence.id == "region1"
    assert {call.args[0] for call in assets.read_evidence.call_args_list} == {
        points[0].id, points[1].id, "region1",
    }
