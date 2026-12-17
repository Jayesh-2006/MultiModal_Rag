"""Run bounded SDK research and capture real route, model and citation traces."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

from multimodal_rag import GenerationError, ResearchLimits
from multimodal_rag.research_engine.gemini import Gemini
from multimodal_rag.retrieval_engine import pipeline as retrieval_pipeline

from common import hit_row, load_run, recall, unit
from prepare import save_json

COMPOUND = {"cross", "independent", "dependent"}


def run_case(engine, case, strategy, model):
    limits = ResearchLimits(max_hops=1) if strategy == "single" else ResearchLimits()
    searches, calls = [], []
    base_generate = Gemini.generate

    def generate(client, instruction, prompt, packets, schema):
        packet_rows = {
            packet.ref: {
                "id": packet.evidence.id, "unit": unit(packet.source, packet.evidence),
                "kind": packet.evidence.kind, "text": packet.text, "image": bool(packet.image),
                "locations": [asdict(location) for location in packet.evidence.locations],
            } for packet in packets
        }
        row = {"stage": schema.__name__, "packets": packet_rows}
        calls.append(row)
        start = perf_counter()
        try:
            response = base_generate(client, instruction, prompt, packets, schema)
            row["response"] = response.model_dump(mode="json")
            return response
        except GenerationError as exc:
            row["error"] = str(exc)
            raise
        finally:
            row["seconds"] = perf_counter() - start

    rules = strategy == "rules"
    base_search = engine.search if rules else engine._retrieval.search_routes

    def search(query, *args, **kwargs):
        routes = (retrieval_pipeline._routes_for(query, kwargs["mode"]) if rules else args[0])
        row = {"query": query, "routes": routes}
        searches.append(row)
        start = perf_counter()
        try:
            hits = base_search(query, *args, **kwargs)
            row["hits"] = [hit_row(hit) for hit in hits]
            return hits
        finally:
            row["seconds"] = perf_counter() - start

    search_target = engine if rules else engine._retrieval
    search_method = "search" if rules else "search_routes"
    kwargs = {"limits": limits}
    if not rules:
        kwargs["strategy"] = "adaptive" if strategy == "adaptive" else "gemini"
    start = perf_counter()
    with patch.object(Gemini, "generate", generate), patch.object(search_target, search_method, search):
        try:
            result = engine.research(case["question"], **kwargs)
            error = None
        except GenerationError as exc:
            result = None
            error = str(exc)
    seconds = perf_counter() - start
    drafts = [call for call in calls if call["stage"] == "Draft"]
    packets = drafts[-1]["packets"] if drafts else {}
    citations = []
    for claim in result.claims if result else ():
        for citation in claim.citations:
            packet = packets.get(citation.ref)
            resolves = bool(packet and packet["id"] == citation.evidence_id)
            citations.append({
                "claim": claim.text, "ref": citation.ref, "unit": packet["unit"] if resolves else None,
                "resolves": resolves,
                "locations_match": resolves and packet["locations"] == [asdict(loc) for loc in citation.locations],
            })
    return {
        "id": case["id"], "question": case["question"], "gold": case["gold"],
        "strategy": strategy, "model": model, "seconds": seconds, "error": error,
        "searches": searches, "calls": calls, "citations": citations,
        "retrieved_recall": recall([hit["unit"] for search in searches for hit in search.get("hits", [])], case["gold"]),
        "supplied_recall": recall([packet["unit"] for packet in packets.values()], case["gold"]),
        "cited_recall": recall([citation["unit"] for citation in citations], case["gold"]),
        "result": asdict(result) if result else None,
        "answer": result.answer if result else None,
    }


def main():
    strategy = sys.argv[1]
    retry = sys.argv[2:] == ["retry"]
    if sys.argv[2:] and not retry:
        raise ValueError("Expected optional retry argument")
    if strategy not in {"rules", "gemini", "adaptive", "single"}:
        raise ValueError("Unknown research strategy")
    root, cases, engine = load_run("mixed")
    if strategy == "rules":
        import multimodal_rag
        expected = (root.parent / "rules" / "src").resolve()
        if not Path(multimodal_rag.__file__).resolve().is_relative_to(expected):
            raise ValueError("Rules baseline requires the extracted Part 4 checkpoint on PYTHONPATH")
    if strategy == "single":
        cases = [case for case in cases if case["id"] in COMPOUND]
    if engine.stats()["indexed"] != 8:
        raise ValueError("Expected eight indexed mixed sources")
    output = root / f"research_{strategy}.jsonl"
    if retry:
        failed = {row["id"] for line in output.read_text(encoding="utf-8").splitlines()
                  if (row := json.loads(line))["error"]}
        cases = [case for case in cases if case["id"] in failed]
        output = root / f"research_{strategy}_retry.jsonl"
    completed = {json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines()} if output.exists() else set()
    if not any(case["id"] not in completed for case in cases):
        return
    model = Gemini(engine._settings).model
    start = perf_counter()
    engine.search("Reserve dispatch information", mode="hybrid")
    warmup = {"all_routes_seconds": perf_counter() - start}
    if strategy == "adaptive":
        start = perf_counter()
        engine._intent.predict("Describe the unrelated reference example.",
                               ("text", "sparse", "code", "code_sparse", "visual"))
        warmup["predictor_init_seconds"] = perf_counter() - start
    suffix = "_retry" if retry else ""
    save_json(root / f"warmup_{strategy}{suffix}.json", warmup)
    for case in cases:
        if case["id"] in completed:
            continue
        result = run_case(engine, case, strategy, model)
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(strategy, case["id"], result["error"] or result["answer"], flush=True)
        sleep(7 if retry else 4)


if __name__ == "__main__":
    main()
