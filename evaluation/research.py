"""Run bounded SDK research and capture real route, model and citation traces."""
from dataclasses import asdict
import json
import sys
from time import perf_counter, sleep
from unittest.mock import patch

from multimodal_rag import GenerationError, ResearchLimits
from multimodal_rag.research_engine.gemini import Gemini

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

    base_search = engine._retrieval.search_routes

    def search(query, routes, **kwargs):
        row = {"query": query, "routes": routes}
        searches.append(row)
        start = perf_counter()
        try:
            hits = base_search(query, routes, **kwargs)
            row["hits"] = [hit_row(hit) for hit in hits]
            return hits
        finally:
            row["seconds"] = perf_counter() - start

    start = perf_counter()
    with patch.object(Gemini, "generate", generate), patch.object(engine._retrieval, "search_routes", search):
        try:
            result = engine.research(case["question"], limits=limits)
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


def replay(dataset, case_id):
    """Replay recorded model decisions offline to compare evidence, not answer quality."""
    root, cases, engine = load_run(dataset)
    case = next(case for case in cases if case["id"] == case_id)
    with (root / "research_gemini.jsonl").open(encoding="utf-8") as stream:
        trace = next(row for line in stream if (row := json.loads(line))["id"] == case_id)
    responses = iter(trace["calls"])

    def fixed(client, instruction, prompt, packets, schema):
        call = next(responses, None)
        if not call or call["stage"] != schema.__name__ or "response" not in call:
            raise GenerationError("Recorded responses exhausted or incompatible")
        return schema.model_validate(call["response"])

    with patch.object(Gemini, "generate", fixed):
        row = run_case(engine, case, "gemini", "offline-replay")
    save_json(root / f"replay_{case_id}.json", row, exclusive=True)
    print(case_id, row["seconds"], row["error"], len(row["calls"]), row["retrieved_recall"],
          row["supplied_recall"], row["cited_recall"],
          [[packet["kind"] for packet in c["packets"].values()] for c in row["calls"]])


def main():
    strategy = sys.argv[1]
    if strategy == "replay":
        replay(*sys.argv[2:])
        return
    quality = sys.argv[2:3] == ["quality"]
    retry = sys.argv[2:] == ["retry"]
    if sys.argv[2:] and not retry and not quality:
        raise ValueError("Expected optional retry argument")
    if strategy not in {"gemini", "single"}:
        raise ValueError("Unknown research strategy")
    root, cases, engine = load_run("quality" if quality else "mixed")
    if quality:
        wanted = set(sys.argv[3:])
        if not wanted or wanted - {case["id"] for case in cases}:
            raise ValueError("Select explicit quality case IDs")
        cases = [case for case in cases if case["id"] in wanted]
    if strategy == "single":
        cases = [case for case in cases if case["id"] in COMPOUND]
    if engine.stats()["indexed"] != (10 if quality else 8):
        raise ValueError("Unexpected number of indexed sources")
    output = root / f"research_{strategy}.jsonl"
    if retry:
        failed = {row["id"] for line in output.read_text(encoding="utf-8").splitlines()
                  if (row := json.loads(line))["error"]}
        cases = [case for case in cases if case["id"] in failed]
        output = root / f"research_{strategy}_retry.jsonl"
    if output.exists():
        raise FileExistsError(f"Results already exist at {output}. Use a fresh RAG_EVAL_RUN.")
    if not cases:
        return
    model = Gemini(engine._settings).model
    start = perf_counter()
    engine.search("Reserve dispatch information", mode="hybrid")
    warmup = {"all_routes_seconds": perf_counter() - start}
    suffix = "_retry" if retry else ""
    save_json(root / f"warmup_{strategy}{suffix}.json", warmup, exclusive=True)
    output.touch(exist_ok=False)
    for case in cases:
        result = run_case(engine, case, strategy, model)
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(strategy, case["id"], result["error"] or result["answer"], flush=True)
        if case != cases[-1]:
            sleep(7 if retry else 4)


if __name__ == "__main__":
    main()
