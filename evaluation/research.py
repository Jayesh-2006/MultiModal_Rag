"""Run bounded SDK research and capture real route, model and citation traces."""
from dataclasses import asdict, replace
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

from multimodal_rag import GenerationError, ResearchLimits, RAGEngine
from multimodal_rag.core.config import Settings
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


def synthetic_live():
    """Use only newly generated inputs for this bounded live comparison."""
    from PIL import Image, ImageDraw
    from prepare import ROOT

    with TemporaryDirectory() as folder:
        root = Path(folder)
        image = Image.new("RGB", (400, 400), "white")
        ImageDraw.Draw(image).rectangle((40, 40, 360, 360), fill="blue")
        image.save(root / "marker.png")
        (root / "note.txt").write_text("The station closes at 16:30.\n")
        engine = RAGEngine(replace(Settings.load(), data_root=str(root / "store"),
                                   namespace="quality_live_" + uuid4().hex))
        result = engine.index(root)
        if result.failures or len(result.indexed) != 2:
            raise RuntimeError("Synthetic indexing failed")
        cases = [
            dict(id="mixed", question="What color is the shape in marker.png and when does note.txt say the station closes?",
                 gold=["marker.png", "note.txt"]),
            dict(id="missing", question="What is the station's phone number according to note.txt?", gold=[]),
        ]
        model = Gemini(engine._settings).model
        rows = []
        for strategy, case in [("gemini", cases[0]), ("adaptive", cases[0]), ("single", cases[0]),
                               ("gemini", cases[1])]:
            row = run_case(engine, case, strategy, model)
            rows.append(row)
            print(strategy, case["id"], row["error"] or row["answer"], row["seconds"], len(row["calls"]),
                  row["retrieved_recall"], row["supplied_recall"], row["cited_recall"], flush=True)
            if row["error"]:
                break
        (ROOT / "quality").mkdir(parents=True, exist_ok=True)
        save_json(ROOT / "quality" / "synthetic_live.json", rows)
        for source in result.indexed:
            engine.remove(source.path)
        for space in ("text", "visual"):
            engine.vectors.client.delete_collection(engine.vectors.collection(space))


def replay(namespace, label, case_id):
    """Replay recorded model decisions offline to compare evidence, not answer quality."""
    root, cases, _ = load_run("mixed")
    engine = RAGEngine(replace(Settings.load(), namespace=namespace))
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
    save_json(root / f"replay_{label}_{case_id}.json", row)
    print(label, row["seconds"], row["error"], len(row["calls"]), row["retrieved_recall"],
          row["supplied_recall"], row["cited_recall"],
          [[packet["kind"] for packet in c["packets"].values()] for c in row["calls"]])


def main():
    strategy = sys.argv[1]
    if strategy == "replay":
        replay(*sys.argv[2:])
        return
    if strategy == "synthetic":
        synthetic_live()
        return
    quality = sys.argv[2:3] == ["quality"]
    retry = sys.argv[2:] == ["retry"]
    if sys.argv[2:] and not retry and not quality:
        raise ValueError("Expected optional retry argument")
    if strategy not in {"rules", "gemini", "adaptive", "single"}:
        raise ValueError("Unknown research strategy")
    root, cases, engine = load_run("quality" if quality else "mixed")
    if quality:
        wanted = set(sys.argv[3:])
        if not wanted or wanted - {case["id"] for case in cases}:
            raise ValueError("Select explicit quality case IDs")
        cases = [case for case in cases if case["id"] in wanted]
    if strategy == "rules":
        import multimodal_rag
        expected = (root.parent / "rules" / "src").resolve()
        if not Path(multimodal_rag.__file__).resolve().is_relative_to(expected):
            raise ValueError("Rules baseline requires the extracted Part 4 checkpoint on PYTHONPATH")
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
        if case != cases[-1]:
            sleep(7 if retry else 4)


if __name__ == "__main__":
    main()
