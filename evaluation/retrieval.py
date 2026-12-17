"""Index fixed corpora and benchmark retrieval independently of generation."""
from collections import Counter
from dataclasses import asdict
from math import log2
from statistics import mean, median
import sys
from time import perf_counter

import torch

from common import hit_row, load_run, recall
from prepare import save_json
from multimodal_rag.retrieval_engine.pipeline import available_routes, indexed_entries

ARXIV_MODES = {
    "bm25": ("sparse",), "dense-text": ("text",), "visual": ("visual",),
    "text-only": ("text", "sparse"), "hybrid": ("text", "sparse", "visual"),
}
MIXED_MODES = ARXIV_MODES | {
    "dense-code": ("code",), "code-bm25": ("code_sparse",),
    "code-only": ("code", "code_sparse"),
    "no-visual": ("text", "sparse", "code", "code_sparse"),
    "hybrid": ("text", "sparse", "visual", "code", "code_sparse"),
}


def gpu_peak():
    return {
        "allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def index(dataset, root, engine):
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = engine.index(root / "corpus", ocr=dataset == "arxiv")
    seconds = perf_counter() - start
    entries = indexed_entries(engine.assets)
    evidence_kinds = Counter()
    for entry in entries.values():
        for relative in entry.evidence.values():
            evidence_kinds[engine.assets.read_evidence(relative).kind] += 1
    points = {}
    for space in ("text", "code", "visual"):
        collection = engine.vectors.collection(space)
        if engine.vectors.client.collection_exists(collection):
            points[collection] = engine.vectors.client.count(collection, exact=True).count
    report = {
        "seconds": seconds, "new": len(result.indexed), "skipped": len(result.skipped),
        "failures": result.failures, "stats": engine.stats(), "evidence_kinds": evidence_kinds,
        "points": points, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "gpu_peak": gpu_peak(),
        "filesystem_bytes": sum(path.stat().st_size for path in engine.assets.root.rglob("*") if path.is_file()),
        "profiles": {key: asdict(profile) for entry in entries.values() for key, profile in entry.profiles.items()},
    }
    output = root / ("index.json" if result.indexed or not (root / "index.json").exists() else "index_rerun.json")
    save_json(output, report)
    print(report, flush=True)
    if result.failures:
        raise SystemExit("Indexing errors recorded in index report")


def metrics(rows):
    eligible = [row for row in rows if row["gold"]]
    if not eligible:
        return {}
    result = {f"recall@{k}": mean(recall(row["units"][:k], row["gold"]) for row in eligible)
              for k in (1, 4, 5, 10)}
    result["mrr@10"] = mean(next((1 / n for n, key in enumerate(row["units"][:10], 1)
                                 if key in row["gold"]), 0) for row in eligible)
    result["ndcg@10"] = mean(
        sum(1 / log2(n + 1) for n, key in enumerate(row["units"][:10], 1) if key in row["gold"])
        / sum(1 / log2(n + 1) for n in range(1, min(len(row["gold"]), 10) + 1))
        for row in eligible
    )
    return result


def evaluate(dataset, root, queries, engine):
    modes = ARXIV_MODES if dataset == "arxiv" else MIXED_MODES
    available = available_routes(indexed_entries(engine.assets))
    required = {route for routes in modes.values() for route in routes}
    if required - set(available):
        raise ValueError(f"Index lacks required retrieval routes: {required - set(available)}")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    engine.search("Reserve dispatch information", mode="hybrid", limit=10)
    cold = {"seconds": perf_counter() - start, "gpu_peak": gpu_peak()}
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for index, case in enumerate(queries, 1):
        for name, routes in modes.items():
            start = perf_counter()
            try:
                if name == "hybrid":
                    hits = engine.search(case["question"], mode="hybrid", limit=30, candidate_limit=30)
                else:
                    hits = engine._retrieval.search_routes(
                        case["question"], routes, entries=indexed_entries(engine.assets),
                        assets=engine.assets, vectors=engine.vectors, rerank=len(routes) > 1,
                        limit=30, candidate_limit=30,
                    )
                ranking = [hit_row(hit) for hit in hits]
                units = list(dict.fromkeys(hit["unit"] for hit in ranking if hit["unit"]))[:10]
                error = None
            except (RuntimeError, ValueError, OSError) as exc:
                ranking, units, error = [], [], f"{type(exc).__name__}: {exc}"
            rows.append({"id": case["id"], "group": case["group"], "mode": name,
                         "gold": case["gold"], "units": units, "ranking": ranking,
                         "seconds": perf_counter() - start, "error": error})
        if index % 6 == 0 or index == len(queries):
            print(f"{dataset}: {index}/{len(queries)} retrieval queries complete", flush=True)
    summary = {}
    for name in modes:
        group = [row for row in rows if row["mode"] == name]
        timings = [row["seconds"] for row in group if not row["error"]]
        summary[name] = metrics(group) | {
            "queries": len(group), "scored": sum(bool(row["gold"]) for row in group),
            "errors": len(group) - len(timings), "median_ms": median(timings) * 1000 if timings else None,
        }
    result = {"cold_hybrid": cold, "warm_gpu_peak": gpu_peak(), "summary": summary, "rows": rows}
    save_json(root / "retrieval.json", result)
    print(summary, flush=True)


if __name__ == "__main__":
    action, dataset = sys.argv[1:]
    root, queries, engine = load_run(dataset)
    if action == "index":
        index(dataset, root, engine)
    elif action == "retrieve":
        evaluate(dataset, root, queries, engine)
    else:
        raise SystemExit("Expected index or retrieve")
