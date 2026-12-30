"""Index fixed corpora and benchmark retrieval independently of generation."""
from collections import Counter
from dataclasses import asdict, replace
import resource
from math import log2
from statistics import mean, median
import sys
from time import perf_counter

import torch

from common import hit_row, load_run, recall, unit
from prepare import save_json
from multimodal_rag.retrieval_engine.pipeline import available_routes, indexed_entries, routes_for
from multimodal_rag.research_engine.context import build_context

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


def index(dataset, root, engine, *, label=None):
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
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "sources_per_second": len(result.indexed) / seconds,
        "filesystem_bytes": sum(path.stat().st_size for path in engine.assets.root.rglob("*") if path.is_file()),
        "profiles": {key: asdict(profile) for entry in entries.values() for key, profile in entry.profiles.items()},
    }
    output = root / (f"index_{label}.json" if label else
                     "index.json" if result.indexed or not (root / "index.json").exists() else "index_rerun.json")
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


def rerank_text(root, queries, engine):
    """CPU-only experiment. Do not score pixels or replace visual positions."""
    from huggingface_hub import snapshot_download
    from sentence_transformers import CrossEncoder

    checkpoint = snapshot_download("cross-encoder/ms-marco-MiniLM-L2-v2",
                                   revision="1b5cd67b15209f24824c50370e0397743aa9b787",
                                   allow_patterns=["*.json", "*.txt", "model.safetensors"])
    model = CrossEncoder(checkpoint, device="cpu", max_length=512)
    rows = []
    for case in queries:
        hits = engine.search(case["question"], mode="hybrid", limit=10)
        slots = [i for i, hit in enumerate(hits) if hit.evidence.kind in {"text", "code"}
                 and not hit.page and "visual" not in hit.matches]
        pairs = [(case["question"], hits[i].evidence.content) for i in slots]
        start = perf_counter()
        scores = model.predict(pairs, show_progress_bar=False) if pairs else []
        elapsed = perf_counter() - start
        reordered = list(hits)
        for slot, index in zip(slots, sorted(range(len(slots)), key=lambda i: -scores[i])):
            reordered[slot] = hits[slots[index]]
        for mode, ranking in (("hybrid", hits), ("cross_encoder", reordered)):
            units = list(dict.fromkeys(unit(h.source, h.page or h.evidence) for h in ranking))
            rows.append(dict(id=case["id"], gold=case["gold"], mode=mode, units=units,
                             extra_seconds=elapsed if mode == "cross_encoder" else 0))
    report = {mode: metrics([r for r in rows if r["mode"] == mode]) for mode in ("hybrid", "cross_encoder")}
    report.update(median_extra_ms=median(r["extra_seconds"] for r in rows if r["mode"] == "cross_encoder") * 1000,
                  checkpoint=checkpoint, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  gpu_peak=gpu_peak())
    save_json(root / "reranker.json", dict(summary=report, rows=rows))
    print(report, flush=True)


def compare(root, queries, engine, label):
    """Compare shallow retrieval and context coverage using the same candidates."""
    rows = []
    engine.search("reserve dispatch information", mode="hybrid")
    for case in queries:
        for mode in ("auto", "hybrid"):
            started = perf_counter()
            hits = engine.search(case["question"], mode=mode, limit=30)
            elapsed = perf_counter() - started
            variants = {mode: hits}
            if mode == "hybrid":
                variants["plain_rrf"] = sorted(
                    hits, key=lambda hit: (-hit.fusion_score, hit.evidence.id),
                )
                # Test one reserved slot per explicitly requested modality, without changing SDK ranking.
                requested = routes_for(case["question"], "auto")
                reserved = []
                for route in ("visual", "code"):
                    if route in requested:
                        candidate = next((h for h in hits if route in h.matches), None)
                        if candidate and candidate not in reserved:
                            reserved.append(candidate)
                variants["reserved"] = reserved + [h for h in hits if h not in reserved]
            for variant, ranked in variants.items():
                units = list(dict.fromkeys(unit(h.source, h.page or h.evidence) for h in ranked))
                packets = build_context(ranked[:4], engine.assets, max_chars=12000, max_images=4,
                                        max_image_bytes=8000000, max_packets=12)
                supplied = [unit(p.source, p.evidence) for p in packets]
                rows.append(dict(id=case["id"], mode=variant, gold=case["gold"], units=units,
                                 hits=[hit_row(h) for h in ranked[:4]],
                                 supplied=supplied, supplied_kinds=[p.evidence.kind for p in packets],
                                 supplied_recall=recall(supplied, case["gold"]),
                                 seconds=elapsed if variant == mode else None))
    summary = {}
    for mode in ("auto", "hybrid", "plain_rrf", "reserved"):
        group = [r for r in rows if r["mode"] == mode and r["gold"]]
        timings = [r["seconds"] for r in group if r["seconds"] is not None]
        summary[mode] = metrics(group) | {
            "supplied_recall": mean(r["supplied_recall"] for r in group),
            "median_ms": median(timings) * 1000 if timings else None,
        }
    report = dict(namespace=engine._settings.namespace, summary=summary, rows=rows, gpu_peak=gpu_peak(),
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    save_json(root / f"comparison_{label}.json", report)
    print(summary, report["gpu_peak"], report["peak_rss_mib"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "compare" and len(sys.argv) == 4:
        _, _, namespace, label = sys.argv
        root, queries, engine = load_run("mixed")
        engine = type(engine)(replace(engine._settings, data_root="data", namespace=namespace))
        if not engine.stats()["indexed"]:
            index("mixed", root, engine, label=label)
        compare(root, queries, engine, label)
        sys.exit(0)
    action, dataset = sys.argv[1:]
    root, queries, engine = load_run(dataset)
    if action == "rerank":
        rerank_text(root, queries, engine)
    elif action == "compare":
        compare(root, queries, engine, "current")
    elif action == "index":
        index(dataset, root, engine)
    elif action == "retrieve":
        evaluate(dataset, root, queries, engine)
    else:
        raise SystemExit("Expected index or retrieve")
