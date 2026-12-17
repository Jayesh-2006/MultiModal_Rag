"""Aggregate run traces. Manual grades are tied to hashes of the reviewed answers."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from prepare import ROOT, save_json

STRATEGIES = ("rules", "gemini", "adaptive", "single")


def median_or_none(values):
    return median(values) if values else None


def avg(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def summarize_strategy(rows, audit):
    returned = [row for row in rows if not row["error"]]
    references = [citation for row in rows for citation in row["citations"]]
    grades = []
    for row in returned:
        key = row["id"]
        fingerprint = sha256(row["answer"].encode()).hexdigest()[:16]
        record = audit.get(key)
        if record and record["hash"] == fingerprint:
            grades.append(record)
    complete_audit = len(grades) == len(returned)
    stats = {
        "model": rows[0]["model"] if rows else None,
        "cases": len(rows), "completed": len(returned),
        "errors": dict(Counter(row["error"] for row in rows if row["error"])),
        "correct_including_failures": sum(g["answer_correct"] for g in grades) if complete_audit else None,
        "audited": len(grades),
        "retrieval_recall": avg([row["retrieved_recall"] for row in rows]),
        "supplied_recall": avg([row["supplied_recall"] for row in rows]),
        "cited_recall": avg([row["cited_recall"] for row in rows]),
        "routes": dict(Counter(route for row in rows for hop in row["searches"] for route in hop["routes"])),
        "iterations": sum(len(row["searches"]) for row in rows),
        "initial_planning": sum(bool(row["calls"]) and row["calls"][0]["stage"] == "Plan" for row in rows),
        "total_calls": sum(len(row["calls"]) for row in rows),
        "warm_median_seconds": median_or_none([row["seconds"] for row in returned]),
        "references": len(references),
        "resolved": sum(c["resolves"] for c in references),
        "packet_location_matches": sum(c["locations_match"] for c in references),
        "manual_location_valid": sum(g["valid_locations"] for g in grades) if complete_audit else None,
        "manual_relevant_references": sum(g["relevant"] for g in grades) if complete_audit else None,
        "manual_supporting_references": sum(g["supporting"] for g in grades) if complete_audit else None,
        "fully_grounded_emitted_answers": sum(g["grounded"] for g in grades) if complete_audit else None,
        "emitted_answers": sum(bool(row["result"]["claims"]) for row in returned),
    }
    for stage in ("Plan", "Draft"):
        successful = [call["seconds"] for row in rows for call in row["calls"]
                      if call["stage"] == stage and not call.get("error")]
        stats[f"{stage.lower()}_median_seconds"] = median_or_none(successful)
    if rows and rows[0]["strategy"] == "adaptive":
        diagnostics = [row["result"]["diagnostics"] for row in returned]
        bypasses = [row for row in returned if not row["result"]["diagnostics"]["initial_planning"]]
        stats["bypassed_initial_planning"] = [row["id"] for row in bypasses]
        stats["replanned_after_bypass"] = [row["id"] for row in bypasses
                                           if row["result"]["diagnostics"]["replan_reason"]]
        stats["warm_local_median_seconds"] = median_or_none(
            [diag["local_seconds"] for diag in diagnostics if diag["local_seconds"] is not None])
    return stats


def main():
    report = {}
    research = {}
    audit_path = Path("evaluation/citation_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    for dataset in ("mixed", "arxiv"):
        root = ROOT / dataset
        index = json.loads((root / "index.json").read_text())
        retrieval = json.loads((root / "retrieval.json").read_text())
        report[dataset] = {"index": index, "retrieval": retrieval["summary"],
                           "cold_hybrid": retrieval["cold_hybrid"], "warm_gpu_peak": retrieval["warm_gpu_peak"]}
        if dataset == "mixed":
            fixed_four = [row for row in retrieval["rows"] if row["mode"] == "hybrid" and row["gold"]]
            report[dataset]["full_hybrid_four_engine_hits"] = mean(
                len({hit["unit"] for hit in row["ranking"][:4]} & set(row["gold"])) / len(row["gold"])
                for row in fixed_four
            )
        report[dataset]["query_relevant_ranks"] = {}
        for row in retrieval["rows"]:
            if row["gold"]:
                ranks = {key: row["units"].index(key) + 1 if key in row["units"] else None
                         for key in row["gold"]}
                report[dataset]["query_relevant_ranks"].setdefault(row["id"], {})[row["mode"]] = ranks
        if dataset == "arxiv":
            queries = json.loads((root / "queries.json").read_text(encoding="utf-8"))
            report[dataset]["sample"] = [{key: case[key] for key in ("id", "gold", "original_image", "sha256")}
                                        for case in queries]
    for strategy in STRATEGIES:
        path = ROOT / "mixed" / f"research_{strategy}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        primary = summarize_strategy(rows, audit.get(strategy, {}))
        retry_path = ROOT / "mixed" / f"research_{strategy}_retry.jsonl"
        by_id = {row["id"]: row for row in rows}
        if retry_path.exists():
            retries = [json.loads(line) for line in retry_path.read_text(encoding="utf-8").splitlines()]
            retry_stats = summarize_strategy(retries, audit.get(strategy, {}))
            for row in retries:
                if not row["error"]:
                    by_id[row["id"]] = row
            research[strategy] = {
                "first_pass": primary, "retry_pass": retry_stats,
                "after_retry": summarize_strategy(list(by_id.values()), audit.get(strategy, {})),
            }
        else:
            research[strategy] = {"first_pass": primary}
        research[strategy]["cases"] = [{
            "id": row["id"], "answer": row["answer"], "error": row["error"],
            "retrieved_recall": row["retrieved_recall"], "supplied_recall": row["supplied_recall"],
            "cited_recall": row["cited_recall"], "cited_units": [ref["unit"] for ref in row["citations"]],
            "routes": [hop["routes"] for hop in row["searches"]],
            "diagnostics": (row["result"] or {}).get("diagnostics"),
        } for row in by_id.values()]
    report["research"] = research
    save_json(ROOT / "summary.json", report)
    print(f"Wrote {ROOT / 'summary.json'}")


if __name__ == "__main__":
    main()
