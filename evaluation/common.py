"""Shared corpus identity and evidence units for the Part 5 runs."""
from dataclasses import replace
import json
import os
import re
from pathlib import Path

from multimodal_rag import RAGEngine
from multimodal_rag.core.config import Settings

from prepare import ROOT


def run_root():
    name = os.getenv("RAG_EVAL_RUN", "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", name):
        raise ValueError("Set RAG_EVAL_RUN to a fresh run name using letters, numbers, hyphens or underscores")
    return ROOT / "runs" / name


def load_run(dataset):
    if dataset not in {"mixed", "arxiv", "quality"}:
        raise ValueError(f"Unknown dataset: {dataset}")
    run = run_root()
    root = run / dataset
    query_path = Path("evaluation/mixed_queries.json") if dataset != "arxiv" else ROOT / dataset / "queries.json"
    queries = json.loads(query_path.read_text(encoding="utf-8"))
    if dataset == "quality":
        queries.extend(json.loads(Path("evaluation/quality_queries.json").read_text(encoding="utf-8")))
    namespace = f"part5_{dataset}_{run.name}"
    engine = RAGEngine(replace(Settings.load(), data_root=str(run), namespace=namespace))
    return root, queries, engine


def unit(source, evidence):
    name = Path(source.path).name
    if source.kind == ".pdf":
        page = next((location.page for location in evidence.locations if location.page is not None), None)
        if page is None:
            return None
        return f"{name}#{page}"
    return name


def hit_row(hit):
    return {
        "unit": unit(hit.source, hit.page or hit.evidence),
        "id": hit.evidence.id,
        "kind": hit.evidence.kind,
        "routes": {key: match.rank for key, match in hit.matches.items()},
        "score": hit.rerank_score,
    }


def recall(units, gold):
    return len(set(units) & set(gold)) / len(gold) if gold else None
