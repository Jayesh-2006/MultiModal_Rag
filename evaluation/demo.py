"""Show independent retrieval and cited cross-modal research on the original corpus."""
import json
from pathlib import Path

from multimodal_rag import RAGEngine, ResearchLimits
from prepare import ROOT, prepare_mixed

prepare_mixed()
root = ROOT / "mixed"
cases = json.loads(Path("evaluation/mixed_queries.json").read_text(encoding="utf-8"))
engine = RAGEngine().with_namespace("part5_demo")
index_result = engine.index(root / "corpus")
if index_result.failures:
    raise RuntimeError(index_result.failures)

for query, mode in [
    ("At what queue depth does the implementation first request a reserve?", "code"),
    ("Which relay is targeted by the purple arrow?", "visual"),
    ("Field Capacity Ledger relay capacity", "text"),
]:
    print(f"\n{query}")
    for hit in engine.search(query, mode=mode, limit=2):
        print(Path(hit.source.path).name, hit.evidence.kind, tuple(hit.matches))

question = next(case["question"] for case in cases if case["id"] == "cross")
result = engine.research(question, limits=ResearchLimits())
print(f"\n{question}\n{result.answer}")
if result.abstained:
    print(result.reason)
for claim in result.claims:
    for citation in claim.citations:
        print(citation.ref, Path(citation.source.path).name, citation.kind, citation.locations)
