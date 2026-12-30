# Multimodal RAG

Multimodal RAG is a Python SDK for searching PDFs, Markdown, plain text, source code, and images from a single corpus. It combines semantic, keyword, and visual retrieval and can use Gemini to answer questions with citations to PDF pages and regions, source lines, or images.

[Quickstart](#quickstart) · [Streamlit demo](#streamlit-demo) · [SDK reference](#sdk-reference) · [Evaluation](#evaluation)

## Quickstart

Use Docker Desktop with its WSL 2 backend and an NVIDIA GPU available to Docker. Run these commands in PowerShell from the repository root. The app container includes Python and PyTorch, and downloads missing model files on first use.

```powershell
docker compose build app
docker compose up -d qdrant
docker compose run --rm app python evaluation/prepare.py
```

The last command creates an eight-file sample with a capacity ledger, a wiring diagram, and the Python code that sets a queue threshold. Run the example below to index the sample and search the code without an API key.

```powershell
@"
from multimodal_rag import RAGEngine

engine = RAGEngine().with_namespace("quickstart")
index = engine.index("data/part5/mixed/corpus")
if index.failures:
    raise RuntimeError(index.failures)

for hit in engine.search("When does the implementation request a reserve?", mode="code", limit=3):
    print(hit.source.path, hit.evidence.locations)
    print(hit.evidence.content)
"@ | docker compose run --rm -T app python -
```

To index your own files, place them under `data/corpus/` and pass that directory to `engine.index()`. Use `ocr=True` for scanned PDFs.

### Ask a question with citations

Add `GEMINI_API_KEY=your_key` to the root `.env` file or set the variable in your shell. The example reuses the quickstart index and sends the question and selected excerpts or images to Gemini.

```powershell
@"
from multimodal_rag import RAGEngine

engine = RAGEngine().with_namespace("quickstart")
result = engine.research(
    "Which relay does the purple arrow point to, and what is its published crate capacity?"
)
print(result.answer)
if result.abstained:
    print(result.reason)

for claim in result.claims:
    for citation in claim.citations:
        print(citation.ref, citation.source.path, citation.locations)
"@ | docker compose run --rm -T app python -
```

If the engine cannot support an answer with indexed evidence, it returns an abstention with a reason. Use `GEMINI_MODEL` to override the model configured in [config.toml](config.toml).

## Streamlit demo

```powershell
docker compose -f compose.yaml -f compose.ui.yaml up --build -d app
```

Open [localhost:8501](http://localhost:8501), create or select a knowledge base, and upload your files. To use the quickstart sample, upload the files from `data/part5/mixed/corpus/`. Try **Visual** search with “What is the leftmost relay in the Juniper wiring sheet?”

The demo uses the SDK directly. It supports separate knowledge bases, source filters, evidence previews, and links from research citations to the supporting passage, code excerpt, or image.

![Streamlit visual search returning the Juniper wiring diagram](ui/screenshots/visual-search.png)

## SDK reference

| Method | What it does |
| --- | --- |
| `index(path, *, ignore=(), ocr=False)` | Index a file or directory tree and skip unchanged sources. |
| `sync(path, *, ignore=(), ocr=False)` | Index a directory and remove missing sources within its scope. |
| `search(query, *, mode="auto", limit=10)` | Return ranked evidence, source locations, and per-route scores. |
| `research(question, *, strategy="gemini", limits=ResearchLimits())` | Return cited Markdown claims or an abstention, with a retrieval trace. |
| `inspect(path)` and `stats()` | Read a source's indexed evidence or get counts for the active index. |
| `check_integrity(*, repair=False)` | Report source problems by ID. With repair enabled, rebuild damaged sources from available originals and resume interrupted cleanup. |
| `remove(path)` | Remove a source from the index while preserving its original file. |
| `with_namespace(name)` | Open a separate index and reuse the loaded encoders. |

An update writes a new generation of artifacts and vectors, checks it, then publishes the manifest entry. Search uses the committed generation. An interrupted update can be retried with `index()` or repaired with `check_integrity(repair=True)`. An unchanged file is skipped only after its stored evidence, artifacts and vectors pass inspection. A namespace allows concurrent readers or one writer.

Both `search()` and `research()` accept `source_ids` to restrict retrieval to selected sources. The SDK defaults to Gemini planning. Pass `strategy="adaptive"` to let a local intent predictor route high-confidence direct questions and defer uncertain requests to Gemini planning. `ResearchLimits` controls retrieval hops, model calls, and evidence size.

| Search mode | Retrieval |
| --- | --- |
| `auto` | Dense document search and BM25, with code and visual routes added when indicated by the query. A named visual-only source uses visual retrieval. |
| `hybrid` | All available routes, fused and reranked. |
| `text` | Semantic document search using BGE. |
| `sparse` | BM25 keyword search over documents and code. |
| `code` | Semantic code search using CodeRankEmbed. |
| `visual` | Text-to-image search over PDF page renders and standalone images using ColSmol. |

## Architecture

```mermaid
flowchart LR
    F["PDFs, text, code, images"] --> I["Parse and embed"]
    I --> V["Qdrant vectors"]
    I --> A["Evidence and assets"]
    V --> S["Retrieve and rank"]
    A --> S
    S --> H["Ranked search hits"]
    G["LangGraph research"] --> S
    S --> G
    G --> M["Gemini via LangChain"]
    M --> G
    G --> C["Cited answer or abstention"]
```

Docling extracts PDF text, tables, figures, and page renders. CocoIndex splits source code. Qdrant stores dense, BM25, and visual vectors, while the filesystem holds evidence records and assets such as page renders and table crops. Visual retrieval searches its own index with MaxSim scoring, so it can surface a page even when the extracted text omits the relevant detail.

Indexing validates each collection and its embedding profiles once per indexing run. It writes up to 16 text or code points together, with dense and BM25 vectors on each point. Visual inference and writes use one image or page at a time. Search batches dense and sparse requests within each collection. Exact visual MaxSim runs separately. The SDK groups PDF matches by page and applies reciprocal rank fusion to the independent route rankings.

Research uses a synchronous LangGraph state machine. It scopes sources, plans requirements, selects a search, retrieves evidence, packs context, generates an answer and validates citations. A missing fact can trigger a follow-up. An unsuccessful local route can reopen planning within the remaining budget. The graph ends with cited claims or an abstention. LangChain sends ordered evidence headers and images to Gemini using native JSON schemas. Pydantic validates the response strictly.

Text and code retain parser boundaries wherever the embedding tokenizer fits. Oversized regions split at token-aware character offsets with source locations preserved. PDF hits retain candidate regions and their route scores for research. Context packing gives requested evidence kinds priority under tight budgets and can supply a table alongside the selected prose. Citation validation checks the supplied packet and its evidence type. Semantic support requires reviewing the cited content.

## Evaluation

| Sample | Finding |
| --- | --- |
| 24 public ViDoRe ArxivQA figure queries | Visual search found the labeled figure at rank 1 for 22 of 24 queries. Text hybrid found 15 of 24. |
| 9 answerable questions on the original mixed corpus | Full hybrid recovered every labeled page or file within the top five distinct results, for a Recall@5 of 1.00. |

The evaluation compares retrieval rankings, supplied evidence and citations. The PDF incident illustrates why a matching page can still omit the relevant table from the answer context. [Evaluation report](evaluation/REPORT.md) · [Protocol](evaluation/PROTOCOL.md) · [Compact results](evaluation/RESULTS.json) · [PDF incident](evaluation/RESEARCH_FAILURE.md)

### Reproduce the evaluation

<details>
<summary>Benchmark and demo commands</summary>

Run from the repository root after building the app image. The public figure sample downloads from Hugging Face. The research and demo commands require `GEMINI_API_KEY`.

```powershell
docker compose up -d qdrant
docker compose run --rm app python evaluation/prepare.py
docker compose run --rm app python evaluation/prepare.py public
docker compose run --rm app python evaluation/retrieval.py index mixed
docker compose run --rm app python evaluation/retrieval.py index arxiv
docker compose run --rm app python evaluation/retrieval.py retrieve mixed
docker compose run --rm app python evaluation/retrieval.py retrieve arxiv

docker compose run --rm app python evaluation/research.py gemini
docker compose run --rm app python evaluation/research.py adaptive
docker compose run --rm app python evaluation/research.py single

New-Item -ItemType Directory -Force data/part5/rules | Out-Null
git archive --output=data/part5/rules.tar 15d0fd7 src
tar -xf data/part5/rules.tar -C data/part5/rules
docker compose run --rm -e PYTHONPATH=/workspace/data/part5/rules/src app python evaluation/research.py rules

docker compose run --rm app python evaluation/summarize.py
docker compose run --rm app python evaluation/demo.py
```

</details>

## Development

Run the existing tests in the SDK container. The [component examples](examples/) show how to use the parsers, encoders, and storage directly.

```powershell
docker compose run --rm app python -m pytest -q
```
