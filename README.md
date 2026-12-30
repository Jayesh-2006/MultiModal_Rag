# Multimodal RAG

Multimodal RAG is a Python SDK for searching PDFs, Markdown, plain text, source code, and images from a single corpus. It combines semantic, keyword, and visual retrieval and can use Gemini to answer questions with citations to PDF pages and regions, source lines, or images.

[Quickstart](#quickstart) · [Streamlit demo](#streamlit-demo) · [SDK reference](#sdk-reference) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Development](#development)

## Quickstart

Use Docker Desktop with its WSL 2 backend and an NVIDIA GPU available to Docker. Run these commands in PowerShell from the repository root. The app container includes Python and PyTorch, and downloads missing model files on first use.

```powershell
docker compose build app
docker compose up -d qdrant
docker compose run --rm app python evaluation/prepare.py
```

The last command writes an eight-file sample to `data/part5/mixed/corpus/` with a capacity ledger, a wiring diagram, and the Python code that sets a queue threshold. Run the example below to index the sample and search the code without an API key.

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

To index your own files, place them under `data/corpus/` and use a separate namespace. For example, call `RAGEngine().with_namespace("personal").index("data/corpus")`. Use `ocr=True` to extract text from scanned PDFs. Visual search can also retrieve scanned pages from their images.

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

for hop in result.hops:
    print(hop.query, hop.routes)
    print("Retrieved", len(hop.retrieved_ids), "Selected", len(hop.selected_ids),
          "Packed", len(hop.evidence_ids))

for claim in result.claims:
    for citation in claim.citations:
        print(citation.ref, citation.source.path, citation.locations)
"@ | docker compose run --rm -T app python -
```

If the engine cannot support an answer with indexed evidence, it returns an abstention with a reason. Provider failures and invalid answer responses raise `GenerationError`. Use `GEMINI_MODEL` to override the model configured in [config.toml](config.toml).

## Streamlit demo

```powershell
docker compose -f compose.yaml -f compose.ui.yaml up --build -d app
```

Open [localhost:8501](http://localhost:8501), create or select a knowledge base, and upload your files. To use the quickstart sample, upload the files from `data/part5/mixed/corpus/`. Try **Visual** search with “What is the leftmost relay in the Juniper wiring sheet?”

The Streamlit app keeps its knowledge bases under `data/part55/`. Upload files to the selected base even if you already indexed them in the SDK quickstart. **Focus on sources** limits both Search and Research to the selected files. Leave it empty to search the entire base.

Select a numbered citation to jump to its evidence preview. The sources section lists each document once and groups cited PDF regions and images by page. **Additional evidence from retrieval** shows uncited context. Expand **Execution trace** to inspect routes, evidence selection, budget exclusions, calls and latency.

To remove the built-in **Demo corpus**, select it and open **Manage knowledge bases**. Confirm deletion and choose **Delete knowledge base**. This permanently removes its managed uploads, index and Qdrant collections. The app switches to another knowledge base or lets you create one.

![Streamlit visual search returning the Juniper wiring diagram](ui/screenshots/visual-search.png)

## SDK reference

| Method | What it does |
| --- | --- |
| `index(path, *, ignore=(), ocr=False)` | Index a file or directory tree and skip unchanged sources. |
| `sync(path, *, ignore=(), ocr=False)` | Index a directory and remove missing sources within its scope. |
| `search(query, *, mode="auto", limit=10, candidate_limit=30, source_ids=None)` | Return ranked evidence, source locations, and per-route scores. |
| `research(question, *, limits=ResearchLimits(), source_ids=None)` | Return cited Markdown claims or an abstention, with a retrieval trace. |
| `inspect(path)` and `stats()` | Read a source's indexed evidence or get counts for the active index. |
| `check_integrity()` | Report source problems by ID. Reindex affected files with `index()`. |
| `remove(path)` | Remove a source from the index while preserving its original file. |
| `with_namespace(name)` | Open a separate index and reuse the loaded encoders. |

Indexing compares file hashes and parser settings. Unchanged sources get lightweight file existence and point count checks. Use `check_integrity()` for a read-only audit of evidence, artifact hashes, point payloads and vector availability.

The SDK prepares chunks before marking a source `pending`. A preparation failure leaves the earlier index searchable. Once storage mutation begins, a failed update hides that source until you fix the error and retry `index(path)`. If an unchanged source passes the lightweight checks but fails the audit, use `remove(path)` followed by `index(path)` with the original parser settings. For a missing original, use `remove(path)` or synchronize its parent directory.

Use one filesystem root per Qdrant endpoint and namespace. The file lock coordinates readers and writers within that root. Different roots with the same namespace share Qdrant collections without sharing a lock. Use a fresh namespace for incompatible model profiles, generation-based indexes or damaged legacy layouts. For example, run `engine.with_namespace("rebuilt").index(original_directory)` with an unused name. Rebuilding leaves existing storage in place.

Both `search()` and `research()` accept `source_ids` as a collection of nonempty strings. Explicit source selection bounds every search. Exact filenames can narrow direct lookups. For comparisons, select the relevant sources explicitly when the question is ambiguous.

Research uses Gemini planning and reserves a call for the answer. With `ResearchLimits(max_calls=1)`, the original question goes directly to automatic search and the single call generates the answer. The defaults allow three retrieval hops, four model calls and four hits per hop. Each context can contain up to 12 packets, 12,000 text characters, four images and 8,000,000 image bytes.

Each hop records candidate evidence IDs in `retrieved_ids`, repeated IDs in `duplicate_ids`, chosen representations in `selected_ids` and packed records in `evidence_ids`. A follow-up can replace earlier packets. The final trace attributes each packed record to the first hop that retrieved it. SDK citations such as `[E1]` refer to individual packets. Streamlit numbers its display groups separately.

`Settings` is available from `multimodal_rag`. The SDK reads `config.toml` from the working directory when present and otherwise uses defaults. The storage lock requires Linux or WSL.

| Search mode | Retrieval |
| --- | --- |
| `auto` | Dense document search and BM25, with code and visual routes added when indicated by the query. Named code and visual sources use their available routes. |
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

Docling extracts PDF text, tables, figures, and page renders. CocoIndex splits source code. Qdrant stores dense, BM25, and visual vectors with source IDs, embedding profiles and evidence fingerprints. The filesystem holds evidence records and assets such as page renders and table crops. Visual retrieval searches its own index with MaxSim scoring, so it can surface a page even when the extracted text omits the relevant detail.

Indexing validates each collection and its embedding profiles once per indexing run. It writes up to 16 text or code points together, with dense and BM25 vectors on each point. Visual inference and writes use one image or page at a time. Search batches dense and sparse requests within each collection. Exact visual MaxSim runs separately. The SDK groups PDF matches by page and applies reciprocal rank fusion to the independent route rankings.

Research uses a synchronous LangGraph state machine. It scopes sources, plans requirements, executes the planned searches, packs context, generates an answer and validates citations. A missing fact can trigger a follow-up when there is room for another search and answer. The graph ends with cited claims or an abstention. LangChain sends ordered evidence headers and images to Gemini using native JSON schemas. Pydantic validates the response strictly.

Text and code retain parser boundaries wherever the embedding tokenizer fits. Oversized regions split at token-aware character offsets with source locations preserved. Research considers all planned searches together and groups PDF evidence by source and page before packing. It favors extracted text for prose and can use a page image for a passage with a substantial figure or a visual match. Distinct matched passages and structured tables can stay separate. Under tight budgets, required evidence kinds and results from different searches receive priority. Citation validation checks the supplied packet and its evidence type. Semantic support requires reviewing the cited content.

## Evaluation

The optional [evaluation guide](evaluation/PROTOCOL.md) covers retrieval metrics, citation review and offline replay. Each run uses a fresh `RAG_EVAL_RUN` name and a separate index for each dataset. The [evaluation report](evaluation/REPORT.md) and [PDF citation incident report](evaluation/RESEARCH_FAILURE.md) document earlier experiments and fixes.

## Development

The SDK, development and Streamlit images share a dependency stage. Docker caches pip downloads and installs dependencies before copying application source. Build the development target for pytest and run the deterministic suite with a local Qdrant service. The [component examples](examples/) show how to use the parsers, encoders, and storage directly.

```powershell
docker build --target development -t multimodal-rag-dev .
docker compose up -d qdrant
docker run --rm --network multimodal_rag_default -e HF_HUB_OFFLINE=1 -v "${PWD}:/workspace" multimodal-rag-dev python -m pytest -q
```
