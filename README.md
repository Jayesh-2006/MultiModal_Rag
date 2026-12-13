# Multimodal Research & Retrieval Engine

This Python SDK indexes documents, code and images, retrieves ranked evidence and generates cited answers with Gemini. Part 4.2 adds opt-in local routing for research. Evaluation and presentation remain in Part 5.

## 1. Purpose

The engine retrieves evidence from PDFs, text, tables, figures, charts, diagrams, standalone images, Markdown and source code. It can combine evidence across documents and modalities, perform bounded multi-hop retrieval and return citations that resolve to stored page regions or source lines when available.

Unlike ordinary text RAG, the engine preserves visual information as well as parsed text. Unlike ARI 3.0, code is one modality rather than the entire product. Unlike a chatbot, retrieval and source-grounded research are first-class capabilities. The project is intended to demonstrate practical information retrieval, multimodal ML and modular engineering with a reproducible demo and eventual evaluation.

Example future workflow: index a research paper, implementation repository, architecture diagram and benchmark report; ask how the paper's algorithm is implemented and which published benchmark supports its performance claims. Retrieve explanatory text, code functions, tables and charts; combine evidence with a multimodal generator; cite each supporting source. Other corpora may contain manuals, reports or educational material. No domain-specific assumptions in the core.

## 2. Overall architecture and parts

```text
Files: PDFs / Markdown / TXT / code / images
                 |
     Independent parsing components              Part 1
                 |
       Shared evidence + assets
                 |
   Text / code / sparse / visual encoders         Part 1
                 |
      Qdrant + filesystem primitives             Part 1
                 |
  Discovery / orchestration / sync / SDK         Part 2
                 |
  Search modes or adaptive research planning    Parts 3 / 4.1 / 4.2
                 |
  Query encoding + independent retrieval routes  Part 3
                 |
  Rank fusion / reranking / evidence selection   Part 3
                 |
  Context / VLM / citations / bounded multi-hop  Part 4
                 |
      Evaluation / demo / presentation           Part 5
```

The indexing SDK composes the individually callable parsers, encoders, and stores. Retrieval uses the persisted evidence and vectors to return ranked hits with source locations. The `research_engine` package plans searches, builds multimodal context, calls Gemini and validates claim references.

The `multimodal-rag` distribution provides the `multimodal_rag` package. `multimodal_rag.engine` exposes `RAGEngine`. `multimodal_rag.core` contains shared records, settings, encoders, and storage primitives. `multimodal_rag.indexing_engine` owns discovery, parsers, the indexing pipeline, and the manifest. `multimodal_rag.retrieval_engine` owns search routes, fusion, reranking, and evidence selection.

## 3. Development environment (fixed)

Windows host with PowerShell and Docker Desktop. Develop on Windows; all application execution is inside a Linux container. Docker Desktop uses its WSL2 backend internally for GPU access. Windows NVIDIA driver required; CUDA-capable PyTorch and its runtime dependencies are inside the application image. Do not install another local Python/PyTorch/CUDA stack or migrate the repo to WSL.

| Service | Responsibility |
|---|---|
| `app` | Python SDK, Docling, code parsing, models, example scripts and tests; GPU access configured |
| `qdrant` | Official vector database server, persistent volume |

The Dockerfile uses Python 3.12.11 and CUDA-enabled PyTorch 2.7.1 wheels. The tested dependency set includes Transformers 4.57.1 and colpali-engine 0.3.13. Compose bind-mounts the source, keeps Linux model files and Qdrant data in persistent Docker volumes, and uses `http://qdrant:6333` from the app container. Qdrant has no host port. The app runs Python commands on demand.

Preserve `.venv`, `.cache`, `.uv-cache` and existing weights. Host venv and Windows wheels cannot be reused as Linux binaries. Reuse compatible model snapshots/checkpoint files when available; use container-specific writable caches and avoid broken cross-platform symlinks. Add .gitignore/.dockerignore exclusions for caches, venv, generated data, weights and secrets. Never prune or wipe existing data. If Docker is unreachable, report that blocker rather than designing an alternate environment.

Build and run from the repository root in PowerShell:

```powershell
docker ps
docker compose build app
docker compose up -d qdrant
docker compose run --rm app python -m pytest -q
docker compose run --rm app python examples/parsing.py README.md
docker compose run --rm app python examples/parsing.py data/your-document.pdf
docker compose run --rm app python examples/encoding.py
docker compose run --rm app python examples/storage.py
docker compose run --rm app python examples/storage.py --real
docker compose run --rm app python examples/storage.py --code
docker compose run --rm app python examples/storage.py --visual
```

Put a PDF or image under ignored `data/` before using its parsing example, and pass its path under the source bind mount to `examples/parsing.py`. `examples/encoding.py` loads all four models and may download missing checkpoints into the persistent model volume. Pass `text`, `code`, `sparse` or `visual` to run one encoder. `examples/storage.py` uses dedicated Qdrant example namespaces and writes evidence JSON under ignored `data/`. Its `--real`, `--code`, and `--visual` options exercise BGE/BM25, CodeRankEmbed/BM25, and ColSmol-500M vectors respectively. Docker GPU reference: https://docs.docker.com/desktop/features/gpu/ .

Part 1 checks passed in the application container. Three targeted tests passed. A two-page PDF with a diagram and table yielded eight evidence records, two page renders and two crops with checked page bounds. BGE document/query vectors had 384 dimensions and CodeRankEmbed vectors had 768. ColSmol-500M produced 1135×128 page vectors and 16×128 query vectors with 2,892 MiB peak allocated GPU memory on the RTX 2050. Text, code and visual Qdrant collections each passed real-vector upsert, read, direct query and source deletion.

### Part 1 component interface

The parser functions are `parse_pdf(path, *, ocr=False, chunk_chars=1600)`, `parse_text(path, count=len, limit=1600)`, `parse_code(path)`, and `parse_image(path)`. Each returns a `ParsedOutput` with a `Source`, a list of `Evidence`, and any in-memory `ImageArtifact` records. An artifact carries its evidence ID, role, bytes, and media type. Its association is explicit; the parser does not write files. Text locations use one-based inclusive lines. PDF locations use one-based pages and normalized top-left coordinates. Unlocated items have no location rather than an estimated one. Text counting defaults to characters; callers can provide a tokenizer count function. Oversized PDF tables retain a full serialized record and produce row chunks. The chunks repeat column headers only when Docling marks them. A single source row may exceed the character budget to preserve row structure. Row chunks use Docling cell boxes when available and the whole table region otherwise. Code splitting uses CocoIndex's language detection and recursive splitter. Recognized extensions depend on the pinned CocoIndex version; unknown extensions fall back to plain text splitting. Code evidence reports a symbol only if the parser can establish one. Image parsing returns original bytes and a normalized RGB PNG artifact.

`TextEncoder`, `CodeEncoder`, and `SparseEncoder` provide `documents(list[str])` and `query(str)`. `VisualEncoder` provides `document(PIL.Image)` and `query(str)`. They load models on first use and return `Embedding` records with model, revision, vector configuration, and finite values. Visual embeddings are matrices of token vectors. The text and code encoders run on CPU. Visual encoding requires the Compose GPU reservation. Source files with unusually long chunks can exceed an encoder's token limit and cause an error.

`AssetStore(root)` writes and reads bytes through relative paths under the chosen data root, and saves or reads evidence JSON. `VectorStore(url, namespace)` creates or validates separate text, code, and visual Qdrant collections. `upsert(evidence, dense, sparse=None)`, `read(space, id)`, `by_source(space, source_id)`, and `delete_source(space, source_id)` are explicit storage operations. Text and code points require a dense vector and a BM25 sparse vector. Visual points use native MaxSim multivectors.

The existing ARI CodeRankEmbed and BM25 checkpoint directories are mounted read-only under `/reference`. Missing model files are downloaded into the Linux model volume. The Windows `.venv`, `.cache`, and `.uv-cache` directories are excluded from the Docker build context.

## 4. Part 1: independent core components

### 4.1 Shared evidence contract

Shared types live in `core/models.py` and settings live in `core/config.py`. They use dataclasses and typed records.

- Source: stable ID, original path, file kind and SHA-256 content hash. Part 2 passes canonical paths to the parsers to give each file a consistent identity.
- SourceLocation: one-based page number and normalized top-left `[x0,y0,x1,y1]` bounds; or one-based inclusive source lines for code/text. Preserve multiple PDF regions for multi-block evidence instead of inventing a bounding box. If unavailable, mark absent.
- Evidence: ID, source ID, kind (`text`, `code`, `table`, `figure`, `page`, `image`), optional textual content, location(s), optional page/parent ID, optional durable asset reference, small modality-specific metadata.
- Parsed output: evidence records plus explicit image artifacts (page renders and region crops) associated with evidence IDs; parsers need not persist files or call storage. Choose a simple concrete representation, document it, avoid hidden shared state.
- Embedding output: dense vector, sparse indices/values or visual variable-length matrix; model/profile identity, revision and relevant preprocessing/vector configuration. Store finite values and reject incompatible shapes. Query and document encoders must be compatible.

Public types may be refined during implementation; preserve semantic contracts. Use valid deterministic UUIDs for Qdrant points; define a clear source namespace. No relationship graph. Never fabricate metadata. Asset paths should be relative to a controlled data root, with path traversal protection. Unembedded evidence must remain available through explicit filesystem serialization, even if not a Qdrant point.

### 4.2 Parsing modules

The parser modules live under `multimodal_rag/indexing_engine/`.

| Module | Output and behavior |
|---|---|
| `ingestion/pdf.py` | Docling layout-aware parsing; paragraphs/headings, table rows/headers, figure/caption metadata, rendered pages, crops and page provenance. Preserve page image when parsing loses information. Use Docling capabilities first; only add renderer dependency if needed. |
| `ingestion/text.py` | Markdown/TXT paragraphs, headings, line provenance; token-limited chunks. Markdown code blocks remain document evidence. |
| `ingestion/code.py` | ARI-inspired CocoIndex/Tree-sitter syntax-aware chunks; file, language, accurate line ranges, symbol only when available. Accept individual files; recursive repo traversal is Part 2. |
| `ingestion/image.py` | PNG/JPEG/WebP validation, EXIF orientation and RGB normalization; preserve original/normalized asset references. |

Use structural text chunks, around 350–450 tokens including headings, within encoder limits. Small tables stay intact; oversized tables split by rows with repeated headers and accurate provenance. Keep figures/crops and captions together. No LLM-generated captions, chart-to-table conversion, code execution or custom OCR engine. Use Docling OCR only as needed. Parsers may accept a tokenizer/count function without loading a model internally.

ARI reference: inspect actual implementation rather than assuming its current APIs. Adapt splitter and CodeRankEmbed conventions; avoid importing ARI architecture, storage, external services or its environment. Directly reuse small compatible code only if licensing permits. CocoIndex full pipeline is not required; use the underlying splitter when practical.

### 4.3 Embedding modules

| Space | Initial choice | Device |
|---|---|---|
| Text | `BAAI/bge-small-en-v1.5` (384 dims expected) | CPU |
| Code | `nomic-ai/CodeRankEmbed` | CPU |
| Sparse | FastEmbed `Qdrant/bm25` | CPU |
| Visual | `vidore/colSmol-500M` candidate; 256M candidate if necessary | RTX 2050, 4 GB |

The existing encoders load models lazily. Visual encoding uses the checkpoint processor, FP16 inference, and one image per call. Stored multivectors exclude padding. Model upgrades must preserve the required embedding shape and use a matching query encoder.

Implement document and query encoding primitives now (not search). Sparse indices/values and IDF handling must match Qdrant. Text and code stay in separate spaces, even if dimensions match. Visual output must be a matrix of patch/token vectors, not a pooled vector. Store actual identity/revision/config; changing model requires re-embedding affected evidence.

### 4.4 Storage primitives

Three dedicated Qdrant collections, with configurable namespace:

| Collection | Vectors | Evidence |
|---|---|---|
| `text_evidence` | named dense and sparse | paragraphs, table text, captions |
| `code_evidence` | named code dense and sparse | syntax-aware code chunks |
| `visual_evidence` | native multivectors, MaxSim | rendered PDF pages and standalone images |

Qdrant payloads carry evidence ID, source ID, kind, content, provenance, asset links, parent/page identity and actual embedding profiles. Sparse vectors use Qdrant's IDF modifier. Visual collections use exact MaxSim scoring. `AssetStore` persists originals, derived assets and evidence JSON. `VectorStore` creates and validates collections and supports explicit upsert, read and source-filtered deletion.

## 5. Part 2: integrated indexing

Run the SDK from the Compose app. Put a corpus under `data/corpus` and use paths as seen by the Linux container.

```powershell
docker compose up -d qdrant
docker compose run --rm app python -c "from multimodal_rag import RAGEngine; engine = RAGEngine(); print(engine.index('data/corpus')); print(engine.stats())"
```

```python
from multimodal_rag import RAGEngine

engine = RAGEngine()  # Optional multimodal_rag.core.config.Settings instance.
result = engine.index("data/corpus", ignore=("examples/generated", "*.min.js"))
print(result.indexed, result.skipped, result.failures)
inspection = engine.inspect("data/corpus/manual.pdf")
print(engine.stats())
```

| Method | Behavior |
|---|---|
| `index(path, *, ignore=(), ocr=False)` | Index a supported file or a directory tree. Skip sources with an unchanged SHA-256 and pipeline configuration. Keep sources whose input files are missing. |
| `sync(directory, *, ignore=(), ocr=False)` | Index the directory and remove tracked sources that are missing inside its scope. Preserve ignored paths and sources outside that directory. |
| `remove(path)` | Remove one tracked source's Qdrant points and managed files while preserving the input file. Returns whether a source was registered. |
| `inspect(path)` | Read the manifest entry and committed evidence JSON by input path. Returns `None` for an unregistered source and an empty evidence list during an interrupted operation. |
| `stats()` | Count indexed, pending and removing sources, and committed evidence records across the namespace. |

`index` and `sync` return `IndexResult` with `indexed`, `skipped`, and `removed` lists of `Source` records and a `failures` mapping of source IDs to error messages. Discovery errors, such as a missing directory, raise before writes. An invalid manifest raises instead of being replaced. Use `ocr=True` for PDFs that need Docling OCR. Changing OCR settings rebuilds affected PDFs.

Discovery supports `.pdf`, `.md`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.webp`, and common source-code extensions such as `.py`, `.c`, `.cpp`, `.go`, `.rs`, `.java`, `.js`, and `.ts`. Directory walks skip symlinks, hidden entries, managed index storage, and common generated or dependency directories such as `node_modules`, `build`, and `__pycache__`. Custom ignore patterns are case-sensitive `fnmatch` patterns against slash-separated paths relative to the supplied directory, or the basename for a single file. A pattern matching a directory skips its subtree.

Source IDs are deterministic UUIDs of absolute container paths. Keep the same mount path between runs. Moving a file gives it a new ID, and explicit sync removes its old entry when the old path is missing within scope. The manifest and source files live under `<data_root>/indexes/<namespace>/`. Pair that directory with its `<namespace>_index` Qdrant collections. PDF text and available captions/table text go to the text collection, code goes to its own collection, and PDF page renders and normalized standalone images go to the visual collection. Evidence JSON includes provenance and asset paths for items without vectors, including any unembedded regions. Both standalone image versions and any PDF crops are preserved.

The manifest records `pending` before writing evidence and vectors. It commits `indexed` with evidence paths and actual embedding profiles after required writes and stale-record cleanup. A failed parse leaves the previous index intact. A failure after `pending` can leave partial points or files in the raw stores. Index the file again to repair it. `remove` records `removing` before cleanup and can be retried by path. Run one writer per namespace. Recovery is file-level, so a retry reprocesses the entire source. A skip compares file bytes and pipeline settings and does not audit the stores or reload models. Use a fresh namespace when changing embedding models or rebuilding after external storage loss. Large files can require substantial memory, and individual chunks that exceed encoder token limits surface as source failures.

### Part 2 verification

The existing Compose app indexed a two-page PDF with a figure and table, Python source, a plain-text excerpt, and a standalone PNG using cached checkpoints. The first pass persisted 12 evidence records and 11 Qdrant points (7 text, 1 code, 3 visual). Both PDF page renders, the figure and table crops, and both standalone image versions were readable through `AssetStore`. One PDF evidence record had no vector point and remained inspectable. The stored Qdrant payloads matched the evidence IDs, asset paths and embedding profiles in the manifest.

The second pass skipped all four files. Shortening the text input rebuilt one file and pruned its obsolete point and evidence JSON. Explicit removal kept the input intact, and directory sync removed the missing image within scope. Sync preserved out-of-scope paths, missing ignored paths and a subtree replaced by a symlink. Punctuation-only text produced a dense vector with an empty BM25 token set. After an injected interruption following one real point write, a new SDK instance retried the pending source and removed the stale point. A separate Compose app process reopened the filesystem and Qdrant state, inspected the recovered source and skipped the unchanged PDF. Retrying an interrupted explicit removal also cleared the managed files and remaining index state.

Text and code inputs use UTF-8. Verification covered this small corpus with PDF OCR disabled. Throughput, larger documents, scanned PDFs, and retrieval quality were outside this check.

## 6. Part 3: retrieval

Call `search` from the same SDK and namespace used for indexing. Existing Part 2 indexes work as-is. Search uses the manifest to scope queries to committed sources and checks query embedding profiles against the index. Missing modalities are skipped. A blank query or invalid search limits raise `ValueError`.

```powershell
docker compose run --rm app python -c "from multimodal_rag import RAGEngine; engine = RAGEngine(); print([(hit.source.path, hit.evidence.kind, hit.evidence.locations) for hit in engine.search('Which phase schedules ready tasks?', limit=3)])"
```

```python
from multimodal_rag import RAGEngine

engine = RAGEngine()
for hit in engine.search("Show the diagram for the retry sequence", mode="hybrid", limit=5):
    print(hit.source.path, hit.evidence.kind, hit.evidence.locations)
    print({route: (match.rank, match.score) for route, match in hit.matches.items()})
    if hit.evidence.asset:
        image_bytes = engine.assets.read(hit.evidence.asset)
```

| `mode` | Active retrieval routes |
|---|---|
| `auto` | Dense text and text BM25. Query terms such as `function` or `diagram` add the corresponding code or visual routes. |
| `hybrid` | All available routes. |
| `text` | BGE dense text. |
| `sparse` | BM25 in the text and code collections, with Qdrant IDF. |
| `code` | CodeRankEmbed dense code. |
| `visual` | ColSmol text-to-page and text-to-image search with exact Qdrant MaxSim. |

Visual search queries the visual collection directly. Use `visual` or `hybrid` when visual relevance is implicit in the query. The visual model requires Docker GPU access and loads when a visual route has indexed sources.

`search(query, *, mode="auto", limit=10, candidate_limit=30)` returns a list of `SearchHit` records. Each route requests up to `candidate_limit` points. Hits for the same PDF page are grouped using the stored provenance. Other hits are grouped by evidence ID. Grouping can yield fewer than `limit` hits. Reciprocal rank fusion sums `1 / (60 + rank)` using each route's best rank in the group. In `auto` and `hybrid` modes, the engine reranks the fused results with a bounded boost based on query-term coverage in the selected evidence.

Each hit includes the original `Source`, selected `Evidence`, its PDF `page` when available, and each contributing route's raw score, one-based rank, and matched evidence. `fusion_score`, `rerank_score`, and `term_coverage` expose the final ranking signals. Visual PDF hits use a region when a retrieved match or query-term overlap supports one. A page with no supported region returns the full render. Region bounds and image assets come from the existing evidence records. Route scores use their respective model's scoring scale.

### Part 3 verification

The three existing tests passed in Compose. The live retrieval check reopened the Part 2 verification index with cached models. Dense text and BM25 both ranked the project-purpose excerpt first for their respective queries. Dense code and code BM25 found the TOML configuration loader at lines 1–17. Exact MaxSim ranked the linked-list diagram page first and returned the full page render. Hybrid retrieval ranked the stride-scheduling table on page 2 first, returning its crop and bounds with matching text, BM25 and visual ranks. For standalone image retrieval, the linked-list crop ranked above the stride-table crop in a separate verification namespace.

The local smoke script is `data/verify_part3_retrieval.py`. It uses the persisted Part 2 smoke corpus and index and stores the standalone image check separately. Formal retrieval benchmarking is deferred to Part 5.

## 7. Parts 4 and 4.1 — Research and semantic routing

`RAGEngine.research(question, *, limits=ResearchLimits())` searches the current index and returns a `ResearchResult`. Indexing and `search()` work without Gemini credentials. No reindexing is needed.

Set `GEMINI_API_KEY` in the environment or in an ignored `.env` file at the project root. Compose passes it to the app. Keep credentials out of TOML and source control. Research sends the question and selected evidence to Google's [Gemini generateContent API](https://ai.google.dev/api/generate-content). This can include code, prose, table Markdown, PNG images, source IDs, file names, page and line numbers. Use an index whose contents you can share with the provider. Local search makes no generation requests.

The default model is `gemini-3.1-flash-lite`. Set `GEMINI_MODEL` to override `gemini_model`. The model must accept images and structured JSON output. Set `gemini_timeout` (HTTP timeout in seconds, default 45) and `gemini_max_output_tokens` (per response, default 2048) in `config.toml` or pass a `Settings` instance. Requests use the existing app libraries and no automatic retries.

With a corpus already indexed, run from PowerShell in the repository root.

```powershell
docker compose up -d qdrant
@'
from multimodal_rag import RAGEngine, ResearchLimits

engine = RAGEngine()
result = engine.research(
    "Which job has the most tickets in the linked list diagram, and what stride does the table give that job?",
    limits=ResearchLimits(hits_per_hop=1),
)
print(result.answer)
if result.abstained:
    print(result.reason)
for claim in result.claims:
    for citation in claim.citations:
        print(citation.ref, citation.source.path, citation.evidence_id, citation.locations)
print(result.calls)
for hop in result.hops:
    print(hop.query, hop.requested_routes, hop.routes, hop.mode, hop.fallback_reason)
'@ | docker compose run --rm -T app python -
```

Use a question relevant to your corpus. The example needs the scheduling diagram and stride table. The app image with Parts 1–3 already contains HTTPX and Pydantic.

### Part 4.1 request lifecycle

1. Python reads the committed manifest. An empty index yields an abstention with zero calls. With at least two calls available, Gemini receives the question, indexed file extensions, available routes and search limits. One planning call handles both decomposition and route selection, including direct and single-hop questions. A direct question normally has one requirement. A compound question can have up to four ordered requirements.
2. Each requirement has a standalone `query`, a required citation `kind` (general, document, code, visual or table) and a list of `routes`. For example, `{"query":"token validation","kind":"code","routes":["code","code_sparse"]}` searches both dense and sparse vectors of the code collection and still requires a code citation. A visual search can supply a table. The initial plan determines the required citation kinds.
3. Python validates routes against committed source profiles at each hop and runs the selected set directly. All routes share a single hit limit after Part 3 fusion, PDF grouping and evidence selection. Explicit multi-route searches use the existing term-coverage boost. Explicit single routes retain unboosted ranks. Model selection never bypasses embedding compatibility checks or source filtering.
4. Context packets retain full chunks and stored PNGs. Page renders have separate references from extracted regions. Evidence IDs are deduplicated across searches. Text and images that do not fit are omitted independently. Gemini sees only admitted packets.
5. Gemini assesses the entire question and either supplies cited claims or identifies a gap. Its response can include a focused follow-up with new routes, even after a direct question. Follow-ups take priority over pending requirements. The same normalized query may run again with a different route set. Reordered duplicates are skipped. Unchanged context triggers no answer call. Research stops on a valid answer, exhausted limits or no useful remaining search.

| Route in a research requirement | Search performed |
|---|---|
| `text` | BGE semantic search over document and extracted PDF text |
| `sparse` | BM25 over document text only |
| `code` | CodeRankEmbed semantic search over source code |
| `code_sparse` | BM25 over source code, useful for exact identifiers |
| `visual` | Independent ColSmol MaxSim search over rendered pages and standalone images |

Public `search(mode="sparse")` still covers both BM25 collections. Its six deterministic modes remain available without Gemini.

### Budgets, routing diagnostics and errors

Each retrieval attempt costs one hop. Planning and each answer attempt count toward `max_calls`. For a direct question with usable evidence, planning typically adds one Gemini request and its latency before generation. Follow-up selection occurs inside an answer attempt. A new answer attempt requires remaining budget and new evidence. With `max_calls=1`, the SDK reserves generation by using the Part 4 local rules. A single hop with two calls still permits semantic planning.

Each `Hop` reports the query, `requested_routes` from Gemini, `routes` executed in canonical order and newly supplied `evidence_ids`. A valid selection has `mode=None`. Duplicate, unknown and unavailable names are filtered out. Any remaining valid subset runs without expansion. If none survive, the Part 4 kind-to-mode rules select a deterministic mode, filtered to available sources. The resulting route tuple can be empty. The hop records that mode and a `fallback_reason` of `empty_routes`, `invalid_routes` or `unavailable_routes`. A one-call budget or a completed but malformed initial plan uses local classification on the original question with `call_budget` or `invalid_plan`. The malformed plan still consumes its call.

Missing credentials, HTTP errors, blocked or unfinished responses and malformed answer drafts raise `GenerationError`. Invalid limits or model settings raise `ValueError`. Inadequate evidence or invalid citations produce an abstention with a reason. Route availability describes indexed profiles and cannot guarantee a relevant match, an admissible packet or a correct answer.

Questions accept 1–512 characters after trimming and remain subject to the existing encoder token limits. `ResearchLimits` defaults to 3 hops, 4 model calls, 4 hits per hop (maximum 30), 12 packets, 12,000 evidence characters, 4 images and 8,000,000 raw image bytes per context. Set `max_images=0` for text-only packets. These are evidence budgets, excluding prompt instructions, metadata and encoding overhead.

`result.answer` is assembled from `result.claims` with markers such as `[E1]`. Each claim's citations resolve locally to the indexed source including its hash, evidence ID, kind, stored locations and optional relative asset. Use `engine.assets.read(citation.asset)` when present. Page bounds and source line ranges retain the Part 1 conventions. Standalone images may have no location. References are local to one answer.

Validation checks that each claim cites supplied packets and that the set of citations covers required evidence kinds. A page or standalone image can contain tabular data. Gemini judges sufficiency and semantic support. A valid reference alone cannot prove a claim, and a citation identifies the stored chunk or image at its original granularity.

### Historical Part 4 verification

The existing Compose app reopened the Part 2 mixed index and Part 3 standalone image index with cached encoders. Live Gemini checks used one hit per hop to exercise follow-up retrieval.

| Question | Observed result |
|---|---|
| How does the config loader select the Qdrant URL? | Environment override and TOML fallback, citing `config.py` lines 1–17. |
| Which formats does the project support? | Cited the format list in `project-purpose.txt` line 1. |
| How many tickets are in the diagram's middle node? | Job B, 50, citing PDF page 1. |
| What strides are in the table headers? | A 100, B 200, C 40, citing the table crop and normalized bounds on page 2. |
| Read the standalone linked list from left to right. | A 100, B 50, C 250, citing `linked-list.png`. |
| Which job has the most tickets, and what is its stride? | Two searches and three model calls connected job C's 250 tickets on page 1 to stride 40 on page 2. |
| What does the purpose say about code support, and how does the loader use QDRANT_URL? | Two searches and three calls with separate prose and code citations. |
| What is the latency on a million documents? | Abstained because the evidence lacked that measurement. |

The existing three tests passed. Local checks with Gemini credentials disabled exercised real search, packet deduplication, image and text budgets, invalid references, and call and packet limits. These small checks establish the workflow. Benchmarking remains in Part 5.

### Part 4.1 verification

The Compose app reopened the existing mixed and standalone image indexes without reindexing. With Gemini credentials disabled, all six search modes returned evidence. Scripted model responses with real retrieval verified document-only BM25, code-only BM25, combined text and visual routes, duplicate filtering, fallback for invalid, empty and unavailable selections, and rejection of unknown citation references.

Six tests passed, including three new routing tests. In a small live comparison, the same seven questions ran against Part 4 (`15d0fd7`) and Part 4.1 with `gemini-3.1-flash-lite`, one hit per hop and otherwise default limits. The mixed index had seven committed sources. Times cover each entire research request after warming the encoders with a hybrid search. Each cell lists executed routes by hop, Gemini calls and elapsed seconds. A repeated set indicates a rewritten query.

| Question | Part 4 | Part 4.1 | Evidence and answer |
|---|---|---|---|
| Which file formats does the project aim to support? | text+sparse · 1 · 3.85 s | text+sparse · 2 · 4.18 s | Part 4 abstained. The rewritten query retrieved the format list in `project-purpose.txt` line 1 using the same routes. |
| Where is QDRANT_URL read and what is its fallback? | code · 2 · 4.19 s | text+code+code_sparse · 2 · 4.75 s | Both found `config.py` lines 1–17. Part 4 overstated the dataclass default. Part 4.1 described the environment override and TOML fallback correctly. |
| How does the loader decide which database endpoint to use at startup? | text+sparse · 1 · 4.81 s | text+code+code_sparse twice · 2 · 6.89 s | Both abstained. Even with code routes, scheduling PDF text won the single hit. The second search added no evidence. |
| How many tickets does the middle node between the head and NULL hold? | text+sparse · 1 · 3.59 s | text+sparse+visual · 2 · 7.25 s | Part 4 got algorithm text and abstained. Part 4.1 cited page 1 for Job B, 50 tickets. |
| What does the project purpose say about source code support, and how does the loader use QDRANT_URL? | text → code · 3 · 9.06 s | text+sparse → code+code_sparse · 3 · 12.67 s | Both cited prose and the loader. Part 4 found the purpose statement. Part 4.1 cited the less specific indexed `skip-me.txt` excerpt on code as a modality. |
| Which job has the most tickets in the linked list diagram, and what stride does the table give that job? | visual → text+sparse+visual · 3 · 9.16 s | visual → text+sparse+visual twice · 4 · 16.41 s | Both linked Job C's 250 tickets on page 1 to stride 40 on page 2. Part 4.1 cited the table region and both pages after an extra search. |
| What is the measured latency on a million documents? | text+sparse · 1 · 2.27 s | text+sparse twice · 2 · 6.52 s | Both abstained. The index contains no such measurement. |

The seven Part 4.1 planning calls took 0.81–4.45 seconds each. A separate one-hop, two-call loader request selected only `code` and `code_sparse`, cited the correct loader and finished in 5.32 seconds. The different result illustrates how route choices and competition for a single hit can affect the answer.

An earlier pass missed the implicit visual cue, rejected the format answer at citation validation and returned HTTP 429 during planning for the latency and one-hop checks. The table reflects a new run with requests spaced apart and revised guidance about spatial questions, runtime behavior and the shared hit limit. A one-call identifier check in the earlier pass used deterministic `auto` retrieval (text, sparse, code and code_sparse) and generation in 2.95 seconds. It cited the correct file but overstated the fallback when a TOML key is absent. Citation validation alone cannot detect that error. These are individual observations. Generation variability, query rewriting, retrieval and provider timing all affect the outcome.

### Part 4.2 local intent and complexity prediction

```python
baseline = engine.research(question, strategy="gemini")
adaptive = engine.research(question, strategy="adaptive")
print(adaptive.answer, adaptive.diagnostics)
```

`strategy="gemini"` remains the default. `strategy="adaptive"` reuses the existing CPU BGE-small encoder and caches embeddings of 41 general-purpose example questions in the SDK instance. `IntentPredictor(TextEncoder()).predict(question, available_routes)` is also callable independently of Gemini and Qdrant. It uses unprefixed embeddings for symmetric question similarity. Normal text retrieval still uses its existing passage-search prefix and index profile.

The closest examples vote on complexity (`direct`, `independent`, `dependent`, or `uncertain`), a route combination and a provisional citation kind. The shortcut requires the two closest examples to agree, a second-neighbour cosine of at least 0.60, and gaps of at least 0.035 to competing intent and complexity predictions. The scores are heuristic margins. A complex or uncertain prediction, a predicted route missing from the index, or a visual prediction without image context uses the existing planner when the call budget permits.

Both strategies use the same retrieval, evidence assessment, citations and budgets. Gemini can request a follow-up on either path. If a locally routed search or its follow-ups leave insufficient evidence, the same planner can reopen the plan once when a hop and two calls remain and the packet budget has room. The second call is reserved for evidence assessment and answer generation. Provider errors still surface. `search()` remains independent of both routing strategies and Gemini credentials.

`ResearchResult.diagnostics` reports predicted routes and complexity, cosine and margins, the routing decision, whether initial Gemini planning ran, planning calls, any later replan and predictor and research latency. `hops` gives actual iterations with requested and executed routes and any fallback. `calls` gives total Gemini calls for a completed request.

#### Focused investigation

| Candidate | Fit for this SDK |
|---|---|
| Complexity classifier and escalation | Adaptive-RAG trains a smaller classifier with automatically collected retrieval outcome labels. The complexity split and the FrugalGPT cascade informed the gate. Training or calibrating such a classifier here would require representative corpus and retrieval outcomes. [Adaptive-RAG](https://aclanthology.org/2024.naacl-long.389/) · [FrugalGPT](https://arxiv.org/abs/2305.05176) |
| Embedding centroids or nearest neighbours | Both reuse BGE with one CPU query embedding and small cached vectors. A centroid is simple but can smooth over distinct cases like identifier lookups and behavior questions. Neighbours retain these differences and can vote on route sets, complexity and ambiguity using general examples. The BGE model card warns that absolute cosine is task-dependent. [Semantic Router](https://docs.aurelio.ai/docs/semantic-router/v1/user-guide/concepts/overview) · [BGE-small model card](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Lightweight classifier on frozen embeddings | A linear head can predict each route independently and handle complexity in a separate head with little inference overhead. It needs labeled modality combinations, ambiguity and complexity examples plus held-out data to select cutoffs. SetFit also describes optional encoder fine-tuning with a small labeled set. [SetFit](https://arxiv.org/abs/2209.11055) |
| Pretrained intent model or zero-shot NLI | Existing intent models commonly predict fixed domain labels. Zero-shot NLI accepts custom labels and can score each independently, but adds a checkpoint and a query/label inference pair for each route and complexity hypothesis. Generalization and confidence still need checks on these labels. [Intent and out-of-scope classification](https://aclanthology.org/D19-1131/) · [DistilBERT MNLI model card](https://huggingface.co/typeform/distilbert-base-uncased-mnli) |

The nearest-neighbour gate is the smallest candidate that reuses the installed model, can represent multiple routes, and exposes competing predictions without training or a new dependency. Example coverage and domain shift limit its reliability. It can confuse document phrasing, implementation phrasing and numerical questions, and it cannot infer corpus answerability from the question alone.

#### Part 4.2 verification

The Compose comparison used the same seven committed sources and all five available routes for Part 4 (`15d0fd7`), Part 4.1 (`6d3418d`), and Part 4.2. Each strategy used `gemini-3.1-flash-lite` and default `ResearchLimits` (four hits per hop, up to three hops and four calls). Each process warmed all retrieval encoders with a hybrid search. The adaptive process also warmed its exemplar cache. Ten corpus-specific questions were held out from the encoder examples and threshold choice. Answer and citation checks used the stored sources, including both scheduling PDF pages and `config.py` lines 1–17. The run includes one completed attempt per question and strategy, with provider retries reported separately. These timings reflect individual requests and include provider variability.

Warm prediction took 25–86 ms (38 ms median). In the live run, first prediction took 0.95 s with BGE already loaded and 1.34 s with a fresh BGE encoder on the same cached weights. The initial hybrid warm-up loaded all four encoders and was timed outside the requests. The run reused the Qdrant index and cached weights. Eleven Compose tests passed with the Gemini credential cleared, including targeted tests for abstention on weak or unavailable intent, adaptive follow-up and budget-limited replanning.

| Strategy | Questions with initial planning | Gemini calls | Hops | Route executions (visual) | Median warm latency | Total warm latency |
|---|---:|---:|---:|---:|---:|---:|
| Part 4 rules | 1/10 | 13 | 12 | 30 (2) | 2.88 s | 42.41 s |
| Part 4.1 Gemini | 10/10 | 27 | 17 | 36 (2) | 7.41 s | 72.71 s |
| Part 4.2 adaptive | 8/10 | 23 | 17 | 34 (3) | 6.32 s | 71.72 s |

The dependent question received HTTP 429 once in Part 4.1 and once in Part 4.2. Both completed on retry. The table excludes the failed attempts and cooldowns. Only two fewer calls are attributable to the local gate. Two more came from fewer generation calls on the unanswerable question. The adaptive run executed visual retrieval three times, including the previously missed diagram.

Each strategy cell gives the routes per hop, total Gemini calls and warm elapsed time. Arrows separate hops and `×` marks repetitions with different query text.

| Held-out question | Part 4 | Part 4.1 | Part 4.2 | Evidence and answer check |
|---|---|---|---|---|
| Primary aim of the proposed Python engine | text+sparse+code+code_sparse · 1 · 2.88 s | text+sparse · 2 · 3.77 s | text+sparse · 1 · 4.18 s | All cited the purpose excerpt at line 1. Adaptive skipped planning. |
| Source file defining `Settings.load` | text+sparse+code+code_sparse · 1 · 2.77 s | code+code_sparse · 2 · 3.09 s | code+code_sparse · 2 · 3.80 s | All correctly cited `config.py` lines 1–17. Adaptive predicted code and escalated because complexity was uncertain. |
| Qdrant endpoint without an environment override | text+sparse · 1 · 3.27 s | code+code_sparse · 2 · 5.20 s | code+code_sparse · 2 · 3.40 s | Part 4 missed the loader and abstained. The other two cited the loader and identified TOML as the fallback but overstated the dataclass URL default. |
| What connects directly to the head pointer? | text+sparse · 1 · 2.70 s | text+sparse+code+code_sparse · 2 · 6.69 s | text+visual · 1 · 6.34 s | Adaptive skipped planning, found Job A and cited PDF page 1. The baselines used extracted text and described a node or the list without identifying Job A. |
| B's stride in the pass-counter example | text+sparse · 1 · 3.52 s | text+sparse · 2 · 11.13 s | text+sparse+visual · 2 · 5.39 s | Part 4 answered 200 and cited the table on page 2. Both Gemini-planned runs retrieved the table and drafted 200, then rejected the citation because the plan required prose. |
| Whether the scheduling picture is a type the project can retrieve | text+sparse+visual · 1 · 3.66 s | visual → text+sparse · 3 · 7.76 s | visual → text+sparse · 3 · 8.58 s | All retrieved the diagram and scope evidence. Part 4 and 4.1 supported diagram retrieval. The adaptive answer misread “material” and incorrectly concluded the project could not retrieve it. |
| B's schedule share and the loader's default file | text+sparse · 1 · 2.55 s | text+sparse → code+code_sparse · 3 · 7.08 s | text+sparse → code+code_sparse · 3 · 6.30 s | The Gemini-planned paths correctly cited PDF page 2 for 12.5% and `config.py` for `config.toml`. Part 4 missed the code and abstained. |
| Process immediately before NULL and its share of tickets | text ×2 → text+sparse+code+code_sparse+visual · 4 · 15.68 s | text+sparse → text+sparse+visual · 3 · 7.73 s | text+sparse ×3 · 3 · 13.48 s | Part 4 and 4.1 identified Job C and 62.5% using PDF pages 1 and 2. Adaptive delegated planning and abstained after the planner and follow-ups stayed with prose and missed the diagram. |
| Which one is the default? | text+sparse · 1 · 2.88 s | text+sparse ×3 · 4 · 9.53 s | text+sparse ×3 · 4 · 12.45 s | All abstained on the unresolved referent. |
| Peak indexing memory for a million pages | text+sparse · 1 · 2.50 s | text+sparse ×3 · 4 · 10.73 s | text+sparse ×2 · 2 · 7.79 s | All abstained. The index has no such measurement. |

Keep Part 4.1 as the default. Both local shortcuts produced supported answers, and the gate escalated on the six other answerable questions plus the ambiguous and unanswerable questions. The predictor marked all eight as uncertain, so this run gives little evidence about how well it can distinguish independent and dependent retrieval. Total warm time was close to Part 4.1, and the two runs had different planner and answer failures even on requests that took the shared Gemini path. The observed call savings support keeping adaptive routing available for comparison.

#### Cross-route ranking replay

The historical question “How does the loader decide which database endpoint to use at startup?” reproduced the ranking issue when replayed verbatim with `text`, `code`, and `code_sparse`. The best two hits were unrelated regions from `scheduling.pdf`. The correct `config.py` lines 1–17 ranked third and were therefore absent with one hit but present at the default four. Both code routes alone ranked `config.py` first. BM25 yielded no code match for this wording, leaving CodeRankEmbed as the relevant hit's only vote. This is a limit of ranking with a shared hit budget. The correct route ran in each replay, and a rewritten query can produce a different ranking.

## 8. Part 5: evaluation and presentation (future)

After a functional engine exists, compare BM25, dense, visual and fused retrieval on suitable licensed public benchmark subsets (ViDoRe candidate for page retrieval; M3DocVQA candidate for multi-document QA), plus a small curated mixed-modal/code evidence set if useful. Verify actual dataset access/license and split before use; no downloads now. Measure retrieval Recall@K/nDCG, evidence completeness, answer/citation quality and latency/index size/memory. Separate retrieval from generation evaluation; compare essential ablations only. Never invent metrics. Present a mixed corpus demo, architecture, limitations and reproducible results. Optional thin FastAPI/UI around SDK, not a replacement for it. No obligation to add UI if it does not improve the demo.

## 9. Modularity and non-goals

The ordinary Python SDK depends on shared contracts and independently callable parser, encoder and storage modules. Indexing uses the two-service Compose environment. Any future API can delegate to the SDK. Concurrent writers and background jobs are outside the current scope.

## 10. Project success

Part 1 succeeds when each component independently processes real representative inputs and Qdrant/filesystem primitives round-trip the intended records and embeddings. Part 2 makes ingestion usable as a complete pipeline. Part 3 delivers multimodal search. Part 4 makes it an evidence-grounded research engine. Part 5 quantifies results and presents them. Only add scope after owner approval. See `docs/ROADMAP.md` in the local workspace for current steps and acceptance criteria.
