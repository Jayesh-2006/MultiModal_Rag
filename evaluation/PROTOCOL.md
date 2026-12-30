# Evaluation

Use the SDK container with Qdrant running. Choose a fresh run name for each comparison. Outputs go under `data/part5/runs/<name>/<dataset>`. Each dataset has its own namespace. Results are written once per run.

## Retrieval

The mixed corpus has eight synthetic sources and ten questions. Nine have labeled answers. The extended `quality` corpus adds a scanned PDF, an oversized text line and seven questions. The optional `arxiv` corpus uses 24 public ViDoRe ArxivQA figure questions. Preparing it downloads the pinned sample.

```powershell
$run = [guid]::NewGuid().ToString("N")
docker compose run --rm app python evaluation/prepare.py
docker compose run --rm -e RAG_EVAL_RUN=$run app python evaluation/retrieval.py index mixed
docker compose run --rm -e RAG_EVAL_RUN=$run app python evaluation/retrieval.py retrieve mixed
docker compose run --rm -e RAG_EVAL_RUN=$run app python evaluation/retrieval.py compare mixed
```

For the other datasets, prepare with `evaluation/prepare.py quality` or `evaluation/prepare.py public` and use the corresponding dataset name in the retrieval commands.

Retrieval reports recall at 1, 4, 5 and 10 distinct pages or files, MRR, nDCG and warm timing. The comparison reports context coverage from the first four actual hits. Inspect packet kinds to distinguish a relevant PDF page from the region needed to answer. Unanswerable cases are excluded from recall.

## Research and citations

The live research command sends questions and selected evidence to Gemini. It requires `GEMINI_API_KEY`. The optional `single` run restricts compound questions to one hop. Use `gemini quality scan named_pair` for selected extended cases.

```powershell
docker compose run --rm -e RAG_EVAL_RUN=$run app python evaluation/research.py gemini
docker compose run --rm -e RAG_EVAL_RUN=$run app python evaluation/summarize.py
```

Check each claim against the supplied evidence and original source. Record completeness, location validity, relevance and support. Count provider failures separately from abstentions. The summary recognizes manual grades in the dataset output directory’s `citation_audit.json` only when the answer hash matches. Key the file by strategy and case ID. Each grade contains the first 16 hexadecimal characters of the answer’s SHA-256 hash under `hash`, plus `answer_correct`, `grounded`, `valid_locations`, `relevant` and `supporting`. The last three fields count references.

## Offline replay

Replay uses recorded responses from the selected dataset and run. It tests evidence availability and control flow with fixed model decisions.

```powershell
docker compose run --rm -e RAG_EVAL_RUN=$run -e GEMINI_API_KEY=offline app python evaluation/research.py replay mixed table
```
