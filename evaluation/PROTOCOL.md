# Evaluation

Run the commands in PowerShell from the repository root. Build the SDK container and start Qdrant before the first run.

```powershell
docker compose build app
docker compose up -d qdrant
```

Choose a fresh run name for each comparison. Keep the same `$run` value for indexing, retrieval, research and replay. Outputs go under `data/part5/runs/<name>/<dataset>`. Each dataset has its own namespace. Results are written once per run.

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

Retrieval reports recall at 1, 4, 5 and 10 distinct pages or files, MRR, nDCG and warm timing. The comparison builds context from the first four hits for each of the `auto` and `hybrid` modes. It reports the fraction of labeled pages or files represented in the packed context. Inspect packet kinds to distinguish a relevant PDF page from the region needed to answer. Unanswerable cases are excluded from recall.

## Research and citations

The live research command sends questions and selected evidence to Gemini. It requires `GEMINI_API_KEY`. The optional `single` run restricts compound questions to one hop. For selected extended cases, index `quality` first and run `evaluation/research.py gemini quality scan named_pair` in the same run.

```powershell
docker compose run --rm -e RAG_EVAL_RUN=$run app python evaluation/research.py gemini
docker compose run --rm -e RAG_EVAL_RUN=$run app python evaluation/summarize.py
```

The mixed run writes `research_gemini.jsonl`. Each case records search hits, the packets sent with each model call and the final citations. Retrieved recall uses hits across all searches. Supplied recall uses the final draft's packets. Cited recall uses the records referenced by the answer. The SDK result also lists candidate, duplicate, selected and packed IDs per hop.

Check each claim against the supplied evidence and original source. Record completeness, location validity, relevance and support. Count provider failures separately from abstentions. The summary recognizes manual grades in the dataset output directory’s `citation_audit.json` only when the answer hash matches. Key the file by strategy and case ID. Each grade contains the first 16 hexadecimal characters of the answer’s SHA-256 hash under `hash`, plus `answer_correct`, `grounded`, `valid_locations`, `relevant` and `supporting`. The last three fields count references.

The summary reads datasets with completed retrieval results and writes `data/part5/runs/<name>/summary.json` once. Complete the runs and add any manual grades before summarizing. To retry mixed cases that failed at the provider, append `retry` to the Gemini command before summarizing.

## Offline replay

Replay uses recorded Gemini responses from the selected dataset and run. It requires the original index and a trace with completed responses for the chosen case. The placeholder key allows the client to initialize while replay supplies the recorded responses locally. Compare the packet IDs as well as the references because evidence selection can change what a reference such as `E1` points to.

```powershell
docker compose run --rm -e RAG_EVAL_RUN=$run -e GEMINI_API_KEY=offline app python evaluation/research.py replay mixed table
```
