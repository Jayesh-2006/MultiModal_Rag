# Part 5 evaluation protocol

The evaluation uses existing embeddings, indexing, search and research. It runs in the two-service Docker Compose setup on the RTX 2050 (4 GiB), with new evaluation namespaces under `data/part5`. Part 4.1 remains the SDK default.

## Dataset selection

| Candidate | Availability, annotations and cost | Decision |
| --- | --- | --- |
| ViDoRe v1 ArxivQA | Public 500-row CC BY-SA 4.0 snapshot, 77.2 MB. Each natural-language query points to a scientific figure image and carries a multiple-choice answer. The annotated retrieval unit is the figure associated with the row. Each image is an extracted figure from a larger paper. | Use 24 rows at four fixed viewer offsets from revision `b8a106812c8682bab08935cf5d1b4566c82562de`. Fetch only those assets and place each distinct image on its own PDF page. Use Docling OCR so text routes see extracted labels. The benchmark tests retrieval with the question alone. |
| ViDoRe v1 InfoVQA | Public 500-row snapshot, 219 MB. The card lists MIT and includes infographics, questions, OCR and image filenames. The test answer column is null. | Omitted to keep one public retrieval slice. The original mixed corpus adds tests for a document table, a chart and spatial layout. |
| M3DocVQA | The official source provides a PDF reconstruction pipeline and benchmark metadata. The paper reports 2,441 questions over 3,368 Wikipedia PDFs and 41,005 pages. Answer and supporting-context annotations come from MultimodalQA. Support identifies source documents rather than a complete set of verified page regions. The accessible community PDF mirror lists 2.24 GB and Apache-2.0 metadata. Wikipedia and embedded media have upstream terms. | PDF ingestion is compatible. Processing 41,005 pages would require roughly 1,700 times as many page encodes as the selected ViDoRe slice, plus exact visual search over the larger gallery. Constructing a support-only local slice changes the open-domain task. Use the original mixed corpus for a small two- and three-source reasoning comparison. |
| CodeSearchNet and CoIR | Original corpus spans roughly 6M functions across six languages with about 2M docstring pairs. The Challenge has 99 developer queries and roughly 4K expert judgments. The original tooling is MIT and extracted code retains source-repository terms. CoIR exposes paired code snippets and positive snippet IDs. Its Python config has 280,310 corpus records (33.1 MB), 280,652 queries (105.3 MB), and 14,918 of its 280,652 qrels in the test split (0.17 MB test, 3.19 MB all splits). Neither benchmark supplies within-file source-line labels. | Snippet search is compatible by writing functions as individual files and aggregating chunks to snippet IDs. A positive-only tiny slice would lose realistic competitors. Use a small executable-format fixture with file-level qrels and inspect the cited source lines. |

Primary sources cover the [ViDoRe repository](https://github.com/illuin-tech/vidore-benchmark), [ColPali paper](https://arxiv.org/abs/2407.01449), [ViDoRe ArxivQA](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled), [original ArxivQA paper](https://arxiv.org/abs/2403.00231), and [ViDoRe InfoVQA](https://huggingface.co/datasets/vidore/infovqa_test_subsampled).

M3DocVQA sources include the [original paper](https://arxiv.org/abs/2411.04952), [official dataset tooling](https://github.com/bloomberg/m3docrag/tree/main/m3docvqa), [MultiModalQA repository](https://github.com/allenai/multimodalqa) and [community mirror file listing](https://huggingface.co/datasets/ad6398/m3docvqa/tree/main).

Code sources include the [CodeSearchNet repository](https://github.com/github/CodeSearchNet), [original paper](https://arxiv.org/abs/1909.09436), [CoIR paper](https://aclanthology.org/2025.acl-long.1072/), [CoIR dataset](https://huggingface.co/datasets/CoIR-Retrieval/CodeSearchNet) and [Python qrels](https://huggingface.co/datasets/CoIR-Retrieval/CodeSearchNet-python-qrels) and [CoIR file metadata](https://datasets-server.huggingface.co/size?dataset=CoIR-Retrieval%2FCodeSearchNet).

The [ColSmol model card](https://huggingface.co/vidore/colSmol-500M) reports ColPali training data and a ViDoRe multi-page PDF exclusion check. This leaves possible overlap through figure reuse, pretraining or benchmark-informed development. [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed) reports CodeSearchNet and CoIR results and was trained on GitHub-derived examples. Code and public text pretraining overlap cannot be independently established. The original mixed questions were authored before inference and checked against the exact adaptive examples and earlier comparison prompts. No threshold tuning used them.

## Retrieval

Each route gets a candidate budget of 30. Use page units for PDF routes and deduplicate at the file level for small code, text and image sources. Report Recall@1/4/5/10, truncated MRR@10, binary nDCG@10 and median warm latency. Compute recall over all labeled relevant units in a question, including all parts of compound questions. Unanswerable questions have no known positives and are excluded from recall. Failed retrieval outcomes get zero credit. Warm start follows one all-route query in a fresh process. Compare visual-only, text-only and visual-inclusive retrieval within each corpus. The mixed no-visual mode retains both code routes.

Each ViDoRe query has one labeled image. Visually similar distractors can plausibly satisfy generic questions, so the scores reflect recovery of the supplied association. The 24-image gallery and PDF/OCR adapter differ from the full ViDoRe evaluation. The ten-question original mixed set covers the requested modalities with intentionally small, transparent ground truth. Its eight sources comprise two prose documents, three Python files, one PDF table and two graphics.

## Research and citation scoring

Run the real Part 4 checkout from an ignored Git archive, then compare the current SDK's default Gemini and adaptive execution path on the same mixed index. Historical Part 4 uses local routing and conditionally calls Gemini on compound questions. Its generation and planning prompts also differ, so the comparison measures strategy versions together. Full hybrid is a fixed-question search baseline at the same four-hit depth. For the three compound questions, repeat default Gemini with one hop. Other context and candidate budgets stay equal. The ten questions are scored manually against the expected facts and numerical values in `mixed_queries.json`. Each correct answer must cover all requested facts without a material error. Correct abstention earns credit only on the unanswerable case. API failures earn zero answer credit and are counted separately. No LLM judge, ANLS or token F1 is used for these free-form, locally authored claims.

Record search-route executions, independently retrieved and supplied gold coverage, planning and generation durations, provider attempts and adaptive predictions. Evaluate successful bypasses by evidence recovered and answer correctness, without using Gemini routes as labels. The harness retains diagnostics and plan/draft outputs. It pauses between question sequences and makes no provider retries within a run. A separately labeled retry pass can revisit provider failures while retaining the original traces.

Citation evaluation checks each final reference against the exact final generation packet. The source-location check first compares citation and packet provenance. Whole-image citations identify the stored image as their location. Manual review then checks the actual source lines, table region/page or image, citation relevance and support for each emitted claim, and completeness for the question. Gold-unit citation recall is reported separately from claim support. A correct answer with missing references loses grounding credit. Abstentions have no emitted citations and are outside reference-level denominators.

## Resource measurements

Report end-to-end index time with cached model weights and a fresh process, committed sources/pages/evidence, exact Qdrant point counts, stored filesystem bytes, Qdrant collection bytes when available, and PyTorch peak allocated and reserved CUDA MiB. Peaks cover the app process and exclude desktop and other processes. Model load and first search are timed together separately from warm queries. End-to-end medians reflect successful requests and include network and provider work. Raw results and source images live under ignored `data/part5`. Model revisions and compact metrics are retained with the report.

## Correctness and retrieval quality comparison

Use a separate synthetic index for the extended corpus. The seven added cases cover plain text, PDF prose, a scanned project list and figure, named code, a named abstention and two named sources. The 15 answerable cases contribute to recall. The two unanswerable cases require research to assess abstention.

```powershell
docker compose run --rm app python evaluation/prepare.py quality
docker compose run --rm app python evaluation/retrieval.py index quality
docker compose run --rm app python evaluation/retrieval.py compare quality
docker compose run --rm app python evaluation/retrieval.py rerank quality
docker compose run --rm app python evaluation/research.py synthetic
```

The comparison records up to 30 hits and deduplicates source or page units for ranking metrics. Supplied recall uses packets packed from the first four actual hits. Inspect packet kinds separately for within-page failures. Plain RRF and modality reservation reorder the same hybrid candidates. The optional CPU reranker scores only nonvisual text and code slots using the pinned MiniLM checkpoint. Its timing excludes model download and initialization. Peak RSS measures the process high-water mark. The synthetic live command generates two new sources and compares default, adaptive and single-hop research on one mixed question, then checks a missing fact. It sends only those generated inputs to Gemini.

For a historical comparison, use the source tree from commit `4b3f4e4` on the original eight-file index. Run `evaluation/retrieval.py compare NAMESPACE LABEL` with the matching SDK source on `PYTHONPATH`. Use distinct namespaces and labels for the two runs. The comparison file records the active namespace and per-case rankings.

For an offline research replay, use `evaluation/research.py replay NAMESPACE LABEL CASE_ID` with the recorded `data/part5/mixed/research_gemini.jsonl` trace. Set `GEMINI_API_KEY=offline` for this command. The harness replaces generation with recorded structured responses and writes the new packet trace under a separate label. A replay tests evidence availability and termination. It cannot measure how a model would respond to changed evidence.
