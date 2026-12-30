# Part 5 evaluation report

These historical runs cover 24 public ViDoRe ArxivQA questions and ten original mixed-corpus questions. The public sample measures recovery of the labeled scientific figure. The mixed corpus covers source code, tables, charts, layout, multi-source answers, citations and abstention.

The results reflect the implementations tested at the time. The current SDK uses Gemini planning and page-aware evidence selection. The earlier rules and adaptive strategies appear here for comparison. See the [evaluation protocol](PROTOCOL.md) for the commands available in this checkout.

## Public figure retrieval

All 120 strategy-query combinations completed. Recall measures recovery of the single figure associated with each query.

| Route | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Document BM25 | .583 | .708 | .708 | .632 | .651 | 524 ms |
| Dense text | .542 | .750 | .792 | .633 | .672 | 3,822 ms |
| Text hybrid | .625 | .750 | .750 | .674 | .693 | 4,381 ms |
| Visual | .917 | .958 | .958 | .931 | .938 | 5,999 ms |
| Full hybrid | .625 | .750 | .792 | .685 | .711 | 6,086 ms |

Visual retrieved the labeled figure first on 22/24 queries, compared with 15/24 for both fused modes. Fifteen queries had the figure first with both visual and text hybrid. For example, the figure about the purpose of the bondwires (`arxiv-251`) ranked first with every mode. The question about color around a circular pattern (`arxiv-377`) ranked first on the visual route and outside the top ten on text hybrid and full hybrid. The generic panel (b) color scale question (`arxiv-129`) missed the top ten on every mode.

Full hybrid matched text hybrid at ranks one and five while recovering one extra labeled figure at ten. For `arxiv-5`, dense text ranked the figure fifth and full hybrid ninth. Fusion can demote a strong single-route result on this gallery. The figure types, OCR coverage and single labeled figure per question limit interpretation of these estimates. Query ranks and source image hashes are in [the compact results](RESULTS.json).

## Mixed-corpus retrieval and fusion

Scores average across nine answerable questions, including compound questions with two or three gold units. The test also recorded one unlabeled unanswerable question. All 90 route-query combinations executed.

| Route | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Document BM25 | .278 | .426 | .426 | .444 | .409 | 410 ms |
| Dense text | .333 | .426 | .426 | .500 | .434 | 883 ms |
| Text hybrid | .333 | .426 | .426 | .500 | .434 | 913 ms |
| Dense code | .259 | .259 | .259 | .333 | .274 | 462 ms |
| Code BM25 | .111 | .111 | .111 | .111 | .111 | 135 ms |
| Code hybrid | .259 | .259 | .259 | .333 | .274 | 479 ms |
| Visual | .426 | .519 | .519 | .556 | .529 | 896 ms |
| All except visual | .444 | .685 | .685 | .667 | .638 | 1,214 ms |
| Full hybrid | .481 | 1.000 | 1.000 | .754 | .780 | 1,506 ms |

The chart and implicit layout questions both had the correct image first on the visual route. Full hybrid placed the chart fourth and the wiring image fifth after file deduplication. The capacity table's page was first for dense text, text hybrid, visual and full hybrid. Page-level scoring does not test which content from the page was selected.

The reserve implementation landed first with the code routes, second with four text and code routes, and third with full hybrid, behind the handbook and a PDF page that mentions thresholds without implementing them. At depth one, only code-selective search recovered the implementation. At depth four, all three strategies recovered it. The identifier question put the correct file first in code-only and hybrid modes. Full hybrid's mean recall was .796 at four distinct units, and .685 at the SDK's four actual hits because multiple hits can come from one file. Mean recall reached 1.000 at five distinct units. This reproduces the earlier cross-route displacement pattern on a second corpus. An isolated follow-up experiment could test reserving one candidate from an explicitly requested modality at shallow depths and compare the resulting prose and code tradeoffs.

## Research failure analysis

- **Evidence selection within a relevant page.** Gemini and adaptive recovered the capacity ledger page for the Tern question. Both repeatedly used the text routes and selected prose from that page. The supplied packets omitted the table values and the rendered page. Page-level gold recall reached 1 while the answerable query abstained. The table evidence existed in the index. Increasing the hit depth alone would preserve the same within-page selection.
- **Cross-route ranking at a shared depth.** The single-hop three-source question selected all five routes. Its first four hits contained the ledger and code but omitted the wiring image. The model correctly reported the missing source. The bounded run got the wiring graphic and PDF via visual retrieval, then added `relay.py` with a focused code search.
- **Planning kind and citation validation.** Historical Part 4 requested document evidence for the dependent capacity lookup. Its draft correctly cited the wiring image, page render and parsed table, but those citations did not meet the plan's prose-document requirement. The default retry repeated the same kind mismatch. Both strategy versions recovered the necessary sources and Gemini drafted the correct facts. The requirement mismatch caused final abstention in each case.
- **Implicit visual intent.** Part 4 used only text routes for the chart and layout questions. Both failed. The Gemini and adaptive runs retrieved the graphics and answered both.
- **One hop can suffice for multi-source evidence.** The independent question needed two text sources, both returned in one search. For the dependent question, the visual route could retrieve the wiring diagram and ledger together, allowing Gemini to identify Sable and then read its capacity within one generation.
- **Provider limits.** HTTP 429 is a provider failure distinct from a model abstention. The raw logs include the attempted stage and any evidence retrieved beforehand. Each reported run uses the same configured model.

## Adaptive decisions

The local gate classified all ten original questions as `uncertain_complexity`. Initial planning bypass was 0/10 and escalation was 10/10. There are no bypassed answers to score. The unexecuted suggestion for the semantic code question was `text+sparse`. The independent text-only run for the same wording did not recover `relay.py`, while the actual escalated run searched code and answered correctly. This is evidence that the guard prevented a plausible local miss on this corpus. It provides no evidence of planning savings. Initial exemplar preparation took 0.608 s after loading the encoder and warm local prediction took about 40 ms median.

## First-pass research

The 33 scheduled cases used `gemini-3.1-flash-lite`. Correct answers cover every requested fact. The one unanswerable question earns credit on correct abstention. Retrieved and supplied recall here are means over answerable queries and use each strategy's total evidence across its hops. The fixed full-hybrid search baseline received one unchanged query per case, had .685 mean recall at four SDK hits, and performed 50 route executions including 10 visual searches across the ten questions. It produced no answers.

| Strategy | Correct / scheduled | Provider failures | Retrieved / supplied recall | Hops | Routes (visual) | Initial plans | Model attempts | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Part 4 rules | 5/10 | 0 | .741 / .741 | 13 | 27 (1) | 3 | 16 | 2.53 s |
| Part 4.1 Gemini | 6/10 | 3 | .889 / .889 | 12 | 21 (4) | 10 | 21 | 6.44 s |
| Part 4.2 adaptive | 9/10 | 0 | 1.000 / 1.000 | 14 | 26 (4) | 10 | 22 | 4.68 s |
| Part 4.1 single hop, compound only | 2/3 | 0 | .889 / .889 | 3 | 10 (2) | 3 | 6 | 4.74 s |

Warm medians cover completed calls to the SDK, including abstentions. HTTP 429s count as incorrect in this table. The default received HTTP 429 during planning on the independent question and during generation on the dependent and unanswerable questions. Adaptive reached Gemini planning on every case, so provider outcomes and sample variation are material when comparing its first-pass score and timing with the default.

The first-pass attempt budgets and full route sequences are in the compact results. An SDK pass logs calls to the model, including failed calls. A retrieval iteration may add no new packets and consume no generation attempt.

## Environment and indexing

The reused Docker Desktop Linux environment ran on a Core i5-12450H and RTX 2050 with 4 GiB VRAM. It used Python 3.12.11, PyTorch 2.7.1+cu126, Docling 2.65.0, Qdrant 1.17.1, BGE-small-en-v1.5, CodeRankEmbed, Qdrant BM25 and ColSmol-500M FP16. Exact encoder revisions and settings are in the compact results. Index timing includes model initialization from cached weights and all file processing and writes.

| Corpus | Sources / PDF pages | Evidence records | Qdrant points (text / code / visual) | Index time | Filesystem artifacts | Qdrant allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViDoRe slice | 1 / 24 | 64 | 22 / 0 / 24 | 175.47 s | 12.62 MiB | 19.01 MiB |
| Original mixed | 8 / 1 | 12 | 6 / 3 / 3 | 46.62 s | 0.125 MiB | 4.40 MiB |

Both indexing runs peaked at 2,889.3 MiB allocated and 3,766.0 MiB reserved by PyTorch. Qdrant usage is observed disk allocation from its collection directories, including operational overhead. It excludes the model cache, raw corpora and unrelated collections. The prepared ArxivQA PDF was 4.93 MB. Docling produced no nonempty searchable text on three figure pages.

The fresh-process hybrid search, including model load, took 20.25 s on ViDoRe and 23.25 s on mixed. Peak allocated/reserved GPU memory during those cold searches was 980/1,018 MiB for both. Warm peaks were 926/1,018 MiB on ViDoRe and 925/1,018 MiB on mixed. The route tables report full SDK retrieval latency and include Qdrant requests and evidence reads from the Windows bind mount.

## Retry, multi-hop and citations

A delayed retry completed all three HTTP 429 cases in nine additional model attempts. It answered the independent question and correctly abstained on the unanswerable question. The dependent question abstained after the plan and citation-kind mismatch described above. Keeping one completed result per question, default Gemini scored 8/10 with 1.000 retrieved and supplied recall, 16 search iterations, 29 routes including four visual executions, and 25 model attempts for the ten selected executions. The actual first pass plus retries consumed 30 model attempts. Including rules, adaptive and single-hop, the benchmark consumed 74 model attempts, including three HTTP 429s. The standalone demo is outside those counts.

On the three compound questions, raising the Gemini hop cap improved mean supplied unit recall from .889 to 1.000. Both configurations scored 2/3 after resolving provider failures. Bounded research recovered the three-source comparison. The single-hop run answered the dependent question because it accepted the PDF table citation, while the bounded plan's document-kind constraint blocked the final answer. Adaptive answered all three, with a second retrieval only for the three-source comparison. These single executions show which failure modes changed. They do not estimate a general accuracy gain from extra hops.

| Strategy | Resolved refs | Locations valid | Relevant refs | Supporting refs | Complete emitted answers | Mean cited gold recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | 5/5 | 5/5 | 5/5 | 5/5 | 4/4 | .444 |
| Gemini, completed outcomes | 12/12 | 12/12 | 12/12 | 12/12 | 7/7 | .778 |
| Adaptive | 14/14 | 14/14 | 14/14 | 14/14 | 8/8 | .889 |
| Single hop | 4/4 | 4/4 | 4/4 | 4/4 | 2/2 | .667 |

One reviewer checked the 35 claim-reference occurrences against supplied packets and the actual source prose, code lines, page, table crop or graphic. Every published reference in this sample resolved and supported its claim or supplied a necessary part of a comparison. The lower cited-gold recall includes answerable abstentions. The default, rules and adaptive each correctly abstained on the one unanswerable question after provider failures were addressed. Citation rejections, draft misses and insufficient evidence are retained in the raw traces. [Manual audit](citation_audit.json)

| Strategy | Median Gemini planning attempt | Median Gemini generation attempt | Median completed warm research |
| --- | ---: | ---: | ---: |
| Rules | 1.84 s | 1.34 s | 2.53 s |
| Default Gemini, first pass | 1.43 s | 1.95 s | 6.44 s |
| Default Gemini, completed outcomes | 1.90 s | 2.43 s | 6.62 s |
| Adaptive | 1.11 s | 2.01 s | 4.68 s |
| Single hop | 1.36 s | 1.91 s | 4.74 s |

Provider-stage medians use successful attempts and include network and response parsing. Completed-outcome timing retains only the chosen attempt for a retried case. The separately executed retry pass took 14.52 s median per case. Request sequencing, quota and sample size limit latency comparisons.

## Live demo and conclusion

The runnable demo ranked `relay.py`, `wiring.png` and `capacity.pdf` first on independent code, visual and text searches, respectively. It then used the wiring image to identify Sable, page 1 of the capacity ledger for 72 crates, and lines 1–4 of `relay.py` for the threshold of 37. The final comparison sentence cited only the code reference in the demo run. The preceding capacity sentence carried the ledger citation. This citation-completeness gap is outside the benchmark table.

The bounded samples support independent visual retrieval for scientific figures and show that semantic routing can recover implicit modality cues. They also expose shared-budget displacement, within-page evidence selection and plan-kind validation as practical limits. Adaptive escalation prevented a plausible code-route miss on this corpus while recording zero initial planning bypasses. The Compose test suite passed all 11 tests at the time of this run. [Evaluation commands](PROTOCOL.md) · [SDK quickstart](../README.md#quickstart)

## Correctness and retrieval quality follow-up

The [PDF incident report](RESEARCH_FAILURE.md) documents the earlier heading, named-source and render-citation failures that informed the regression tests.

The following measurements are separate from the historical results above. The Part 1 comparison used commit `4b3f4e4` and its isolated eight-file index. The new index used the same inputs and a different namespace. Both ran the same ten questions, nine with labeled evidence. Hybrid retrieval retained the same scores. For the Tern capacity question, the old automatic context contained four prose packets. The new context contained those four packets and the table with the value 54. Page recall alone missed this improvement.

| Run | Recall@1 | Recall@4 | Recall@10 | MRR@10 | nDCG@10 | Supplied recall | Median search |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Part 1 auto | .481 | .648 | .648 | .722 | .635 | .648 | 199 ms |
| Follow-up auto | .481 | .648 | .648 | .722 | .635 | .648 | 242 ms |
| Part 1 hybrid | .481 | .759 | .926 | .754 | .737 | .648 | 646 ms |
| Follow-up hybrid | .481 | .759 | .926 | .754 | .737 | .648 | 650 ms |
| Extended auto before scan fallback | .589 | .722 | .722 | .767 | .714 | .722 | 270 ms |
| Extended auto after scan fallback | .656 | .789 | .789 | .833 | .781 | .789 | 240 ms |
| Extended hybrid | .656 | .856 | .956 | .852 | .842 | .789 | 589 ms |
| Extended plain RRF | .656 | .856 | .956 | .852 | .842 | .789 | Replayed |
| Extended modality reservation | .722 | .856 | .956 | .897 | .876 | .789 | Replayed |

The extended corpus added a text file with an oversized line and a scanned PDF to the original eight. The index contained 17 evidence records and 16 points. It took 40.8 seconds for ten sources, or 0.245 sources per second. The final eight-file run with prepublication readback took 40.8 seconds, or 0.196 sources per second. Both used 2,889 MiB peak allocated GPU memory and 3,766 MiB reserved. The extended index process peaked at 3,793 MiB RSS and the final eight-file run at 3,498 MiB. These single runs include model loading.

The CPU MiniLM cross-encoder obtained .722 Recall@1, .856 Recall@4, .897 MRR and .876 nDCG on the extended set. It added 30.8 ms median scoring time and reached 2,655 MiB peak process RSS. Both reranking experiments improved shallow order without increasing four-hit coverage. They remain experiments. The original nine answerable cases favored the lexical boost over plain RRF at rank one (.481 versus .370). The existing fusion policy remains the default.

The named scan fallback recovered a previously missed PDF. A question naming only one file while asking implicitly about other sources can still restrict automatic and hybrid search too narrowly. The mixed question that names `relay.py` retrieved only that file. The expanded test's separate named-pair case recovered both named files.

### Live synthetic research

Gemini 3.1 Flash Lite received a newly generated blue square and a note with a closing time of 16:30. Each strategy returned both facts with supporting image and text references. All six citation occurrences resolved to the supplied packets and matched the generated sources. Retrieved, supplied and cited recall were each 1.0 for all three runs. The missing telephone number produced a correct abstention in two hops and two calls, taking 3.76 seconds. The provider received no existing mixed-corpus files in this live check.

| Strategy | Hops | Calls | Time | Outcome |
| --- | ---: | ---: | ---: | --- |
| Default | 2 | 3 | 4.42 s | Correct |
| Adaptive | 2 | 3 | 7.53 s | Correct after ambiguous-intent escalation |
| Single hop | 1 | 2 | 6.40 s | Correct |

These four requests consumed ten provider calls. The sample is too small to infer a strategy advantage. Citation support here was checked against the generated facts. Structural reference validation alone cannot establish semantic support. [Retrieval comparison commands](PROTOCOL.md#retrieval)

The offline Tern replay used the recorded plan and two insufficient drafts. Both versions made three scripted calls, retrieved and supplied the labeled page, and abstained with zero cited recall. The table was absent from both original drafts' inputs and present in both new inputs. The replay took 13.78 seconds on Part 1 and 11.09 seconds on the new index, including cold model loading. This measures evidence availability with fixed decisions.
