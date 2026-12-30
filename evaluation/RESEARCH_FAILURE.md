# Document research and PDF citation incident

This report describes a historical incident and the fixes tested at the time. The current SDK uses Gemini planning. The adaptive runs below refer to an earlier implementation. See the [research example](../README.md#ask-a-question-with-citations) for the current API.

The Streamlit incident was reported with three retrieval hops, three Gemini calls and 13.12 seconds. The user removed the private PDF. The demo manifest and upload inventory had seven other sources, and a count-only Qdrant check found no points outside those registered sources in any of the three collections. The Streamlit process log had no Gemini draft, and the UI retained its structured research result in session state. Extraction and the rejected draft for the private run cannot be audited.

## Reproduction

The isolated comparison used the project's mixed demo files, a deliberately similar but unrelated project handbook, one born-digital PDF with consecutive headings, and one image-only PDF indexed with OCR disabled. Both versions used their own filesystem and Qdrant namespace, the existing Compose images, and the configured Gemini model. Research ran after warming all search encoders. Timings are individual SDK runs and include provider time.

Docling emitted the parent heading “Projects,” the subheading “Aurora Queue” and its scheduler description, then “Marigold Maps” and its description of an offline tile cache. The old parser stored five text chunks and a page render. Qdrant had both dense and sparse vectors for all five chunks, including the two substantive project chunks. The scan produced no text elements and had one visual point. This demonstrates both successful extraction followed by a chunking failure and the separate case of visual-only evidence.

## What failed

- The PDF parser flushed on every Docling section heading. Consecutive headings produced a standalone “Projects” chunk. For the implicit question, it was the best resume chunk for dense text and BM25. Its BM25 rank was 2 across the corpus and its score was 2.340. Neither project description contains the query term “projects.” The distractor handbook contained several query terms and ranked first on both text routes. Within the PDF page, search retained a single match per route and selected one region. Even when a route returned both descriptions as candidates, their page key was already occupied.
- Qdrant already applied a source-ID filter. Search filled that filter with every committed source supporting the route. The research planner had a query, evidence kind and routes per requirement, with no dedicated source constraint. The filename went into the embedding and BM25 query, and its tokens also affected hybrid term coverage. The named query promoted the resume contact chunk to dense rank 1 at 0.692. Hybrid fused votes at page level and surfaced that contact region alongside unrelated pages and files. An exact filename had no authority over the candidate pool.
- On the first adaptive attempt, no project descriptions reached Gemini because only one region per PDF page was supplied. The visual hop then supplied the relevant 62,346-byte page render. The rejected draft cited that render alone and correctly named both projects. Default Gemini also cited the correct render and was rejected. The scan run under default Gemini reached the equivalent failure with its 88,618-byte render. The validator registered PDF image packets as visual and potentially tabular evidence but did not count them as document evidence. The document requirement came from the original plan, even when a follow-up used the visual route. Replaying the same captured draft and PDF packet isolated this validator failure.
- The implicit adaptive run supplied four packets in hop one and eight by hop two, below the 12-packet cap. The relevant image fit within both image limits. Selecting one representative region per page left out the prose. In the scan run, the first full-hybrid search also ranked the target below the four-hit cut, although visual-only search ranked it first.

## Changes

- The PDF parser keeps consecutive headings with the first following body text where the existing page and character limits allow. The PDF-only indexing revision changes so a normal `index()` or `sync()` call with available originals rebuilds affected PDF records. Other formats keep their current indexing revision.
- SDK search and research hops resolve exact indexed paths and unambiguous basenames against the committed manifest. Resolved file references restrict the existing Qdrant source filter, and the remaining query terms drive ranking. A single-requirement research plan keeps a single source explicitly named in the original question through rewrites. Individual requirements and follow-ups can scope their own queries by filename. A scan with only a visual index can use that route for a document requirement.
- Page rank still uses one vote per route. Region selection can also consider lower-ranked matches from the same page so that a PDF's top dense chunk does not hide a more topical region already returned by that route.
- Research gives Gemini up to two following text regions from a selected PDF text chunk's page, in parser order, when the existing packet and character budgets allow. Primary evidence and image packets are packed first. Every additional region retains its own evidence ID and provenance.
- Document requirements can be fulfilled by a cited PDF page whose image was supplied to Gemini. References must still resolve to supplied packets. Code still requires code evidence, and standalone images cannot fill the document obligation. Gemini assesses whether the cited content semantically supports the claim. The structural validator checks reference validity and evidence compatibility.

## Independent search comparison

Search used four hits per query. “Heading” means the bare “Projects” chunk. “Section” means the chunk containing “Projects,” “Aurora Queue,” and its scheduler description. A visual PDF hit can expose the render alongside its representative text.

| Query | Mode | Before | After |
| --- | --- | --- | --- |
| Implicit resume | Text | Resume #3, heading | Resume #3, section |
| Implicit resume | Sparse | Resume #2, heading | Resume #3, section |
| Implicit resume | Visual | Resume #1, heading and page render | Resume #1, section and page render |
| Implicit resume | Hybrid | Resume #1, heading and page render | Resume #1, section and page render |
| Named resume | Text | Resume #1, contact region, plus unrelated hits | Only the resume, section |
| Named resume | Sparse | Resume #2, heading, plus unrelated hits | Only the resume, section |
| Named resume | Visual | Resume #1, heading and page render, plus unrelated hits | Only the resume, section and page render |
| Named resume | Hybrid | Resume #1, contact region and page render, plus unrelated hits | Only the resume, section and page render |
| Named scan | Text and sparse | Unrelated hits only | No hits |
| Named scan | Visual | Scan #1 alongside unrelated hits | Only the scan, page render |
| Named scan | Hybrid | Scan absent from top four | Only the scan, page render |

## Live research comparison

T, S and V denote text, sparse and visual. Reference numbers belong to the specific Gemini request. These PDF citations resolve to page 1.

| Question and strategy | Before | After |
| --- | --- | --- |
| “Which projects are present on the resume?” · default Gemini | T+S+V · 1 hop, 2 calls, 8.93 s. Gemini named Aurora Queue and Marigold Maps from the PDF render at E2. Validation rejected the draft. | T+S · 1 hop, 2 calls, 6.88 s. Aurora Queue and Marigold Maps, cited to two bounded PDF text regions at E2 and E5. |
| Same question · adaptive | T+S → V → T+S+V · 3 hops, 3 calls, 13.67 s. The first draft asked for the names. The second named both projects using the PDF render at E5. Validation rejected that draft, and replanning added no packets. | T+S · 1 hop, 1 call, 4.68 s. Aurora Queue and Marigold Maps, cited to E2 and E5. Local intent agreed on a direct document question both times. |
| Projects in `Field_Portfolio.pdf` · default Gemini | T+S+V → T+S+V · 2 hops, 3 calls, 17.47 s. Gemini named Cedar Beacon and Quartz Survey from E8 after the retry. Validation rejected the PDF render. | V · 1 hop, 2 calls, 19.31 s. Cedar Beacon and Quartz Survey from the scan at E1. The planner took 16.09 s in this run. |
| Same scan · adaptive | T+S → T+S · 2 hops, 2 calls, 10.82 s. Planning ran after an uncertain local prediction. The target page was absent. | V · 1 hop, 2 calls, 3.74 s. The local prediction again escalated. The scoped search fell back from T+S to V and Gemini cited the scan at E1. |

After the fix, both strategies got the born-digital PDF's project descriptions on the first hop without using an image. Four primary packets were followed by the second project and the education chunk. The unrelated handbook still appeared on the implicit search. Gemini cited only the two project packets. The named scan supplied a single packet with no extracted text and an 88,618-byte page render.

## Additional verification

| Question | Observed answer and citation | Routes | Hops / calls / time |
| --- | --- | --- | --- |
| Which projects are present in the named born-digital PDF? | Aurora Queue and Marigold Maps, E1 and E2, both text regions on page 1 | T+S | 1 / 2 / 16.90 s |
| Where does `handbook.md` say the dispatcher logs anomalies? | Amber Ledger, E1 at line 3 of the named Markdown file | T+S | 1 / 2 / 4.77 s |
| At what queue depth does `relay.py` first request a reserve? | 37, E1 at lines 1–4 of the named code file | code+code_sparse | 1 / 2 / 5.76 s |
| What is the dispatcher telephone number according to `handbook.md`? | Abstained. The named source contains no telephone number. | T+S → T+S | 2 / 2 / 6.29 s |
| What is the leftmost relay in the Juniper wiring sheet? | Oriel, E1 from `wiring.png` | V | 1 / 2 / 8.07 s |
| What published capacity does `capacity.pdf` list for Tern? | 54 crates, E2 from the page 1 render of the named PDF | T+S → T+S+V | 2 / 3 / 7.59 s |
| Does the reserve carrier have at least the threshold in `relay.py`? | Yes. Sable from `wiring.png` E1, 72 crates from `capacity.pdf` page 1 E2, and 37 from `relay.py` lines 1–4 E6 | V → code+code_sparse | 2 / 3 / 17.01 s |

All 11 existing Compose tests passed. Focused checks exercised exact and ambiguous filenames, filename boundaries, multiple source names, packet priority at capacity, unknown references, a missing PDF image, a standalone image cited for document evidence and a PDF page cited for code. The same captured Gemini draft failed under the old validator and passed under the revised validator with the original page bytes. Reindexing the older synthetic PDF rebuilt it once, kept its page ID and removed the superseded heading's Qdrant point. The next index call skipped the unchanged source.

## Limits

Exact names scope retrieval when they resolve unambiguously. Implicit source descriptions still rely on retrieval and planning. Duplicate basenames require a full indexed path to force scope. Search returns one representative hit per PDF page. Research considers matched regions across searches and can include up to two following text regions from the same page. A page render can supply both a passage and its figure when a single representation is sufficient. Longer sections and unusual layout order can still leave relevant evidence out, and explicit text or sparse search cannot read image-only pages. Gemini drafts, route selections and latency vary between runs. The private report and the synthetic replay establish similar observed symptoms, with no direct evidence of the private draft or its indexed chunks.
