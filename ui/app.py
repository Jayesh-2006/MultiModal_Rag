"""Local evidence browser for the existing RAGEngine SDK."""

import os
import re
from collections import Counter
from dataclasses import replace
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter
from uuid import uuid4

import streamlit as st
from PIL import Image
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from multimodal_rag import RAGEngine
from multimodal_rag.core.config import Settings
from multimodal_rag.core.models import Evidence, Source, SourceLocation, stable_id
from multimodal_rag.indexing_engine.ingestion.discovery import source_type
from multimodal_rag.indexing_engine.manifest import Manifest, ManifestEntry
from multimodal_rag.research_engine.gemini import GenerationError
from multimodal_rag.research_engine.models import ResearchResult, attach_citations
from multimodal_rag.retrieval_engine.models import SearchHit, SearchMode
from ui.citations import CitationGroup, group_citations
from ui.knowledge_bases import (
    DEMO_NAMESPACE, check_managed_path, delete_base, display_name, read_bases,
    uploads_path, write_bases,
)

DEMO_ROOT = Path("data/part55").absolute()
MODES: tuple[SearchMode, ...] = ("auto", "hybrid", "text", "sparse", "code", "visual")
QDRANT_ERRORS = (ResponseHandlingException, UnexpectedResponse)
QDRANT_HELP = "Check that the Qdrant service is running, then retry."


@st.cache_resource(show_spinner=False)
def runtime_lock():
    return Lock()


@st.cache_resource(show_spinner=False)
def shared_engine(_namespace: str) -> RAGEngine:
    # Initialize the shared encoders from the first active base, even if the demo was deleted.
    settings = replace(Settings.load(), data_root=str(DEMO_ROOT), namespace=_namespace)
    return RAGEngine(settings)


@st.cache_resource(show_spinner=False, max_entries=8)
def base_engine(namespace: str) -> RAGEngine:
    check_managed_path(DEMO_ROOT / "indexes" / namespace)
    return shared_engine(namespace).with_namespace(namespace)


def valid_name(name: str) -> bool:
    return (
        0 < len(name.encode("utf-8")) <= 220
        and not name.startswith(".")
        and name == name.strip()
        and not re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', name)
        and not PureWindowsPath(name).is_reserved()
        and source_type(Path(name)) is not None
    )


def matches_upload(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == path.parent.name


def save_upload(uploads: Path, name: str, data: bytes) -> Path:
    if not valid_name(name):
        raise ValueError("Choose a supported file with a valid filename.")
    if not data:
        raise ValueError("The file is empty.")
    path = uploads / sha256(data).hexdigest() / name
    check_managed_path(path)
    if path.exists():
        if not matches_upload(path):
            raise ValueError("A different file already occupies this managed upload path.")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".upload-", delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return path


def source_rows(engine: RAGEngine, uploads: Path) -> list[tuple[Path, ManifestEntry | None]]:
    check_managed_path(uploads)
    rows = {
        path: None for path in uploads.glob("*/*")
        if re.fullmatch(r"[0-9a-f]{64}", path.parent.name)
        and not path.parent.is_symlink() and not path.is_symlink()
        and path.is_file() and valid_name(path.name)
    }
    rows.update((Path(entry.source.path), entry) for entry in Manifest(engine.assets).entries.values())
    return sorted(rows.items(), key=lambda row: (row[0].name.casefold(), row[0]))


def redact(message: str) -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return message.replace(key, "[redacted]") if key else message


def show_error(action: str, error: Exception) -> None:
    if isinstance(error, QDRANT_ERRORS):
        detail = QDRANT_HELP
    elif isinstance(error, GenerationError):
        detail = str(error)
    else:
        detail = f"{type(error).__name__}. Check the local storage and Docker services, then retry."
    st.error(redact(f"{action} failed. {detail}"))


def clear_results() -> None:
    st.session_state.pop("search_result", None)
    st.session_state.pop("research_result", None)


def choose_base() -> str | None:
    bases = read_bases(DEMO_ROOT)
    names = {
        key: row["name"] + (" (deletion pending)" if row["deleting"] else "")
        for key, row in bases.items() if not row.get("deleted")
    }
    if selected := st.session_state.pop("next_base", None):
        st.session_state.active_base = selected
    if st.session_state.get("active_base") not in names:
        st.session_state.active_base = next(iter(names), None)
    namespace = st.selectbox("Knowledge base", list(names), index=0 if names else None,
                             format_func=names.__getitem__, key="active_base",
                             placeholder="Create a knowledge base to get started")
    if st.session_state.get("last_base") != namespace:
        clear_results()
        st.session_state.last_base = namespace
        st.session_state.pop("removed_source", None)
    if notice := st.session_state.pop("base_notice", None):
        st.success(notice)

    with st.expander("Manage knowledge bases"):
        with st.form("create-base", clear_on_submit=True):
            name = st.text_input("New knowledge base name", max_chars=64)
            if st.form_submit_button("Create knowledge base"):
                try:
                    name = display_name(name, bases)
                    key = f"kb_{uuid4().hex}"
                    bases[key] = {"name": name, "deleting": False}
                    write_bases(DEMO_ROOT, bases)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.next_base = key
                    st.session_state.base_notice = f"Created {name}"
                    st.rerun()

        if namespace is not None:
            row = bases[namespace]
            if namespace != DEMO_NAMESPACE and not row["deleting"]:
                with st.form(f"rename-{namespace}"):
                    name = st.text_input("Knowledge base name", value=row["name"], max_chars=64)
                    if st.form_submit_button("Rename knowledge base"):
                        try:
                            row["name"] = display_name(name, bases, namespace)
                            write_bases(DEMO_ROOT, bases)
                        except ValueError as error:
                            st.error(str(error))
                        else:
                            st.session_state.base_notice = f"Renamed to {row['name']}"
                            st.rerun()
            with st.form(f"delete-{namespace}", clear_on_submit=True):
                confirm = st.checkbox(f"Permanently delete {row['name']} and its indexed files")
                if st.form_submit_button("Delete knowledge base", type="secondary"):
                    if not confirm:
                        st.warning("Confirm deletion before continuing.")
                    else:
                        clear_results()
                        try:
                            delete_base(DEMO_ROOT, namespace, bases, Settings.load().qdrant_url)
                        except Exception as error:
                            show_error("Knowledge base deletion", error)
                        else:
                            base_engine.clear(namespace)
                            st.session_state.next_base = next((key for key in names if key != namespace), None)
                            st.session_state.base_notice = f"Deleted {row['name']}"
                            st.rerun()

            if row["deleting"]:
                st.warning("Deletion is incomplete. Confirm deletion again to retry.")
                return None
    return namespace


def knowledge_base(engine: RAGEngine, namespace: str) -> tuple[int, tuple[str, ...] | None]:
    uploads_directory = uploads_path(DEMO_ROOT, namespace)
    with st.form(f"upload-{namespace}"):
        uploads = st.file_uploader(
            "Upload files", accept_multiple_files=True,
            help="PDF, Markdown, plain text, source code, PNG, JPEG and WebP.",
        )
        upload = st.form_submit_button("Index files", width="stretch")
    if upload:
        if not uploads:
            st.warning("Choose at least one file to index.")
        else:
            progress = st.progress(0, text="Preparing uploads…")
            for number, file in enumerate(uploads, 1):
                progress.progress((number - 1) / len(uploads), text=f"Indexing {file.name}")
                try:
                    path = save_upload(uploads_directory, file.name, file.getvalue())
                    result = engine.index(path)
                    if result.indexed or result.failures:
                        clear_results()
                except ValueError as error:
                    st.error(redact(f"{file.name} · {error}"))
                except Exception as error:
                    show_error("Indexing", error)
                else:
                    if result.failures:
                        for failure in result.failures.values():
                            st.error(redact(failure))
                    elif result.skipped:
                        st.info(f"{file.name} is already indexed.")
                    elif result.indexed:
                        st.success(f"Indexed {file.name}")
                progress.progress(number / len(uploads), text=f"Processed {number} of {len(uploads)}")

    try:
        rows = source_rows(engine, uploads_directory)
        stats = engine.stats()
    except Exception as error:
        show_error("Reading index", error)
        return 0, None

    if notice := st.session_state.pop("removed_source", None):
        st.success(f"Removed {notice}")
    cols = st.columns(2)
    cols[0].metric("Indexed", stats["indexed"])
    cols[1].metric("Evidence", stats["evidence"])
    if stats["pending"] or stats["removing"]:
        st.caption(f"{stats['pending']} pending · {stats['removing']} removing")
    if not rows:
        st.caption("No uploaded sources yet.")
        return stats["indexed"], None

    st.subheader("Sources")
    names = Counter(path.name for path, _ in rows)
    labels = {
        path: f"{path.name} · {entry.source.id[:8] if entry else path.parent.name[:8]}"
        if names[path.name] > 1 else path.name
        for path, entry in rows
    }
    options = {entry.source.id: labels[path] for path, entry in rows if entry and entry.status == "indexed"}
    selected = st.multiselect(
        "Focus on sources", list(options), format_func=options.__getitem__, key=f"sources-{namespace}",
        placeholder="All indexed sources", on_change=clear_results,
    )
    for path, entry in rows:
        kind = source_type(path)
        status = entry.status if entry else "not indexed"
        managed = path.parent.parent == uploads_directory and bool(re.fullmatch(r"[0-9a-f]{64}", path.parent.name))
        with st.expander(f"{labels[path]} · {kind} · {status}"):
            if status in {"not indexed", "pending"}:
                st.caption("Upload the same file and select Index files to retry.")
            if st.button(
                "Remove source", key=f"remove-{path}",
                help="Remove its index records and delete this managed upload copy.",
            ):
                try:
                    with st.spinner(f"Removing {path.name}…"):
                        if managed:
                            check_managed_path(path)
                            if path.exists() and not matches_upload(path):
                                raise ValueError("The managed upload has changed.")
                        engine.remove(path)
                        if managed:
                            path.unlink(missing_ok=True)
                except Exception as error:
                    clear_results()
                    show_error("Source removal", error)
                else:
                    st.session_state.removed_source = path.name
                    clear_results()
                    st.rerun()
    return stats["indexed"], tuple(selected) if selected else None


def locations(items: list[SourceLocation] | tuple[SourceLocation, ...]) -> str:
    labels = []
    for item in items:
        if item.page is not None:
            labels.append(f"Page {item.page}")
        if item.lines:
            first, last = item.lines
            labels.append(f"Line {first}" if first == last else f"Lines {first}–{last}")
    return " · ".join(dict.fromkeys(labels))


def show_image(engine: RAGEngine, asset: str, caption: str, alt: str) -> None:
    try:
        st.image(engine.assets.read(asset), caption=caption, alt=alt, width="content")
    except (OSError, ValueError):
        st.caption("The stored image is unavailable. Rerun the query if the index has changed.")


def show_evidence(engine: RAGEngine, file: str, item: Evidence, page: Evidence | None = None) -> None:
    if item.content:
        if item.kind == "code":
            language = item.metadata.get("language", "text").lower()
            language = {"c++": "cpp", "c#": "csharp", "plaintext": "text"}.get(language, language)
            st.code(item.content, language=language)
        else:
            # Evidence previews load images through the SDK's stored asset references.
            st.markdown(item.content.replace("![", "!&#91;"))
    if item.asset:
        caption = {"table": "Stored table crop", "figure": "Stored region crop",
                   "page": "Stored page render", "image": "Stored image"}.get(item.kind, "Stored asset")
        provenance = " · ".join(filter(None, (file, locations(item.locations))))
        show_image(engine, item.asset, caption, f"{item.kind.title()} evidence from {provenance}")
    if page and page.asset and page.asset != item.asset:
        with st.expander("Full page"):
            show_image(engine, page.asset, "Stored page render", f"{file} · {locations(page.locations)}")


def show_search_hit(engine: RAGEngine, rank: int, hit: SearchHit) -> None:
    with st.container(border=True):
        file = Path(hit.source.path).name
        st.subheader(f"{rank}. {file}")
        location = locations(hit.evidence.locations or (hit.page.locations if hit.page else []))
        st.caption(" · ".join(filter(None, (hit.evidence.kind.title(), location))))
        show_evidence(engine, file, hit.evidence, hit.page)
        st.caption(f"Routes · {', '.join(hit.matches)}")
        with st.expander("Ranking scores"):
            st.caption(
                f"Fusion {hit.fusion_score:.5f} · Ranking {hit.rerank_score:.5f}"
                f" · Term coverage {hit.term_coverage:.2%}"
            )
            for route, match in hit.matches.items():
                st.text(f"{route} · rank {match.rank} · raw score {match.score:.5g}")


def search_tab(engine: RAGEngine, indexed: int, source_ids: tuple[str, ...] | None) -> None:
    with st.form("search"):
        query = st.text_input("Search query")
        mode_col, count_col = st.columns([2, 1])
        mode = mode_col.selectbox("Search mode", MODES, format_func=str.title)
        limit = count_col.number_input("Results", 1, 30, 5)
        run = st.form_submit_button("Search", type="primary", disabled=not indexed)
    if run:
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            try:
                with st.spinner("Retrieving evidence…"):
                    started = perf_counter()
                    hits = engine.search(query, mode=mode, limit=limit, source_ids=source_ids)
                    elapsed = perf_counter() - started
                st.session_state.search_result = (query.strip(), mode, hits, elapsed)
            except Exception as error:
                show_error("Search", error)

    if previous := st.session_state.get("search_result"):
        query, mode, hits, elapsed = previous
        st.caption(f"{mode.title()} · {len(hits)} results · {elapsed:.2f} s")
        st.text(query)
        if not hits:
            st.info("No evidence matched this search. Try another query or search mode.")
        for rank, hit in enumerate(hits, 1):
            show_search_hit(engine, rank, hit)


def show_trace(result: ResearchResult, evidence: dict[str, tuple[Source, Evidence]]) -> None:
    with st.expander("Execution trace"):
        st.text(f"Retrieval hops · {len(result.hops)}")
        st.text(f"Gemini calls · {result.calls}")
        if diagnostics := result.diagnostics:
            st.text(f"Planning calls · {diagnostics.planning_calls}")
            st.text(f"Execution latency · {diagnostics.total_seconds:.2f} s")
            st.text(f"Text packets · {diagnostics.text_packets}    Images · {diagnostics.images}")
        for number, hop in enumerate(result.hops, 1):
            st.markdown(f"**Hop {number}**")
            st.text(hop.query)
            st.text(f"Requested routes · {', '.join(hop.requested_routes) or 'None'}")
            st.text(f"Executed routes · {', '.join(hop.routes) or 'None'}")
            if hop.mode:
                st.text(f"Fallback mode · {hop.mode}")
            if hop.fallback_reason:
                st.text(f"Fallback reason · {hop.fallback_reason}")
            st.caption(f"Retrieved {len(hop.retrieved_ids)} · Selected {len(hop.selected_ids)} · "
                       f"Packed {len(hop.evidence_ids)}")
            selected, packed = set(hop.selected_ids), set(hop.evidence_ids)
            unique = Counter(hop.retrieved_ids) - Counter(hop.duplicate_ids)
            skipped = [key for key in unique if key not in selected]
            for label, keys in (
                ("Packed", hop.evidence_ids), ("Budget limit", [key for key in hop.selected_ids if key not in packed]),
                ("Representation selection", skipped), ("Duplicate", hop.duplicate_ids),
            ):
                if not keys:
                    continue
                lines = []
                for key in dict.fromkeys(keys):
                    if key in evidence:
                        source, item = evidence[key]
                        lines.append(" · ".join(filter(None, (Path(source.path).name, item.kind,
                                                             locations(item.locations), key))))
                    else:
                        lines.append(key)
                with st.expander(f"{label} · {len(keys)}"):
                    st.text("\n".join(lines))


def markdown_label(label: str) -> str:
    return re.sub(r"([\\\[\]`*_~<>&!])", r"\\\1", label)


def research_evidence(engine: RAGEngine, result: ResearchResult) -> dict[str, tuple[Source, Evidence]]:
    wanted = {key for hop in result.hops for key in hop.retrieved_ids}
    supplied = {key for hop in result.hops for key in hop.evidence_ids}
    wanted.update(supplied)
    wanted.update(c.evidence_id for claim in result.claims for c in claim.citations)
    if not wanted:
        return {}
    previews = {}
    for entry in Manifest(engine.assets).entries.values():
        if entry.status != "indexed":
            continue
        for key in wanted.intersection(entry.evidence):
            item = engine.assets.read_evidence(entry.evidence[key])
            previews[key] = (entry.source, item)
            if key not in supplied:
                continue
            for location in item.locations:
                if location.page is None:
                    continue
                page_id = stable_id(entry.source.id, f"page:{location.page}")
                if page_id in entry.evidence and page_id not in previews:
                    previews[page_id] = (entry.source, engine.assets.read_evidence(entry.evidence[page_id]))
    return previews


def show_cited_region(engine: RAGEngine, file: str, item: Evidence, page: Evidence, number: int) -> None:
    if item.asset or not page.asset:
        return
    regions = [loc.bounds for loc in item.locations if loc.bounds and loc.page == number]
    if not regions:
        return
    try:
        with Image.open(BytesIO(engine.assets.read(page.asset))) as image:
            for x0, y0, x1, y1 in dict.fromkeys(regions):
                box = tuple(round(value * size) for value, size in zip(
                    (x0, y0, x1, y1), (image.width, image.height, image.width, image.height),
                ))
                if box[0] < box[2] and box[1] < box[3]:
                    st.image(image.crop(box), caption="Indexed PDF region", width="content",
                             alt=f"Cited region in {file} · {locations(page.locations)}")
    except (OSError, ValueError):
        st.caption("The stored PDF region is unavailable.")


def show_citation_group(
    engine: RAGEngine, group: CitationGroup, evidence: dict[str, tuple[Source, Evidence]],
) -> None:
    first = next(iter(group.citations.values()))
    file = Path(first.source.path).name
    label = locations(first.locations) or first.kind.title()
    if group.page is not None:
        label = f"Page {group.page}"
    st.subheader(f"[{group.number}] {label}", anchor=f"cited-{group.number}")
    with st.expander(f"View evidence · {label}", key=f"preview-{group.number}", on_change="rerun") as preview:
        if not preview.open:
            return
        page_record = None
        if group.page is not None:
            page_record = evidence.get(stable_id(first.source.id, f"page:{group.page}"))
        for key, citation in group.citations.items():
            if record := evidence.get(key):
                item = record[1]
                show_evidence(engine, file, item)
                if page_record and group.page is not None:
                    show_cited_region(engine, file, item, page_record[1], group.page)
            elif citation.asset:
                show_image(engine, citation.asset, "Cited asset", f"Evidence from {file} · {label}")
            else:
                st.caption("The indexed evidence preview is unavailable.")
        if page_record and page_record[1].asset and page_record[1].id not in group.citations:
            with st.expander("Full PDF page"):
                show_image(engine, page_record[1].asset, "Stored page render", f"{file} · {label}")


def show_research(
    engine: RAGEngine, result: ResearchResult, evidence: dict[str, tuple[Source, Evidence]],
) -> None:
    blocks, groups = group_citations(result.claims)
    st.subheader("Answer")
    if result.abstained:
        st.warning(result.answer)
    else:
        for claim, numbers in zip(result.claims, blocks, strict=True):
            links = " ".join(f"[\\[{number}\\]](#cited-{number})" for number in numbers)
            st.markdown(attach_citations(claim.text.replace("![", "!&#91;"), links))

    supplied = dict.fromkeys(evidence_id for hop in result.hops for evidence_id in hop.evidence_ids)
    citations = {key for group in groups for key in group.citations}
    documents: dict[str, list[CitationGroup]] = {}
    for group in groups:
        source = next(iter(group.citations.values())).source
        documents.setdefault(source.id, []).append(group)
    if documents:
        st.subheader("Cited sources")
    for document in documents.values():
        source = next(iter(document[0].citations.values())).source
        st.subheader(markdown_label(Path(source.path).name))
        for group in document:
            show_citation_group(engine, group, evidence)
    remaining = [evidence_id for evidence_id in supplied if evidence_id not in citations and evidence_id in evidence]
    if remaining:
        with st.expander("Additional evidence from retrieval"):
            for evidence_id in remaining:
                source, item = evidence[evidence_id]
                file = Path(source.path).name
                st.text(" · ".join(filter(None, (file, item.kind.title(), locations(item.locations)))))
                show_evidence(engine, file, item)
    show_trace(result, evidence)


def research_tab(engine: RAGEngine, indexed: int, source_ids: tuple[str, ...] | None) -> None:
    if not os.getenv("GEMINI_API_KEY", "").strip():
        st.info("Research requires GEMINI_API_KEY in the Compose environment. Search is available without it.")
    with st.form("research"):
        question = st.text_area("Research question", max_chars=512, height=100)
        run = st.form_submit_button("Run research", type="primary", disabled=not indexed)
    if run:
        if not question.strip():
            st.warning("Enter a research question.")
        else:
            try:
                with st.spinner("Researching and checking citations…"):
                    result = engine.research(question, source_ids=source_ids)
                    evidence = research_evidence(engine, result)
                st.session_state.research_result = (question.strip(), result, evidence)
            except Exception as error:
                show_error("Research", error)

    if previous := st.session_state.get("research_result"):
        question, result, evidence = previous
        st.text(question)
        show_research(engine, result, evidence)


def main() -> None:
    st.set_page_config(page_title="Multimodal RAG", layout="wide", initial_sidebar_state="expanded")
    st.title("Multimodal RAG")
    st.caption("Search indexed documents, code and images, or ask a question and inspect the cited evidence.")
    # Serialize catalog changes and SDK operations across all Streamlit sessions.
    with runtime_lock():
        with st.sidebar:
            try:
                namespace = choose_base()
                if namespace is None:
                    return
                engine = base_engine(namespace)
            except Exception as error:
                show_error("Opening the knowledge base", error)
                return
            indexed, source_ids = knowledge_base(engine, namespace)
        if not indexed:
            st.info("Index a file in the selected knowledge base to start.")
        search, research = st.tabs(["Search", "Research"])
        with search:
            search_tab(engine, indexed, source_ids)
        with research:
            research_tab(engine, indexed, source_ids)


if __name__ == "__main__":
    main()
