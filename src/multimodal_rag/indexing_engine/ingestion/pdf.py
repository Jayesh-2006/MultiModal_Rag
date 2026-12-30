"""Docling PDF evidence with page renders and layout provenance."""

import textwrap
from pathlib import Path

from ...core.models import Evidence, ImageArtifact, ParsedOutput, Source, SourceLocation, stable_id
from .image import png_bytes


def parse_pdf(path: str | Path, *, ocr: bool = False, chunk_chars: int = 1600, source: Source | None = None) -> ParsedOutput:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import PictureItem, TableItem

    if chunk_chars < 1:
        raise ValueError("Chunk budget must be positive")
    options = PdfPipelineOptions()
    options.do_ocr = ocr
    options.generate_page_images = True
    options.generate_picture_images = True
    options.images_scale = 1.5
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    conversion = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    ).convert(path)
    if conversion.status != ConversionStatus.SUCCESS:
        raise ValueError(f"PDF conversion failed or incomplete: {conversion.status}")
    document = conversion.document
    if not document.pages:
        raise ValueError("PDF conversion returned no pages")
    source = source or Source.from_path(path)
    evidence: list[Evidence] = []
    artifacts: list[ImageArtifact] = []

    def region(page_number, box):
        page = document.pages[page_number]
        top_left = box.to_top_left_origin(page_height=page.size.height)
        return SourceLocation(page=page_number, bounds=(
            top_left.l / page.size.width, top_left.t / page.size.height,
            top_left.r / page.size.width, top_left.b / page.size.height,
        ))

    for number, page in document.pages.items():
        page_item = Evidence(stable_id(source.id, f"page:{number}"), source.id, "page",
                             locations=[SourceLocation(page=number)])
        evidence.append(page_item)
        if page.image and page.image.pil_image:
            artifacts.append(ImageArtifact(page_item.id, "page", png_bytes(page.image.pil_image)))

    pending: list[Evidence] = []
    heading = ""

    def flush_text():
        if not pending:
            return
        first, last = pending[0], pending[-1]
        evidence.append(Evidence(
            stable_id(source.id, f"text:{first.id}:{last.id}"), source.id, "text",
            "\n".join(item.content or "" for item in pending),
            [location for item in pending for location in item.locations],
            first.parent_id,
            metadata={"labels": [item.metadata["label"] for item in pending], "heading": heading},
        ))
        pending.clear()

    for index, (element, _) in enumerate(document.iterate_items()):
        locations = [region(prov.page_no, prov.bbox) for prov in getattr(element, "prov", [])]
        page_id = stable_id(source.id, f"page:{locations[0].page}") if locations else None
        label = str(element.label)
        item_id = stable_id(source.id, f"item:{index}")

        if isinstance(element, (TableItem, PictureItem)):
            flush_text()
            kind = "table" if isinstance(element, TableItem) else "figure"
            content = element.export_to_markdown(doc=document) if kind == "table" else element.caption_text(document)
            metadata = {"label": label, "heading": heading}
            if kind == "table":
                metadata["table"] = element.data.model_dump(mode="json")
                metadata["embeddable"] = len(content) <= chunk_chars
            item = Evidence(item_id, source.id, kind, content, locations, page_id, metadata=metadata)
            evidence.append(item)
            image = element.get_image(document)
            if image:
                artifacts.append(ImageArtifact(item.id, "crop", png_bytes(image)))

            if kind == "table" and len(content) > chunk_chars and element.data.grid:
                rows = element.data.grid
                header_count = 0
                for row in rows:
                    if not any(cell.column_header for cell in row):
                        break
                    header_count += 1
                if header_count == len(rows):
                    header_count = 0
                header_lines = ["| " + " | ".join(cell.text for cell in row) + " |"
                                for row in rows[:header_count]]
                if header_lines:
                    header_lines.append("|" + "---|" * len(rows[0]))
                group: list[tuple[int, list]] = []

                def emit_rows():
                    if not group:
                        return
                    row_lines = ["| " + " | ".join(cell.text for cell in row) + " |" for _, row in group]
                    row_locations = []
                    for _, row in group:
                        for cell in row:
                            if cell.bbox is not None and locations:
                                row_locations.append(region(locations[0].page, cell.bbox))
                    first_row, last_row = group[0][0], group[-1][0]
                    evidence.append(Evidence(
                        stable_id(source.id, f"table:{index}:{first_row}:{last_row}"), source.id,
                        "table", "\n".join([*header_lines, *row_lines]),
                        row_locations or locations, item.id,
                        metadata={"row_start": first_row + 1, "row_end": last_row + 1,
                                  "table_id": item.id, "repeated_header": bool(header_lines), "heading": heading},
                    ))
                    group.clear()

                for row_number, row in enumerate(rows[header_count:], header_count):
                    row_text = "| " + " | ".join(cell.text for cell in row) + " |"
                    size = sum(map(len, header_lines)) + sum(
                        len("| " + " | ".join(cell.text for cell in cells) + " |") for _, cells in group
                    )
                    if group and size + len(row_text) > chunk_chars:
                        emit_rows()
                    group.append((row_number, row))
                emit_rows()
            continue

        content = getattr(element, "text", None)
        if not content:
            continue
        # Docling may emit consecutive headings for a section and its first subsection.
        # Keep them pending until there is body text, subject to the page and size limits.
        is_heading = label in {"section_header", "title"}
        if is_heading and any(item.metadata["label"] not in {"section_header", "title"} for item in pending):
            flush_text()
        if is_heading:
            heading = content
        for part_number, part in enumerate(textwrap.wrap(content, width=chunk_chars, break_long_words=False,
                                             break_on_hyphens=False, replace_whitespace=False,
                                             drop_whitespace=False) or [content]):
            item = Evidence(stable_id(item_id, f"part:{part_number}"), source.id, "text", part, locations,
                            page_id, metadata={"label": label})
            size = sum(len(entry.content or "") + 1 for entry in pending)
            if pending and (size + len(part) > chunk_chars or pending[-1].parent_id != page_id):
                flush_text()
            pending.append(item)
    flush_text()
    if not artifacts and not any(item.content and item.content.strip() for item in evidence):
        raise ValueError("PDF conversion returned no usable evidence")
    return ParsedOutput(source, evidence, artifacts)
