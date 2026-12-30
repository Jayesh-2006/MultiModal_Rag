from pathlib import Path
import re
from typing import Callable

from ...core.models import Evidence, ParsedOutput, Source, SourceLocation, stable_id


def parse_text(path: str | Path, count: Callable[[str], int] = len, limit: int = 1600, *, source: Source | None = None) -> ParsedOutput:
    """Split at paragraphs and lines. Default budget counts characters conservatively."""
    if limit < 1:
        raise ValueError("Chunk budget must be positive")
    source = source or Source.from_path(path)
    with Path(path).open(encoding="utf-8", newline="") as file:
        text = file.read()
    line_offsets = [0]
    for line in text.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line))
    evidence = []
    start = 1
    lines = []
    heading = ""
    in_fence = False

    def emit(end):
        if lines and "".join(lines).strip():
            content = "".join(lines)
            evidence.append(Evidence(stable_id(source.id, f"lines:{start}:{end}"), source.id, "text", content,
                                     [SourceLocation(lines=(start, end))],
                                     metadata={"heading": heading, "offsets": [line_offsets[start - 1], line_offsets[end]]}))

    for number, line in enumerate(text.splitlines(keepends=True), 1):
        fence = line.lstrip().startswith(("```", "~~~")) and source.kind == ".md"
        heading_line = bool(re.match(r"^ {0,3}#{1,6}(?:\s|$)", line)) and not in_fence and source.kind == ".md"
        if not line.strip() and not in_fence:
            emit(number - 1)
            lines = []
            continue
        over_budget = count("".join(lines) + line) > limit
        if lines and (over_budget or heading_line):
            emit(number - 1)
            lines = []
        if heading_line:
            heading = line.strip()
        if fence:
            in_fence = not in_fence
        if count(line) > limit:
            if lines:
                emit(number - 1)
                lines = []
            offset = 0
            while offset < len(line):
                end = min(len(line), offset + limit)
                while end > offset and count(line[offset:end]) > limit:
                    end -= 1
                if end == offset:
                    raise ValueError("Budget cannot hold one input character")
                evidence.append(Evidence(
                    stable_id(source.id, f"line:{number}:{offset}:{end}"), source.id, "text",
                    line[offset:end], [SourceLocation(lines=(number, number))],
                    metadata={"heading": heading, "offsets": [line_offsets[number - 1] + offset,
                                                                line_offsets[number - 1] + end]},
                ))
                offset = end
            continue
        if not lines:
            start = number
        lines.append(line)
    emit(len(text.splitlines()))
    return ParsedOutput(source, evidence)
