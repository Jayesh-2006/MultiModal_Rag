from bisect import bisect_right
from pathlib import Path
import re

from ...core.models import Evidence, ParsedOutput, Source, SourceLocation, stable_id


def parse_code(path: str | Path, *, source: Source | None = None) -> ParsedOutput:
    from cocoindex.ops.text import RecursiveSplitter, detect_code_language

    source = source or Source.from_path(path)
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        text = file.read()
    language = detect_code_language(filename=str(path))
    line_starts = [match.end() for match in re.finditer(r"\r\n|\r|\n", text)]
    evidence = []
    for chunk in RecursiveSplitter().split(text, chunk_size=1500, min_chunk_size=350,
                                           chunk_overlap=100, language=language):
        start, end = chunk.start.char_offset, chunk.end.char_offset
        if not 0 <= start < end <= len(text) or text[start:end] != chunk.text:
            raise ValueError("Splitter returned invalid source offsets")
        evidence.append(Evidence(stable_id(source.id, f"code:{start}:{end}"), source.id, "code", chunk.text,
                                 [SourceLocation(lines=(bisect_right(line_starts, start) + 1,
                                                        bisect_right(line_starts, end - 1) + 1))],
                                 metadata={"language": language or "text", "offsets": [start, end]}))
    return ParsedOutput(source, evidence)
