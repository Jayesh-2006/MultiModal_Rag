from types import SimpleNamespace
from unittest.mock import Mock

from multimodal_rag.core.embeddings.text import TextEncoder
from multimodal_rag.core.models import Evidence, ParsedOutput, Source, SourceLocation
from multimodal_rag.indexing_engine.ingestion.text import parse_text
from multimodal_rag.indexing_engine.pipeline import IndexingPipeline


def test_oversized_text_and_table(tmp_path):
    class Tokenizer:
        def num_special_tokens_to_add(self):
            return 2

        def __call__(self, text, **kwargs):
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def encode(self, text, **kwargs):
            return [0] * (len(text) + 2)

    encoder = TextEncoder()
    encoder.model = SimpleNamespace(tokenizer=Tokenizer(), max_seq_length=12)
    pipeline = Mock(encoders=SimpleNamespace(text=encoder, code=encoder))
    path = tmp_path / "notes.md"
    raw = "# Title\r\n" + "a:b;" * 7 + "\r\nnext"
    path.write_bytes(raw.encode())
    parsed = parse_text(path)
    IndexingPipeline._fit_chunks(pipeline, parsed)
    assert "".join(item.content for item in parsed.evidence) == raw
    for item in parsed.evidence:
        start, end = item.metadata["offsets"]
        assert raw[start:end] == item.content
        assert item.metadata["heading"] == "# Title"
        assert len(item.content) <= 10
    source = Source("s", "ledger.pdf", ".pdf", "hash")
    table = Evidence("row", "s", "table", "a|" * 20, [SourceLocation(page=1)], "page")
    parsed = ParsedOutput(source, [table])
    IndexingPipeline._fit_chunks(pipeline, parsed)
    assert not table.metadata["embeddable"]
    assert "".join(item.content for item in parsed.evidence[1:]) == table.content
    assert all(item.parent_id == table.id and item.locations == table.locations for item in parsed.evidence[1:])
