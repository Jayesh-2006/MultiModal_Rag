import json
from unittest.mock import Mock

import pytest
from google.genai.errors import ClientError
from langchain_core.messages import AIMessage

from multimodal_rag.core.config import Settings
from multimodal_rag.core.models import Evidence, Source
from multimodal_rag.research_engine.context import Packet
from multimodal_rag.research_engine.gemini import Gemini, GenerationError, InvalidModelOutput
from multimodal_rag.research_engine.models import Draft


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    gemini = Gemini(Settings())
    gemini._chat = Mock()
    return gemini


def test_multimodal_order(client):
    source = Source("pdf", "sample.pdf", ".pdf", "hash")
    packets = [
        Packet("E1", source, Evidence("page", "pdf", "page"), "", b"page"),
        Packet("E2", source, Evidence("table", "pdf", "table"), "values", b"crop"),
    ]
    client._chat.invoke.return_value = AIMessage(
        content='{"sufficient":false,"missing":"gap","claims":[],"follow_up":null}',
        response_metadata={"finish_reason": "STOP"},
    )
    assert client.generate("system", "question", packets, Draft).missing == "gap"
    messages, = client._chat.invoke.call_args.args
    parts = messages[1].content
    assert messages[0].content == "system" and parts[0]["text"] == "question"
    assert [json.loads(parts[i]["text"])["ref"] for i in (1, 3)] == ["E1", "E2"]
    assert parts[2]["image_url"].endswith("cGFnZQ==")
    assert parts[4]["image_url"].endswith("Y3JvcA==")
    assert client._chat.invoke.call_args.kwargs["http_options"]["retry_options"]["attempts"] == 1


@pytest.mark.parametrize("finish,content,error", [
    ("SAFETY", "", GenerationError), ("MAX_TOKENS", "{}", GenerationError),
    ("STOP", "invalid", InvalidModelOutput), ("STOP", "{}", InvalidModelOutput),
    ("STOP", '{"sufficient":"true","missing":"","claims":[],"follow_up":null}', InvalidModelOutput),
])
def test_invalid_response(client, finish, content, error):
    client._chat.invoke.return_value = AIMessage(content=content, response_metadata={"finish_reason": finish})
    with pytest.raises(error):
        client.generate("system", "question", [], Draft)
    assert client._chat.invoke.call_count == 1


def test_wrapped_rate_limit(client):
    def fail(*args, **kwargs):
        raise RuntimeError("provider") from ClientError(429, {"error": {"message": "quota"}})

    client._chat.invoke.side_effect = fail
    with pytest.raises(GenerationError, match="HTTP 429"):
        client.generate("system", "question", [], Draft)
    assert client._chat.invoke.call_count == 1
