"""Gemini chat integration for typed, multimodal responses."""
from base64 import b64encode
import json
from math import isfinite
import os
from pathlib import Path
import re

from google.genai.errors import APIError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from ..core.config import Settings
from .context import Packet


class GenerationError(RuntimeError):
    """Configuration, provider or response failure, distinct from lack of evidence."""


class InvalidModelOutput(GenerationError):
    """Gemini completed the request but returned content outside the requested schema."""


def _parts(prompt: str, packets: list[Packet]) -> list[dict]:
    parts = [{"type": "text", "text": prompt}]
    for p in packets:
        item = p.evidence
        header = {
            "ref": p.ref, "source_id": p.source.id, "file": Path(p.source.path).name,
            "kind": item.kind, "text": p.text, "image_follows": bool(p.image),
        }
        if item.locations:
            loc = item.locations[0]
            header.update(page=loc.page, lines=loc.lines)
        parts.append({"type": "text", "text": json.dumps(header, ensure_ascii=False)})
        if p.image:
            parts.append({"type": "image_url", "image_url": "data:image/png;base64," + b64encode(p.image).decode()})
    return parts


class Gemini:
    def __init__(self, settings: Settings):
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise GenerationError("Set GEMINI_API_KEY to use research() with Gemini")
        self.model = os.getenv("GEMINI_MODEL") or settings.gemini_model
        self.timeout = settings.gemini_timeout
        self.tokens = settings.gemini_max_output_tokens
        if not re.fullmatch(r"[A-Za-z0-9._-]+", self.model):
            raise ValueError("Expected a Gemini model ID")
        if not isfinite(self.timeout) or self.timeout <= 0 or type(self.tokens) is not int or self.tokens < 1:
            raise ValueError("Gemini timeout and output token limit must be positive")

        # Google counts the initial attempt in its retry setting.
        self._chat = ChatGoogleGenerativeAI(
            model=self.model, api_key=key, vertexai=False, timeout=self.timeout,
            max_output_tokens=self.tokens, max_retries=1,
        )

    def generate[T: BaseModel](
        self, instruction: str, prompt: str, packets: list[Packet], schema: type[T],
    ) -> T:
        try:
            message = self._chat.invoke(
                [SystemMessage(content=instruction), HumanMessage(content=_parts(prompt, packets))],
                response_mime_type="application/json", response_json_schema=schema.model_json_schema(),
                http_options={"retry_options": {"attempts": 1}},
            )
        except Exception as exc:
            # LangChain wraps Google client errors and retains the HTTP error as the cause.
            error = exc if isinstance(exc, APIError) else exc.__cause__
            if isinstance(error, APIError):
                raise GenerationError(f"Gemini {self.model} returned HTTP {error.code}") from None
            raise GenerationError(f"Gemini request failed ({type(exc).__name__})") from None
        if message.response_metadata.get("finish_reason") != "STOP":
            raise GenerationError("Gemini did not finish the structured response")
        text = message.text
        if not text:
            raise GenerationError("Invalid or blocked Gemini structured response")
        try:
            return schema.model_validate_json(text, strict=True)
        except ValidationError:
            raise InvalidModelOutput(f"Invalid Gemini {schema.__name__} response") from None
