"""Minimal Gemini generateContent transport for typed, multimodal responses."""
from base64 import b64encode
import json
from math import isfinite
import os
from pathlib import Path
import re

import httpx
from pydantic import BaseModel, ValidationError

from ..core.config import Settings
from .context import Packet


class GenerationError(RuntimeError):
    """Configuration, provider or response failure, distinct from lack of evidence."""


class InvalidModelOutput(GenerationError):
    """Gemini completed the request but returned content outside the requested schema."""


def _parts(prompt: str, packets: list[Packet]) -> list[dict]:
    parts = [{"text": prompt}]
    for p in packets:
        item = p.evidence
        header = {
            "ref": p.ref, "source_id": p.source.id, "file": Path(p.source.path).name,
            "kind": item.kind, "text": p.text, "image_follows": bool(p.image),
        }
        if item.locations:
            loc = item.locations[0]
            header.update(page=loc.page, lines=loc.lines)
        parts.append({"text": json.dumps(header, ensure_ascii=False)})
        if p.image:
            parts.append({"inlineData": {"mimeType": "image/png", "data": b64encode(p.image).decode()}})
    return parts


class Gemini:
    def __init__(self, settings: Settings):
        self._key = os.getenv("GEMINI_API_KEY", "").strip()
        if not self._key:
            raise GenerationError("Set GEMINI_API_KEY to use research() with Gemini")
        self.model = os.getenv("GEMINI_MODEL") or settings.gemini_model
        self.timeout = settings.gemini_timeout
        self.tokens = settings.gemini_max_output_tokens
        if not re.fullmatch(r"[A-Za-z0-9._-]+", self.model):
            raise ValueError("Expected a Gemini model ID")
        if not isfinite(self.timeout) or self.timeout <= 0 or type(self.tokens) is not int or self.tokens < 1:
            raise ValueError("Gemini timeout and output token limit must be positive")

    def generate[T: BaseModel](
        self, instruction: str, prompt: str, packets: list[Packet], schema: type[T],
    ) -> T:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": instruction}]},
            "contents": [{"role": "user", "parts": _parts(prompt, packets)}],
            "generationConfig": {
                "maxOutputTokens": self.tokens,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema.model_json_schema(),
            },
        }
        try:
            response = httpx.post(url, headers={"x-goog-api-key": self._key}, json=body, timeout=self.timeout)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise GenerationError(f"Gemini {self.model} returned HTTP {exc.response.status_code}") from None
        except httpx.HTTPError as exc:
            raise GenerationError(f"Gemini request failed ({type(exc).__name__})") from None
        try:
            candidate = response.json()["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise GenerationError("Gemini did not finish the structured response")
            text = "".join(part["text"] for part in candidate["content"]["parts"] if not part.get("thought"))
            return schema.model_validate_json(text, strict=True)
        except ValidationError:
            raise InvalidModelOutput(f"Invalid Gemini {schema.__name__} response") from None
        except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError):
            raise GenerationError("Invalid or blocked Gemini structured response") from None
