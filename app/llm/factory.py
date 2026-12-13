"""
Provider factory returning the Gemini LLM provider.
"""
from typing import Iterator, Type, TypeVar

from google.genai import types
from pydantic import BaseModel

from app.config.engine_config import get_engine_config
from app.llm.base import LLMProvider
from app.llm.gemini import DEFAULT_MODEL, generate_content_safe, generate_content_stream_safe

T = TypeVar("T", bound=BaseModel)


class GeminiLLMProvider(LLMProvider):
    def __init__(self, model: str | None = None):
        self.model = model or DEFAULT_MODEL

    def generate_text(self, prompt: str, temperature: float = 0.2) -> str:
        resp = generate_content_safe(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        return resp.text

    def generate_structured(
        self, prompt: str, schema: Type[T], temperature: float = 0.0
    ) -> T:
        resp = generate_content_safe(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=temperature,
            ),
        )
        return resp.parsed

    def stream_text(self, prompt: str, temperature: float = 0.2) -> Iterator[str]:
        stream = generate_content_stream_safe(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        for piece in stream:
            text = getattr(piece, "text", None) or ""
            if text:
                yield text


def get_llm_provider() -> LLMProvider:
    config = get_engine_config()
    return GeminiLLMProvider(model=config.llm_model or DEFAULT_MODEL)
