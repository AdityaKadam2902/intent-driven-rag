"""
Provider-agnostic LLM & Embedding interfaces so the RAG core is not
locked into a single vendor.
"""
from abc import ABC, abstractmethod
from typing import Iterator, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    @abstractmethod
    def generate_text(self, prompt: str, temperature: float = 0.2) -> str:
        raise NotImplementedError

    @abstractmethod
    def generate_structured(
        self, prompt: str, schema: Type[T], temperature: float = 0.0
    ) -> T:
        raise NotImplementedError

    @abstractmethod
    def stream_text(self, prompt: str, temperature: float = 0.2) -> Iterator[str]:
        raise NotImplementedError


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError
