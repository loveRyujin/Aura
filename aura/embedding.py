"""Embedding service — thin wrapper around litellm.embedding()."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from aura.config import EmbeddingConfig

_BATCH_SIZE = 50
_litellm_aembedding: Callable[..., Awaitable[Any]] | None = None


def _load_litellm_aembedding() -> Callable[..., Awaitable[Any]]:
    global _litellm_aembedding
    if _litellm_aembedding is None:
        from litellm import aembedding as litellm_aembedding

        _litellm_aembedding = litellm_aembedding
    return _litellm_aembedding


async def aembedding(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around ``litellm.aembedding`` to avoid importing LiteLLM at startup."""
    fn = _litellm_aembedding
    if fn is None:
        fn = await asyncio.to_thread(_load_litellm_aembedding)
    return await fn(*args, **kwargs)


def _get_item_index(item: Any) -> int | None:
    """Return an embedding item's index if present, otherwise None."""
    if callable(getattr(item, "get", None)):
        idx = item.get("index")
    else:
        idx = getattr(item, "index", None)
    return int(idx) if idx is not None else None


def _indexed_sort_key(pair: tuple[int, Any]) -> int:
    """Sort embedding items by explicit index, falling back to response order."""
    fallback, item = pair
    idx = _get_item_index(item)
    return idx if idx is not None else fallback


def _is_unsupported_dimensions_error(exc: BaseException) -> bool:
    """Return True if *exc* indicates the provider rejects the ``dimensions`` parameter."""
    cls_name = type(exc).__name__
    if cls_name == "UnsupportedParamsError":
        return True
    msg = str(exc).lower()
    if "dimension" not in msg:
        return False
    if isinstance(exc, TypeError) or cls_name == "BadRequestError":
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 400:
        return True
    return any(
        token in msg
        for token in (
            "400",
            "bad request",
            "unsupported",
            "not support",
            "unknown",
            "unrecognized",
            "unexpected",
            "extra",
            "not permitted",
            "not allowed",
            "invalid",
        )
    )


class EmbeddingService:
    """Generates embeddings for text using OpenAI or Ollama via LiteLLM."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._supports_dimensions: bool = True

    @property
    def supports_dimensions(self) -> bool:
        return self._supports_dimensions

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, batching automatically."""
        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            response = await self._call(batch)
            data = list(response.data or [])
            if any(_get_item_index(item) is not None for item in data):
                data = [item for _, item in sorted(enumerate(data), key=_indexed_sort_key)]
            batch_embeddings = [item["embedding"] for item in data]
            if len(batch_embeddings) != len(batch):
                raise ValueError(f"Expected {len(batch)} embeddings, got {len(batch_embeddings)}")
            all_embeddings.extend(batch_embeddings)
        return all_embeddings

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        response = await self._call([text])
        data = response.data or []
        if not data:
            raise ValueError("Embedding response contained no data")
        return data[0]["embedding"]

    async def _call(self, inputs: list[str]) -> Any:
        kwargs: dict[str, Any] = {
            "model": self._config.resolved_model,
            "input": inputs,
        }
        api_key = self._config.resolved_api_key
        if api_key:
            kwargs["api_key"] = api_key
        api_base = self._config.resolved_api_base
        if api_base:
            kwargs["api_base"] = api_base
        if (
            self._supports_dimensions
            and self._config.dimension
            and self._config.provider != "ollama"
        ):
            kwargs["dimensions"] = self._config.dimension
        try:
            return await aembedding(**kwargs)
        except Exception as exc:
            if "dimensions" in kwargs and _is_unsupported_dimensions_error(exc):
                self._supports_dimensions = False
                kwargs.pop("dimensions", None)
                return await aembedding(**kwargs)
            raise
