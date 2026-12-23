"""Shared in-memory indexing and search for the Knowledge Search block."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from typing import Any

from langchain_core.embeddings import Embeddings

MAX_CACHED_INDEXES = 16
_INDEX_CACHE: OrderedDict[str, tuple[list[str], list[list[float]]]] = OrderedDict()
_INDEX_LOCK = threading.Lock()


def extract_texts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        for key in ("text", "page_content", "content"):
            if isinstance(value.get(key), str):
                return extract_texts(value[key])
        return [str(value)]
    if isinstance(value, (list, tuple)):
        found: list[str] = []
        for item in value:
            found.extend(extract_texts(item))
        return found
    if hasattr(value, "data"):
        return extract_texts(value.data)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return extract_texts(to_dict(orient="records"))
        except TypeError:
            return extract_texts(to_dict())
    text = getattr(value, "text", None) or getattr(value, "page_content", None)
    return extract_texts(text) if text is not None else []


def chunk_texts(texts: list[str], size: int, overlap: int) -> list[str]:
    result = []
    step = size - overlap
    for text in texts:
        cleaned = text.strip()
        for start in range(0, len(cleaned), step):
            chunk = cleaned[start:start + size].strip()
            if chunk:
                result.append(chunk)
            if start + size >= len(cleaned):
                break
    return result


def _signature(passages: list[str], size: int, overlap: int, config_name: str) -> str:
    content = "\0".join(passages) + f"\0{size}\0{overlap}\0{config_name}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding model returned vectors with inconsistent dimensions.")
    denominator = math.sqrt(sum(x * x for x in left) * sum(y * y for y in right))
    return sum(x * y for x, y in zip(left, right, strict=True)) / denominator if denominator else 0.0


async def search_documents(
    documents: list[str],
    model: Embeddings,
    query: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    num_results: int,
) -> list[str]:
    query = query.strip()
    if not query:
        raise ValueError("Knowledge Search needs a search query. Connect a message or enter a query.")
    size = max(1, int(chunk_size or 800))
    overlap = max(0, min(int(chunk_overlap or 0), size - 1))
    passages = chunk_texts(documents, size, overlap)
    config_name = str(getattr(model, "config_name", "") or "").strip()
    signature = _signature(passages, size, overlap, config_name) if config_name else None

    vectors = None
    if signature is not None:
        with _INDEX_LOCK:
            cached = _INDEX_CACHE.get(signature)
            if cached is not None:
                _INDEX_CACHE.move_to_end(signature)
                passages, vectors = cached

    if vectors is None:
        try:
            vectors = await model.aembed_documents(passages)
        except Exception as exc:
            raise ValueError(f"Knowledge Search could not embed the documents: {exc}") from exc
        if len(vectors) != len(passages):
            raise ValueError("Knowledge Search could not embed the documents: embedding count did not match passage count.")
        if signature is not None:
            with _INDEX_LOCK:
                _INDEX_CACHE[signature] = (passages, vectors)
                _INDEX_CACHE.move_to_end(signature)
                while len(_INDEX_CACHE) > MAX_CACHED_INDEXES:
                    _INDEX_CACHE.popitem(last=False)

    try:
        query_vector = await model.aembed_query(query)
    except Exception as exc:
        raise ValueError(f"Knowledge Search could not embed the query: {exc}") from exc
    count = max(1, int(num_results or 4))
    ranked = sorted(enumerate(vectors), key=lambda pair: _cosine(query_vector, pair[1]), reverse=True)
    return [passages[index] for index, _ in ranked[:count]]
