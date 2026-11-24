"""Unified Embedding, Rerank, and optional LLM Chat provider abstractions.

Supports:
- OpenAI-compatible HTTP APIs (SiliconFlow / DashScope / vLLM / OpenAI)
- Local sentence-transformers / CrossEncoder (lazy imported)
- Zero-dependency deterministic offline providers (for unit tests & offline debugging)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Sequence


def l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [float(v / norm) for v in vec]


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """POST JSON using httpx if available, falling back to stdlib urllib."""
    try:
        import httpx  # type: ignore

        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()
    except ImportError:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} calling {url}: {err_body}") from exc


class EmbeddingProvider(ABC):
    model_name: str = "unknown"

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts into L2-normalized float vectors."""

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class RerankProvider(ABC):
    model_name: str = "unknown"

    @abstractmethod
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return relevance scores aligned 1:1 with `documents`."""


class LLMChatProvider(ABC):
    model_name: str = "unknown"

    @abstractmethod
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Request a structured JSON object response from an LLM."""


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        api_key_env: str = "SILICONFLOW_API_KEY",
        batch_size: int = 32,
        timeout_sec: float = 60.0,
        normalize: bool = True,
    ) -> None:
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.api_key_env = api_key_env
        self.batch_size = max(1, int(batch_size))
        self.timeout_sec = float(timeout_sec)
        self.normalize = bool(normalize)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key for embedding provider: set environment variable {self.api_key_env}"
            )
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            data = _http_post_json(
                url,
                payload={"model": self.model_name, "input": batch},
                headers=headers,
                timeout_sec=self.timeout_sec,
            )
            items = sorted(data["data"], key=lambda x: x["index"])
            for item in items:
                vec = [float(x) for x in item["embedding"]]
                all_vectors.append(l2_normalize(vec) if self.normalize else vec)
        return all_vectors


class OpenAICompatibleRerankProvider(RerankProvider):
    """Supports SiliconFlow / Jina / Cohere / DashScope-compatible `/rerank` endpoints."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        api_key_env: str = "SILICONFLOW_API_KEY",
        timeout_sec: float = 60.0,
    ) -> None:
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.api_key_env = api_key_env
        self.timeout_sec = float(timeout_sec)

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key for rerank provider: set environment variable {self.api_key_env}"
            )
        url = f"{self.base_url}/rerank"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": list(documents),
            "top_n": len(documents),
            "return_documents": False,
        }
        data = _http_post_json(url, payload=payload, headers=headers, timeout_sec=self.timeout_sec)
        results = data.get("results") or data.get("output", {}).get("results") or []
        scores = [0.0] * len(documents)
        for item in results:
            idx = int(item["index"])
            score = float(item.get("relevance_score", item.get("score", 0.0)))
            if 0 <= idx < len(scores):
                scores[idx] = score
        return scores


class OpenAICompatibleChatProvider(LLMChatProvider):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        api_key_env: str = "SILICONFLOW_API_KEY",
        timeout_sec: float = 30.0,
    ) -> None:
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.api_key_env = api_key_env
        self.timeout_sec = float(timeout_sec)

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key for LLM provider: set environment variable {self.api_key_env}"
            )
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_post_json(url, payload=payload, headers=headers, timeout_sec=self.timeout_sec)
        content = data["choices"][0]["message"]["content"]
        # Strip optional markdown code fences
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
        return json.loads(cleaned)


class LocalSentenceTransformerEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = "BAAI/bge-m3", batch_size: int = 32, normalize: bool = True) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        vecs = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vecs]


class LocalCrossEncoderRerankProvider(RerankProvider):
    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3", batch_size: int = 16) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self._model = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        model = self._ensure_loaded()
        pairs = [(query, doc) for doc in documents]
        scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


class DeterministicHashEmbeddingProvider(EmbeddingProvider):
    """Offline character n-gram hashing embedder for deterministic local testing without API keys."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model_name = f"offline-char-ngram-hash-{dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        cleaned = re.sub(r"\s+", "", text)
        grams: list[str] = []
        for n in (2, 3):
            for i in range(max(0, len(cleaned) - n + 1)):
                grams.append(cleaned[i : i + n])
        if not grams:
            grams = list(cleaned) or ["empty"]
        for g in grams:
            digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[idx] += sign
        return l2_normalize(vec)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class LexicalOverlapRerankProvider(RerankProvider):
    """Lightweight offline reranker based on character bigram/trigram recall + exact term overlap."""

    def __init__(self) -> None:
        self.model_name = "offline-lexical-rerank"

    @staticmethod
    def _ngrams(text: str, n: int = 2) -> set[str]:
        s = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", text)
        if len(s) < n:
            return {s} if s else set()
        return {s[i : i + n] for i in range(len(s) - n + 1)}

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        q2 = self._ngrams(query, 2)
        q3 = self._ngrams(query, 3)
        if not q2:
            return [0.0 for _ in documents]
        scores: list[float] = []
        for doc in documents:
            d2 = self._ngrams(doc, 2)
            d3 = self._ngrams(doc, 3)
            r2 = len(q2 & d2) / len(q2)
            r3 = (len(q3 & d3) / len(q3)) if q3 else 0.0
            scores.append(round(0.6 * r2 + 0.4 * r3, 6))
        return scores


def create_embedding_provider(cfg: dict[str, Any]) -> EmbeddingProvider:
    backend = cfg.get("backend", "openai_compatible")
    if backend == "openai_compatible":
        return OpenAICompatibleEmbeddingProvider(
            model=cfg["model"],
            base_url=cfg["base_url"],
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env", "SILICONFLOW_API_KEY"),
            batch_size=cfg.get("batch_size", 32),
            timeout_sec=cfg.get("timeout_sec", 60.0),
            normalize=cfg.get("normalize", True),
        )
    if backend == "local":
        return LocalSentenceTransformerEmbeddingProvider(
            model=cfg.get("model", "BAAI/bge-m3"),
            batch_size=cfg.get("batch_size", 32),
            normalize=cfg.get("normalize", True),
        )
    if backend == "offline_hash":
        return DeterministicHashEmbeddingProvider(dim=int(cfg.get("dim", 256)))
    raise ValueError(f"Unsupported embedding backend: {backend}")


def create_rerank_provider(cfg: dict[str, Any]) -> RerankProvider:
    backend = cfg.get("backend", "openai_compatible")
    if backend == "openai_compatible":
        return OpenAICompatibleRerankProvider(
            model=cfg["model"],
            base_url=cfg["base_url"],
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env", "SILICONFLOW_API_KEY"),
            timeout_sec=cfg.get("timeout_sec", 60.0),
        )
    if backend == "local":
        return LocalCrossEncoderRerankProvider(
            model=cfg.get("model", "BAAI/bge-reranker-v2-m3"),
            batch_size=cfg.get("batch_size", 16),
        )
    if backend == "offline_lexical":
        return LexicalOverlapRerankProvider()
    raise ValueError(f"Unsupported rerank backend: {backend}")


def create_chat_provider(cfg: dict[str, Any]) -> LLMChatProvider | None:
    if not cfg.get("enabled", False):
        return None
    backend = cfg.get("backend", "openai_compatible")
    if backend == "openai_compatible":
        return OpenAICompatibleChatProvider(
            model=cfg["model"],
            base_url=cfg["base_url"],
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env", "SILICONFLOW_API_KEY"),
            timeout_sec=cfg.get("timeout_sec", 30.0),
        )
    raise ValueError(f"Unsupported chat provider backend: {backend}")
