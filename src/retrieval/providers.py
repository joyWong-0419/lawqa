"""Unified Embedding, Rerank, and optional LLM Chat provider abstractions.

Supports:
- Aliyun Bailian / DashScope (OpenAI-compatible `text-embedding-v4` + native `qwen3-rerank` / `gte-rerank-v2`)
- General OpenAI-compatible HTTP APIs (SiliconFlow / vLLM / OpenAI)
- Local sentence-transformers / CrossEncoder (lazy imported)
- Zero-dependency deterministic offline providers (for unit tests & offline debugging)
- Automatic `.env` loading from project root (never overriding existing OS env vars)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Sequence


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv_if_present(env_path: str | Path | None = None) -> Path | None:
    """Load KEY=VALUE pairs from `.env` into os.environ (without overwriting existing vars)."""
    path = Path(env_path).resolve() if env_path else (_PROJECT_ROOT / ".env")
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)
    return path


def resolve_api_key(explicit_key: str | None, api_key_env: str) -> str:
    if explicit_key:
        return explicit_key
    key = os.environ.get(api_key_env, "").strip()
    if not key:
        load_dotenv_if_present()
        key = os.environ.get(api_key_env, "").strip()
    return key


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
    max_retries: int = 6,
    client: Any = None,
) -> dict[str, Any]:
    """POST JSON with retry/backoff for 429/5xx and transient TLS EOF errors."""
    retryable_status = {429, 500, 502, 503, 504}
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            try:
                import httpx  # type: ignore

                # Use shared keep-alive client on first attempt; on retry after connection error,
                # open a fresh client so broken sockets are discarded cleanly.
                use_shared = client is not None and attempt == 0
                if use_shared:
                    resp = client.post(url, json=payload, headers=headers)
                else:
                    with httpx.Client(timeout=timeout_sec) as fresh_client:
                        resp = fresh_client.post(url, json=payload, headers=headers)
                if resp.status_code in retryable_status and attempt < max_retries:
                    time.sleep(min(12.0, 1.0 * (2**attempt)))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code} calling {url}: {resp.text}")
                return resp.json()
            except ImportError:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        return json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    if exc.code in retryable_status and attempt < max_retries:
                        time.sleep(min(12.0, 1.0 * (2**attempt)))
                        continue
                    raise RuntimeError(f"HTTP {exc.code} calling {url}: {err_body}") from exc
        except RuntimeError:
            raise
        except Exception as exc:
            last_exc = exc
            # Fail fast on OS permission denied (e.g. WinError 10013) instead of burning retry sleeps
            if "10013" in str(exc):
                raise RuntimeError(f"Network error calling {url}: {exc}") from exc
            if attempt < max_retries:
                time.sleep(min(12.0, 1.0 * (2**attempt)))
                continue
            raise RuntimeError(f"Network error calling {url}: {exc}") from exc

    raise RuntimeError(f"Request to {url} failed after retries: {last_exc}")


class EmbeddingProvider(ABC):
    model_name: str = "unknown"

    @abstractmethod
    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """Embed a batch of document texts into L2-normalized float vectors."""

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


class DashScopeEmbeddingProvider(EmbeddingProvider):
    """Aliyun Bailian (DashScope) native text-embedding API (`qwen3.7-text-embedding` / `text-embedding-v4`).

    Supports asymmetric RAG parameters (`text_type="document"` for indexing vs
    `text_type="query"` + `instruct` for querying) and custom MRL `dimension`.
    """

    DEFAULT_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"

    def __init__(
        self,
        model: str = "qwen3.7-text-embedding",
        endpoint: str = DEFAULT_ENDPOINT,
        api_key: str | None = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        batch_size: int = 20,
        dimensions: int | None = 1024,
        query_instruction: str | None = None,
        timeout_sec: float = 60.0,
        normalize: bool = True,
    ) -> None:
        self.model_name = model
        self.endpoint = endpoint
        self.api_key = resolve_api_key(api_key, api_key_env)
        self.api_key_env = api_key_env
        self.batch_size = max(1, int(batch_size))
        self.dimensions = int(dimensions) if dimensions is not None else None
        self.query_instruction = query_instruction
        self.timeout_sec = float(timeout_sec)
        self.normalize = bool(normalize)

    def _build_payload(self, batch: list[str], *, text_type: str = "document") -> dict[str, Any]:
        params: dict[str, Any] = {
            "text_type": text_type,
            "output_type": "dense",
        }
        if self.dimensions is not None:
            params["dimension"] = self.dimensions
        if text_type == "query" and self.query_instruction:
            params["instruct"] = self.query_instruction
        return {
            "model": self.model_name,
            "input": {"texts": batch},
            "parameters": params,
        }

    def _parse_embeddings(self, data: dict[str, Any]) -> list[list[float]]:
        items = data.get("output", {}).get("embeddings") or []
        items_sorted = sorted(items, key=lambda x: int(x.get("text_index", 0)))
        out: list[list[float]] = []
        for item in items_sorted:
            vec = [float(x) for x in item["embedding"]]
            out.append(l2_normalize(vec) if self.normalize else vec)
        return out

    def _embed_with_type(
        self,
        texts: Sequence[str],
        *,
        text_type: str,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        api_key = resolve_api_key(self.api_key, self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key for DashScope embedding provider: set {self.api_key_env} in `.env` or environment."
            )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        all_vectors: list[list[float]] = []
        total = len(texts)
        shared_client = None
        try:
            import httpx  # type: ignore

            shared_client = httpx.Client(timeout=self.timeout_sec)
        except ImportError:
            shared_client = None

        try:
            for start in range(0, total, self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                data = _http_post_json(
                    self.endpoint,
                    payload=self._build_payload(batch, text_type=text_type),
                    headers=headers,
                    timeout_sec=self.timeout_sec,
                    client=shared_client,
                )
                all_vectors.extend(self._parse_embeddings(data))
                if progress_callback is not None:
                    progress_callback(min(start + len(batch), total), total)
        finally:
            if shared_client is not None:
                shared_client.close()
        return all_vectors

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        return self._embed_with_type(texts, text_type="document", progress_callback=progress_callback)

    def embed_query(self, query: str) -> list[float]:
        return self._embed_with_type([query], text_type="query")[0]


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Works with DashScope compatible-mode (`text-embedding-v4`), SiliconFlow (`bge-m3`), OpenAI, vLLM."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        batch_size: int = 10,
        dimensions: int | None = None,
        query_instruction: str | None = None,
        timeout_sec: float = 60.0,
        normalize: bool = True,
    ) -> None:
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = resolve_api_key(api_key, api_key_env)
        self.api_key_env = api_key_env
        self.batch_size = max(1, int(batch_size))
        self.dimensions = int(dimensions) if dimensions is not None else None
        self.query_instruction = query_instruction
        self.timeout_sec = float(timeout_sec)
        self.normalize = bool(normalize)

    def _build_payload(self, batch: list[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model_name, "input": batch}
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions
        return payload

    def embed_query(self, query: str) -> list[float]:
        if self.query_instruction:
            formatted = f"Instruct: {self.query_instruction}\nQuery: {query}"
        else:
            formatted = query
        return self.embed_texts([formatted])[0]

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        api_key = resolve_api_key(self.api_key, self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key for embedding provider: set {self.api_key_env} in `.env` or environment."
            )
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        all_vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            data = _http_post_json(
                url,
                payload=self._build_payload(batch),
                headers=headers,
                timeout_sec=self.timeout_sec,
            )
            items = sorted(data["data"], key=lambda x: x["index"])
            for item in items:
                vec = [float(x) for x in item["embedding"]]
                all_vectors.append(l2_normalize(vec) if self.normalize else vec)
            if progress_callback is not None:
                progress_callback(min(start + len(batch), total), total)
        return all_vectors


class DashScopeRerankProvider(RerankProvider):
    """Aliyun Bailian (DashScope) native text-rerank API (`qwen3-rerank` / `gte-rerank-v2`)."""

    DEFAULT_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"

    def __init__(
        self,
        model: str = "qwen3-rerank",
        endpoint: str = DEFAULT_ENDPOINT,
        api_key: str | None = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        instruct: str | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model_name = model
        self.endpoint = endpoint
        self.api_key = resolve_api_key(api_key, api_key_env)
        self.api_key_env = api_key_env
        self.instruct = instruct
        self.timeout_sec = float(timeout_sec)

    def _build_payload(self, query: str, documents: Sequence[str]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "top_n": len(documents),
            "return_documents": False,
        }
        if self.instruct and "qwen3" in self.model_name.lower():
            params["instruct"] = self.instruct
        return {
            "model": self.model_name,
            "input": {
                "query": query,
                "documents": list(documents),
            },
            "parameters": params,
        }

    @staticmethod
    def _parse_scores(data: dict[str, Any], doc_count: int) -> list[float]:
        results = data.get("output", {}).get("results") or data.get("results") or []
        scores = [0.0] * doc_count
        for item in results:
            idx = int(item["index"])
            score = float(item.get("relevance_score", item.get("score", 0.0)))
            if 0 <= idx < doc_count:
                scores[idx] = score
        return scores

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        api_key = resolve_api_key(self.api_key, self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key for DashScope rerank provider: set {self.api_key_env} in `.env` or environment."
            )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        data = _http_post_json(
            self.endpoint,
            payload=self._build_payload(query, documents),
            headers=headers,
            timeout_sec=self.timeout_sec,
        )
        return self._parse_scores(data, len(documents))


class OpenAICompatibleRerankProvider(RerankProvider):
    """Supports SiliconFlow / Jina / Cohere-style flat `/rerank` endpoints."""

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
        self.api_key = resolve_api_key(api_key, api_key_env)
        self.api_key_env = api_key_env
        self.timeout_sec = float(timeout_sec)

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        api_key = resolve_api_key(self.api_key, self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key for rerank provider: set {self.api_key_env} in `.env` or environment."
            )
        url = f"{self.base_url}/rerank"
        headers = {
            "Authorization": f"Bearer {api_key}",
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
        api_key_env: str = "DASHSCOPE_API_KEY",
        timeout_sec: float = 30.0,
    ) -> None:
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = resolve_api_key(api_key, api_key_env)
        self.api_key_env = api_key_env
        self.timeout_sec = float(timeout_sec)

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        api_key = resolve_api_key(self.api_key, self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key for LLM provider: set {self.api_key_env} in `.env` or environment."
            )
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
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

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        vecs = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        if progress_callback is not None:
            progress_callback(len(texts), len(texts))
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

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        out = [self._embed_one(t) for t in texts]
        if progress_callback is not None:
            progress_callback(len(texts), len(texts))
        return out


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
    backend = cfg.get("backend", "dashscope_embedding")
    if backend == "dashscope_embedding":
        return DashScopeEmbeddingProvider(
            model=cfg.get("model", "qwen3.7-text-embedding"),
            endpoint=cfg.get("endpoint", DashScopeEmbeddingProvider.DEFAULT_ENDPOINT),
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env", "DASHSCOPE_API_KEY"),
            batch_size=cfg.get("batch_size", 20),
            dimensions=cfg.get("dimensions", 1024),
            query_instruction=cfg.get("query_instruction"),
            timeout_sec=cfg.get("timeout_sec", 60.0),
            normalize=cfg.get("normalize", True),
        )
    if backend == "openai_compatible":
        return OpenAICompatibleEmbeddingProvider(
            model=cfg["model"],
            base_url=cfg["base_url"],
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env", "DASHSCOPE_API_KEY"),
            batch_size=cfg.get("batch_size", 10),
            dimensions=cfg.get("dimensions"),
            query_instruction=cfg.get("query_instruction"),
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
    backend = cfg.get("backend", "dashscope_rerank")
    if backend == "dashscope_rerank":
        return DashScopeRerankProvider(
            model=cfg.get("model", "qwen3-rerank"),
            endpoint=cfg.get("endpoint", DashScopeRerankProvider.DEFAULT_ENDPOINT),
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env", "DASHSCOPE_API_KEY"),
            instruct=cfg.get("instruct"),
            timeout_sec=cfg.get("timeout_sec", 60.0),
        )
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
            api_key_env=cfg.get("api_key_env", "DASHSCOPE_API_KEY"),
            timeout_sec=cfg.get("timeout_sec", 30.0),
        )
    raise ValueError(f"Unsupported chat provider backend: {backend}")
