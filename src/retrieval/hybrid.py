"""Stage 1: Hybrid BM25 + Dense Cosine + RRF Retrieval Engine.

Loads prebuilt offline indexes from data/indexes/ (articles_meta.json, bm25_index.pkl,
dense_embeddings.npy, index_manifest.json) with SHA-256 freshness verification, and also
provides a pure-Python fallback + in-memory builder for zero-dependency unit tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .providers import EmbeddingProvider
from .schemas import ArticleRecord, RouteResult, get_law_registry_info


CHINESE_STOPWORDS: set[str] = {
    "的", "了", "和", "是", "在", "就", "都", "而", "及", "与", "着", "或", "一个",
    "没有", "我们", "你们", "他们", "是否", "怎么", "什么", "如何", "可以", "应当",
    "规定", "按照", "依据", "根据", "关于", "对于", "但是", "如果", "因为", "所以",
    "以及", "或者", "其他", "之一", "情形", "下列", "上述", "有关", "进行", "予以",
    "本法", "本解释", "当事人", "人民法院", "一方", "对方", "双方", "他人",
}


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_indexable_text(
    short_title: str,
    chapter_path: list[str],
    article_no: str,
    text: str,
    topics: list[str] | None = None,
) -> str:
    """Construct enriched indexable text combining law title, chapter hierarchy, topic labels, and body."""
    chapter_str = " > ".join(chapter_path) if chapter_path else "正文"
    parts = [short_title, chapter_str]
    if topics:
        parts.append("主题:" + "、".join(topics))
    parts.append(f"第{article_no}条")
    parts.append(text.strip())
    return " | ".join(parts)


class LegalTokenizer:
    """Chinese legal tokenizer backed by jieba + custom legal dictionary (with fallback)."""

    def __init__(self, dict_path: str | Path | None = None) -> None:
        self.dict_path = Path(dict_path) if dict_path else None
        self.custom_terms: list[str] = []
        self._use_jieba = False
        self._load_dict()

    def _load_dict(self) -> None:
        parsed_entries: list[tuple[str, int, str | None]] = []
        if self.dict_path and self.dict_path.is_file():
            for line in self.dict_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                term = parts[0]
                freq = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 10000
                tag = parts[2] if len(parts) >= 3 else None
                if term:
                    self.custom_terms.append(term)
                    parsed_entries.append((term, freq, tag))
        try:
            import jieba  # type: ignore

            cache_dir = Path(__file__).resolve().parents[2] / "data" / "indexes"
            cache_dir.mkdir(parents=True, exist_ok=True)
            jieba.dt.tmp_dir = str(cache_dir)
            jieba.dt.cache_file = str(cache_dir / "jieba.cache")
            for term, freq, tag in parsed_entries:
                jieba.add_word(term, freq=freq, tag=tag)
            self._jieba = jieba
            self._use_jieba = True
        except ImportError:
            self._jieba = None
            self._use_jieba = False
            # Sort longest first for greedy fallback matching
            self.custom_terms.sort(key=len, reverse=True)

    def tokenize(self, text: str) -> list[str]:
        if self._use_jieba and self._jieba is not None:
            raw_tokens = list(self._jieba.cut(text))
        else:
            raw_tokens = self._fallback_tokenize(text)
        out: list[str] = []
        for tok in raw_tokens:
            t = tok.strip()
            if not t or t in CHINESE_STOPWORDS:
                continue
            if re.fullmatch(r"[\W_]+", t):
                continue
            out.append(t.lower())
        return out

    def _fallback_tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for term in self.custom_terms:
            if term in text:
                tokens.append(term)
        # Add CJK bigrams + alphanumeric tokens
        for seg in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+", text):
            if seg.isascii():
                tokens.append(seg)
            elif len(seg) <= 2:
                tokens.append(seg)
            else:
                for i in range(len(seg) - 1):
                    tokens.append(seg[i : i + 2])
        return tokens


class PurePythonBM25:
    """Minimal BM25Okapi fallback used only when rank-bm25 is not installed."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 0.0
        self.doc_freqs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for doc in corpus:
            freqs = Counter(doc)
            self.doc_freqs.append(freqs)
            for term in freqs:
                df[term] += 1
        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_scores(self, query_tokens: Sequence[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        if not query_tokens or self.corpus_size == 0:
            return scores
        for q in query_tokens:
            idf = self.idf.get(q)
            if idf is None:
                continue
            for idx, freqs in enumerate(self.doc_freqs):
                f = freqs.get(q, 0)
                if f == 0:
                    continue
                dl = self.doc_len[idx]
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
                scores[idx] += idf * (f * (self.k1 + 1.0) / denom)
        return scores


@dataclass
class HybridCandidate:
    version_id: str
    rrf_score: float = 0.0
    bm25_score: float | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    is_anchor: bool = False
    sources: list[str] = field(default_factory=list)


def load_articles_from_sqlite(db_path: str | Path) -> list[ArticleRecord]:
    """Read all articles, legal source metadata, and topic_interp labels from SQLite (read-only)."""
    db = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        topic_map: dict[str, list[str]] = {}
        for row in conn.execute(
            "SELECT from_version_id, ref_text FROM legal_cross_refs WHERE ref_type = 'topic_interp'"
        ):
            raw_label = str(row["ref_text"]).strip()
            m = re.match(r"^\[实质解释[:：](.+)\]$", raw_label)
            label = m.group(1).strip() if m else raw_label
            if label:
                bucket = topic_map.setdefault(row["from_version_id"], [])
                if label not in bucket:
                    bucket.append(label)

        rows = conn.execute(
            """
            SELECT a.version_id, a.law_id, a.article_no, a.article_no_sort,
                   a.chapter_path_json, a.text,
                   s.title, s.short_title, s.enacting_body, s.enacted_on, s.base_effective_from
            FROM legal_article_versions a
            JOIN legal_sources s ON a.law_id = s.law_id
            ORDER BY a.law_id, a.article_no_sort
            """
        ).fetchall()

        records: list[ArticleRecord] = []
        for idx, r in enumerate(rows):
            chapter_path = json.loads(r["chapter_path_json"]) if r["chapter_path_json"] else []
            topics = topic_map.get(r["version_id"], [])
            reg = get_law_registry_info(r["law_id"])
            short_title = r["short_title"] or r["title"]
            is_contract_core = (
                r["law_id"] != "civil-code-cn"
                or (bool(chapter_path) and chapter_path[0] in {"合同编", "总则"})
            )
            indexable = build_indexable_text(
                short_title=short_title,
                chapter_path=chapter_path,
                article_no=r["article_no"],
                text=r["text"],
                topics=topics,
            )
            records.append(
                ArticleRecord(
                    idx=idx,
                    version_id=r["version_id"],
                    law_id=r["law_id"],
                    title=r["title"],
                    short_title=short_title,
                    article_no=r["article_no"],
                    article_no_sort=int(r["article_no_sort"]),
                    chapter_path=chapter_path,
                    text=r["text"],
                    indexable_text=indexable,
                    topics=topics,
                    enacting_body=r["enacting_body"],
                    enacted_on=r["enacted_on"],
                    base_effective_from=r["base_effective_from"] or "",
                    hierarchy=reg["hierarchy"],
                    hierarchy_label=reg["hierarchy_label"],
                    hierarchy_rank=int(reg["hierarchy_rank"]),
                    contract_domain=reg["contract_domain"],
                    supersedes_note=reg["supersedes_note"],
                    is_contract_core=is_contract_core,
                )
            )
        return records
    finally:
        conn.close()


class HybridRetriever:
    """Stage 1 hybrid retriever combining BM25, Dense cosine similarity, and RRF fusion."""

    def __init__(
        self,
        records: list[ArticleRecord],
        bm25_index: Any,
        embeddings: Any,  # np.ndarray or list[list[float]]
        tokenizer: LegalTokenizer,
        embedding_provider: EmbeddingProvider | None = None,
        *,
        preferred_law_boost: float = 0.005,
        preferred_chapter_boost: float = 0.003,
        contract_domain_prior_boost: float = 0.0015,
    ) -> None:
        self.records = records
        self.idx_by_vid: dict[str, int] = {r.version_id: r.idx for r in records}
        self.record_by_vid: dict[str, ArticleRecord] = {r.version_id: r for r in records}
        self.bm25_index = bm25_index
        self.embeddings = embeddings
        self.tokenizer = tokenizer
        self.embedding_provider = embedding_provider
        self.preferred_law_boost = preferred_law_boost
        self.preferred_chapter_boost = preferred_chapter_boost
        self.contract_domain_prior_boost = contract_domain_prior_boost

    @classmethod
    def from_index_dir(
        cls,
        index_dir: str | Path,
        *,
        db_path: str | Path | None = None,
        dict_path: str | Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        verify_db_hash: bool = True,
        **kwargs: Any,
    ) -> HybridRetriever:
        idx_dir = Path(index_dir).resolve()
        manifest_path = idx_dir / "index_manifest.json"
        meta_path = idx_dir / "articles_meta.json"
        bm25_path = idx_dir / "bm25_index.pkl"
        emb_path = idx_dir / "dense_embeddings.npy"

        if verify_db_hash and db_path and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            actual_sha = compute_file_sha256(Path(db_path).resolve())
            expected_sha = manifest.get("db_sha256")
            if expected_sha and actual_sha != expected_sha:
                raise RuntimeError(
                    f"Index manifest DB SHA-256 mismatch (expected {expected_sha[:12]}, got {actual_sha[:12]}). "
                    "Please rebuild indexes with scripts/build_retrieval_indexes.py."
                )

        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
        records = [ArticleRecord.from_dict(item) for item in meta_raw]

        with bm25_path.open("rb") as f:
            bm25_payload = pickle.load(f)
        bm25_index = bm25_payload["bm25"] if isinstance(bm25_payload, dict) else bm25_payload

        import numpy as np  # type: ignore

        embeddings = np.load(emb_path)
        if len(records) != embeddings.shape[0]:
            raise RuntimeError(
                f"Metadata count ({len(records)}) != embeddings rows ({embeddings.shape[0]})"
            )
        tokenizer = LegalTokenizer(dict_path)
        return cls(
            records=records,
            bm25_index=bm25_index,
            embeddings=embeddings,
            tokenizer=tokenizer,
            embedding_provider=embedding_provider,
            **kwargs,
        )

    @classmethod
    def from_sqlite_in_memory(
        cls,
        db_path: str | Path,
        *,
        dict_path: str | Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        **kwargs: Any,
    ) -> HybridRetriever:
        records = load_articles_from_sqlite(db_path)
        tokenizer = LegalTokenizer(dict_path)
        corpus = [tokenizer.tokenize(r.indexable_text) for r in records]
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            bm25_index = BM25Okapi(corpus)
        except ImportError:
            bm25_index = PurePythonBM25(corpus)

        embeddings: Any = None
        if embedding_provider is not None:
            vecs = embedding_provider.embed_texts([r.indexable_text for r in records])
            try:
                import numpy as np  # type: ignore

                embeddings = np.asarray(vecs, dtype=np.float32)
            except ImportError:
                embeddings = vecs

        return cls(
            records=records,
            bm25_index=bm25_index,
            embeddings=embeddings,
            tokenizer=tokenizer,
            embedding_provider=embedding_provider,
            **kwargs,
        )

    def encode_query(self, query: str) -> list[float] | None:
        if self.embedding_provider is None or self.embeddings is None:
            return None
        return self.embedding_provider.embed_query(query)

    def dense_scores_all(self, q_vec: Sequence[float]) -> list[float]:
        if self.embeddings is None:
            return [0.0] * len(self.records)
        try:
            import numpy as np  # type: ignore

            if isinstance(self.embeddings, np.ndarray):
                q = np.asarray(q_vec, dtype=np.float32)
                scores = self.embeddings @ q
                return [float(x) for x in scores.tolist()]
        except ImportError:
            pass
        return [
            float(sum(a * b for a, b in zip(row, q_vec)))
            for row in self.embeddings
        ]

    def dense_score_for_ids(self, q_vec: Sequence[float] | None, version_ids: Sequence[str]) -> dict[str, float]:
        if q_vec is None or self.embeddings is None:
            return {vid: 0.0 for vid in version_ids}
        result: dict[str, float] = {}
        try:
            import numpy as np  # type: ignore

            if isinstance(self.embeddings, np.ndarray):
                q = np.asarray(q_vec, dtype=np.float32)
                valid_vids = [vid for vid in version_ids if vid in self.idx_by_vid]
                if not valid_vids:
                    return {}
                idxs = [self.idx_by_vid[vid] for vid in valid_vids]
                sub = self.embeddings[idxs] @ q
                for vid, sc in zip(valid_vids, sub.tolist()):
                    result[vid] = float(sc)
                return result
        except ImportError:
            pass
        for vid in version_ids:
            idx = self.idx_by_vid.get(vid)
            if idx is not None:
                row = self.embeddings[idx]
                result[vid] = float(sum(a * b for a, b in zip(row, q_vec)))
        return result

    def _soft_boost(self, record: ArticleRecord, route: RouteResult | None) -> float:
        boost = 0.0
        if record.is_contract_core:
            boost += self.contract_domain_prior_boost
        if route is None:
            return boost
        if record.law_id in route.preferred_law_ids:
            boost += self.preferred_law_boost
        if route.preferred_chapters and any(
            any(pref in ch for ch in record.chapter_path)
            for pref in route.preferred_chapters
        ):
            boost += self.preferred_chapter_boost
        return boost

    def search(
        self,
        query: str,
        *,
        route: RouteResult | None = None,
        q_vec: Sequence[float] | None = None,
        enable_bm25: bool = True,
        enable_dense: bool = True,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        rrf_k: int = 60,
        w_bm25: float = 1.0,
        w_dense: float = 1.0,
        seed_top_k: int = 12,
    ) -> tuple[list[HybridCandidate], Sequence[float] | None]:
        candidates: dict[str, HybridCandidate] = {}

        def _get(vid: str) -> HybridCandidate:
            if vid not in candidates:
                candidates[vid] = HybridCandidate(version_id=vid)
            return candidates[vid]

        # 1. Stage 0 exact article anchors
        if route and route.anchor_ids:
            for vid in route.anchor_ids:
                if vid in self.idx_by_vid:
                    c = _get(vid)
                    c.is_anchor = True
                    c.sources.append("exact_article")

        # 2. BM25 pathway
        if enable_bm25 and self.bm25_index is not None:
            q_tokens = self.tokenizer.tokenize(query)
            if q_tokens:
                bm25_scores = list(self.bm25_index.get_scores(q_tokens))
                ranked_bm25 = sorted(
                    ((i, float(s)) for i, s in enumerate(bm25_scores) if float(s) > 0.0),
                    key=lambda x: -x[1],
                )[:bm25_top_k]
                for rank, (idx, sc) in enumerate(ranked_bm25, start=1):
                    vid = self.records[idx].version_id
                    c = _get(vid)
                    c.bm25_score = sc
                    c.bm25_rank = rank
                    c.rrf_score += w_bm25 / (rrf_k + rank)
                    c.sources.append(f"bm25:rank={rank}")

        # 3. Dense cosine pathway
        resolved_q_vec = q_vec
        if enable_dense and self.embeddings is not None:
            if resolved_q_vec is None:
                resolved_q_vec = self.encode_query(query)
            if resolved_q_vec is not None:
                dense_scores = self.dense_scores_all(resolved_q_vec)
                ranked_dense = sorted(
                    ((i, float(s)) for i, s in enumerate(dense_scores)),
                    key=lambda x: -x[1],
                )[:dense_top_k]
                for rank, (idx, sc) in enumerate(ranked_dense, start=1):
                    vid = self.records[idx].version_id
                    c = _get(vid)
                    c.dense_score = sc
                    c.dense_rank = rank
                    c.rrf_score += w_dense / (rrf_k + rank)
                    c.sources.append(f"dense:rank={rank}")

        # 4. Soft boost + anchor priority ordering
        for vid, c in candidates.items():
            rec = self.record_by_vid[vid]
            c.rrf_score += self._soft_boost(rec, route)

        ordered = sorted(
            candidates.values(),
            key=lambda c: (1 if c.is_anchor else 0, c.rrf_score),
            reverse=True,
        )
        return ordered[: max(seed_top_k, len(route.anchor_ids) if route else 0)], resolved_q_vec
