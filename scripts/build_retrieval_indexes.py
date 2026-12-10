"""Build offline retrieval indexes (articles_meta.json, bm25_index.pkl, dense_embeddings.npy, index_manifest.json)."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.hybrid import (  # noqa: E402
    LegalTokenizer,
    PurePythonBM25,
    compute_file_sha256,
    load_articles_from_sqlite,
)
from src.retrieval.providers import (  # noqa: E402
    DeterministicHashEmbeddingProvider,
    create_embedding_provider,
    create_rerank_provider,
    load_dotenv_if_present,
)


DEFAULT_CONFIG = ROOT / "config" / "retrieval_config.json"


def check_api_connectivity(config_path: Path) -> None:
    """Quick 1-call smoke test for both Embedding and Rerank APIs."""
    load_dotenv_if_present(ROOT / ".env")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    prov_cfg = cfg.get("providers", {})

    emb = create_embedding_provider(prov_cfg.get("embedding", {}))
    t0 = time.perf_counter()
    vec = emb.embed_query("违约金过分高于造成的损失如何调整")
    t_emb = (time.perf_counter() - t0) * 1000.0
    print(f"[OK] Embedding ({emb.model_name}): dim={len(vec)}, latency={t_emb:.1f}ms")

    reranker = create_rerank_provider(prov_cfg.get("rerank", {}))
    t1 = time.perf_counter()
    scores = reranker.rerank(
        "违约金过高怎么调减",
        [
            "民法典 | 第585条 | 约定的违约金过分高于造成的损失的，人民法院可以根据当事人的请求予以适当减少。",
            "民法典 | 第10条 | 处理民事纠纷，应当依照法律；法律没有规定的，可以适用习惯。",
        ],
    )
    t_rr = (time.perf_counter() - t1) * 1000.0
    print(f"[OK] Rerank ({reranker.model_name}): scores={scores}, latency={t_rr:.1f}ms")
    if scores[0] <= scores[1]:
        print("[WARN] Rerank score ordering unexpected; please inspect scores above.")


def build_indexes(
    config_path: Path,
    *,
    offline_hash: bool = False,
    incremental: bool = False,
    reembed_laws: set[str] | None = None,
) -> dict:
    load_dotenv_if_present(ROOT / ".env")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    paths = cfg.get("paths", {})
    db_path = (ROOT / paths.get("db_path", "data/legal_sources_civil_code.sqlite")).resolve()
    index_dir = (ROOT / paths.get("index_dir", "data/indexes")).resolve()
    dict_path = (ROOT / paths.get("legal_terms_dict", "config/legal_terms_dict.txt")).resolve()

    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    index_dir.mkdir(parents=True, exist_ok=True)
    records = load_articles_from_sqlite(db_path)
    if len(records) != 1579:
        print(f"[WARN] Loaded {len(records)} articles (expected 1579 baseline).")

    meta_path = index_dir / "articles_meta.json"
    emb_path = index_dir / "dense_embeddings.npy"
    manifest_path = index_dir / "index_manifest.json"

    import numpy as np  # type: ignore

    # Load previous metadata/embeddings before overwriting if incremental mode is requested
    old_by_vid: dict[str, tuple[str, np.ndarray]] = {}
    old_manifest: dict = {}
    if incremental and meta_path.is_file() and emb_path.is_file():
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        old_emb = np.load(emb_path)
        if manifest_path.is_file():
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old_emb.ndim == 2 and len(old_meta) == int(old_emb.shape[0]):
            old_by_vid = {
                str(m["version_id"]): (str(m.get("indexable_text", "")), old_emb[i])
                for i, m in enumerate(old_meta)
            }

    # 1. Build Dense Embeddings first so failed network calls never desync articles_meta.json
    if offline_hash:
        emb_provider = DeterministicHashEmbeddingProvider(dim=256)
    else:
        emb_provider = create_embedding_provider(cfg.get("providers", {}).get("embedding", {}))

    embedding_model_name = emb_provider.model_name
    matrix: np.ndarray
    force_laws = set(reembed_laws or ())

    if incremental and old_by_vid:
        if offline_hash and all(r.version_id in old_by_vid for r in records):
            matrix = np.asarray([old_by_vid[r.version_id][1] for r in records], dtype=np.float32)
            embedding_model_name = str(old_manifest.get("embedding_model") or emb_provider.model_name)
            print(
                f"[OK] Incremental offline reuse: kept {len(records)} existing "
                f"{matrix.shape[1]}-dim vectors ({embedding_model_name})",
                flush=True,
            )
        else:
            changed_indices: list[int] = []
            reused_vecs: list[np.ndarray | None] = []
            for idx, r in enumerate(records):
                prev = old_by_vid.get(r.version_id)
                if prev is not None and prev[0] == r.indexable_text and r.law_id not in force_laws:
                    reused_vecs.append(prev[1])
                else:
                    reused_vecs.append(None)
                    changed_indices.append(idx)

            if changed_indices:
                t_inc = time.perf_counter()
                new_vecs: list[list[float]] = []
                for start in range(0, len(changed_indices), 100):
                    batch_ids = changed_indices[start : start + 100]
                    new_vecs.extend(emb_provider.embed_texts([records[i].indexable_text for i in batch_ids]))
                for idx, vec in zip(changed_indices, new_vecs):
                    reused_vecs[idx] = np.asarray(vec, dtype=np.float32)
                print(
                    f"[OK] Incremental embedding: refreshed {len(changed_indices)}/{len(records)} vectors "
                    f"in {(time.perf_counter() - t_inc):.2f}s",
                    flush=True,
                )
            else:
                print(f"[OK] Incremental embedding: 0/{len(records)} texts changed; reused all vectors", flush=True)
            matrix = np.asarray(reused_vecs, dtype=np.float32)
    else:
        ckpt_path = index_dir / "_embeddings_checkpoint.npy"
        ckpt_meta_path = index_dir / "_embeddings_checkpoint.json"
        all_texts = [r.indexable_text for r in records]
        total = len(all_texts)

        start_idx = 0
        existing_vecs: list[list[float]] = []
        if ckpt_path.is_file() and ckpt_meta_path.is_file():
            ckpt_meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
            if (
                ckpt_meta.get("embedding_model") == emb_provider.model_name
                and ckpt_meta.get("total") == total
            ):
                arr = np.load(ckpt_path)
                start_idx = int(arr.shape[0])
                existing_vecs = arr.tolist()
                print(f"[RESUME] Loaded checkpoint: {start_idx}/{total} vectors", flush=True)

        t1 = time.perf_counter()
        chunk_size = 100
        for chunk_start in range(start_idx, total, chunk_size):
            chunk_texts = all_texts[chunk_start : chunk_start + chunk_size]
            chunk_vecs = emb_provider.embed_texts(chunk_texts)
            existing_vecs.extend(chunk_vecs)
            done = len(existing_vecs)
            np.save(ckpt_path, np.asarray(existing_vecs, dtype=np.float32))
            ckpt_meta_path.write_text(
                json.dumps(
                    {"embedding_model": emb_provider.model_name, "done": done, "total": total},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            elapsed = time.perf_counter() - t1
            print(f"  Embedding progress: {done}/{total} ({elapsed:.1f}s)", flush=True)

        matrix = np.asarray(existing_vecs, dtype=np.float32)
        if ckpt_path.is_file():
            ckpt_path.unlink()
        if ckpt_meta_path.is_file():
            ckpt_meta_path.unlink()

    if matrix.ndim != 2 or matrix.shape[0] != len(records):
        raise RuntimeError(f"Unexpected embedding matrix shape: {matrix.shape}")

    # 2. Write articles_meta.json & dense_embeddings.npy
    meta_payload = [r.to_dict() for r in records]
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(emb_path, matrix)

    # 3. Build & serialize BM25 index
    t0 = time.perf_counter()
    tokenizer = LegalTokenizer(dict_path)
    tokenized_corpus = [tokenizer.tokenize(r.indexable_text) for r in records]
    try:
        from rank_bm25 import BM25Okapi  # type: ignore

        bm25 = BM25Okapi(tokenized_corpus)
        bm25_backend = "rank_bm25.BM25Okapi"
    except ImportError:
        bm25 = PurePythonBM25(tokenized_corpus)
        bm25_backend = "PurePythonBM25"

    bm25_path = index_dir / "bm25_index.pkl"
    with bm25_path.open("wb") as f:
        pickle.dump(
            {
                "bm25": bm25,
                "backend": bm25_backend,
                "tokenizer_uses_jieba": tokenizer._use_jieba,
                "corpus_size": len(tokenized_corpus),
            },
            f,
        )
    print(
        f"[OK] Built BM25 ({bm25_backend}, jieba={tokenizer._use_jieba}) "
        f"in {(time.perf_counter() - t0):.2f}s"
    )

    # 4. Write index_manifest.json
    manifest = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "db_sha256": compute_file_sha256(db_path),
        "article_count": len(records),
        "embedding_model": embedding_model_name,
        "embedding_dim": int(matrix.shape[1]),
        "embedding_dtype": str(matrix.dtype),
        "bm25_backend": bm25_backend,
        "tokenizer_uses_jieba": tokenizer._use_jieba,
        "topic_enriched_articles": sum(1 for r in records if r.topics),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--check-api",
        action="store_true",
        help="Verify Embedding and Rerank API connectivity (2 tiny test calls) without building full indexes",
    )
    parser.add_argument(
        "--offline-hash",
        action="store_true",
        help="Use deterministic offline hash embeddings (for local smoke test without API keys)",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Reuse existing dense embeddings for unchanged articles and only re-embed changed/new rows",
    )
    parser.add_argument(
        "--reembed-law",
        action="append",
        default=[],
        help="Force re-embedding all articles of the specified law_id in incremental mode",
    )
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    if args.check_api:
        check_api_connectivity(cfg_path)
        return 0
    manifest = build_indexes(
        cfg_path,
        offline_hash=args.offline_hash,
        incremental=args.incremental,
        reembed_laws=set(args.reembed_law),
    )
    print("Indexes built successfully:")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
