"""Build offline retrieval indexes (articles_meta.json, bm25_index.pkl, dense_embeddings.npy, index_manifest.json)."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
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
)


DEFAULT_CONFIG = ROOT / "config" / "retrieval_config.json"


def build_indexes(config_path: Path, *, offline_hash: bool = False) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    paths = cfg.get("paths", {})
    db_path = (ROOT / paths.get("db_path", "data/legal_sources_civil_code.sqlite")).resolve()
    index_dir = (ROOT / paths.get("index_dir", "data/indexes")).resolve()
    dict_path = (ROOT / paths.get("legal_terms_dict", "config/legal_terms_dict.txt")).resolve()

    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    index_dir.mkdir(parents=True, exist_ok=True)
    records = load_articles_from_sqlite(db_path)
    if len(records) != 1508:
        print(f"[WARN] Loaded {len(records)} articles (expected 1508 baseline).")

    # 1. Write articles_meta.json
    meta_path = index_dir / "articles_meta.json"
    meta_payload = [r.to_dict() for r in records]
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Build & serialize BM25 index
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

    # 3. Build & save Dense Embeddings
    if offline_hash:
        emb_provider = DeterministicHashEmbeddingProvider(dim=256)
    else:
        emb_provider = create_embedding_provider(cfg.get("providers", {}).get("embedding", {}))

    vectors = emb_provider.embed_texts([r.indexable_text for r in records])
    import numpy as np  # type: ignore

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(records):
        raise RuntimeError(f"Unexpected embedding matrix shape: {matrix.shape}")

    emb_path = index_dir / "dense_embeddings.npy"
    np.save(emb_path, matrix)

    # 4. Write index_manifest.json
    manifest = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "db_sha256": compute_file_sha256(db_path),
        "article_count": len(records),
        "embedding_model": emb_provider.model_name,
        "embedding_dim": int(matrix.shape[1]),
        "embedding_dtype": str(matrix.dtype),
        "bm25_backend": bm25_backend,
        "tokenizer_uses_jieba": tokenizer._use_jieba,
        "topic_enriched_articles": sum(1 for r in records if r.topics),
    }
    manifest_path = index_dir / "index_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--offline-hash",
        action="store_true",
        help="Use deterministic offline hash embeddings (for local smoke test without API keys)",
    )
    args = parser.parse_args()
    manifest = build_indexes(args.config.resolve(), offline_hash=args.offline_hash)
    print("Indexes built successfully:")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
