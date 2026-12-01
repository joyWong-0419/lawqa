"""Automated ablation evaluation runner for the legal retrieval engine.

Evaluates 5 progressive configurations on eval/legal_retrieval_eval.jsonl:
  - Exp 0: BM25-Only (pure lexical baseline)
  - Exp 1: Baseline-Dense (pure dense vector baseline)
  - Exp 2: Hybrid-RRF (Stage 0 Router + BM25 + Dense + RRF)
  - Exp 3: +Graph (Hybrid + Bidirectional 1-Hop + 2-Hop Reference Closure)
  - Exp 4: +Rerank+Pairing (Final pipeline with Cross-Encoder Rerank & Bidirectional Pairing Protection)

Caches query embeddings across Exp 1..4 so Embedding API is called only once per query,
while accurately accounting for the real measured embedding latency in every dense experiment.
Outputs both Markdown and JSON reports under eval/reports/.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.pipeline import LegalRetrievalPipeline  # noqa: E402
from src.retrieval.providers import (  # noqa: E402
    DeterministicHashEmbeddingProvider,
    EmbeddingProvider,
    LexicalOverlapRerankProvider,
    create_embedding_provider,
    create_rerank_provider,
    load_dotenv_if_present,
)


DEFAULT_CONFIG = ROOT / "config" / "retrieval_config.json"
DEFAULT_EVAL_FILE = ROOT / "eval" / "legal_retrieval_eval.jsonl"
DEFAULT_REPORT_DIR = ROOT / "eval" / "reports"

CATEGORY_LABELS: dict[str, str] = {
    "A_exact_citation_terms": "A. 精确条号与术语",
    "B_colloquial_scenarios": "B. 口语化实务场景",
    "C_multi_hop_linkage": "C. 跨条文/司法解释联动",
    "D_named_contracts": "D. 6大有名合同痛点",
}


class CachingEmbeddingProvider(EmbeddingProvider):
    """Wraps an EmbeddingProvider to cache query vectors (with optional disk cache) and record true latency."""

    def __init__(self, inner: EmbeddingProvider, cache_path: Path | None = None) -> None:
        self.inner = inner
        self.model_name = inner.model_name
        self.cache_path = cache_path
        self._cache: dict[str, list[float]] = {}
        self.embed_latency_ms: dict[str, float] = {}
        self.api_calls = 0
        self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        if not self.cache_path or not self.cache_path.is_file():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data.get("embedding_model") == self.model_name:
                self._cache = {k: [float(x) for x in v] for k, v in data.get("vectors", {}).items()}
                self.embed_latency_ms = {
                    k: float(v) for k, v in data.get("latency_ms", {}).items()
                }
        except Exception:
            pass

    def save_disk_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedding_model": self.model_name,
            "vectors": self._cache,
            "latency_ms": self.embed_latency_ms,
        }
        self.cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        return self.inner.embed_texts(texts, progress_callback=progress_callback)

    def embed_query(self, query: str) -> list[float]:
        if query in self._cache:
            return self._cache[query]
        t0 = time.perf_counter()
        vec = self.inner.embed_query(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._cache[query] = vec
        self.embed_latency_ms[query] = elapsed_ms
        self.api_calls += 1
        return vec


def load_and_validate_eval_set(eval_path: Path, db_path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for line_no, raw in enumerate(eval_path.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        item = json.loads(s)
        samples.append(item)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        valid_vids = {
            r[0] for r in conn.execute("SELECT version_id FROM legal_article_versions")
        }
    finally:
        conn.close()

    missing: list[tuple[str, str]] = []
    for item in samples:
        for vid in item.get("gold_primary", []) + item.get("gold_supporting", []):
            if vid not in valid_vids:
                missing.append((item["id"], vid))
    if missing:
        raise RuntimeError(f"Eval set contains invalid version_ids not in SQLite: {missing}")
    return samples


def compute_query_metrics(
    retrieved_vids: list[str],
    pool_vids: list[str],
    gold_primary: list[str],
    gold_supporting: list[str],
) -> dict[str, Any]:
    gold_all = list(dict.fromkeys(gold_primary + gold_supporting))
    gold_all_set = set(gold_all)
    gold_primary_set = set(gold_primary)

    top5 = set(retrieved_vids[:5])
    top8 = set(retrieved_vids[:8])
    pool_set = set(pool_vids)

    pool_recall = len(gold_all_set & pool_set) / len(gold_all_set) if gold_all_set else 0.0
    recall_5 = len(gold_all_set & top5) / len(gold_all_set) if gold_all_set else 0.0
    recall_8 = len(gold_all_set & top8) / len(gold_all_set) if gold_all_set else 0.0
    primary_recall_8 = (
        len(gold_primary_set & top8) / len(gold_primary_set) if gold_primary_set else 0.0
    )

    # MRR@8 on gold_primary (aligned with production Top-8 cutoff)
    mrr_8 = 0.0
    for rank, vid in enumerate(retrieved_vids[:8], start=1):
        if vid in gold_primary_set:
            mrr_8 = 1.0 / rank
            break

    # Graded NDCG@8 (primary=2, supporting=1)
    rel_map = {v: 1.0 for v in gold_supporting}
    for v in gold_primary:
        rel_map[v] = 2.0

    dcg = 0.0
    for rank, vid in enumerate(retrieved_vids[:8], start=1):
        rel = rel_map.get(vid, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted(rel_map.values(), reverse=True)[:8]
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    ndcg_8 = (dcg / idcg) if idcg > 0 else 0.0

    # Pair-Hit@8:
    # If gold set contains both Civil Code and Judicial Interpretation articles,
    # require >=1 gold Civil Code AND >=1 gold Judicial Interpretation in Top-8.
    # Otherwise (e.g., prev_article / Civil-Code-only pairs), require >=1 primary AND >=1 supporting in Top-8.
    gold_cc = {v for v in gold_all_set if v.startswith("civil-code-cn:")}
    gold_ji = {v for v in gold_all_set if not v.startswith("civil-code-cn:")}
    if gold_cc and gold_ji:
        pair_hit_8 = 1.0 if ((gold_cc & top8) and (gold_ji & top8)) else 0.0
    elif gold_primary_set and set(gold_supporting):
        pair_hit_8 = 1.0 if ((gold_primary_set & top8) and (set(gold_supporting) & top8)) else 0.0
    else:
        pair_hit_8 = 1.0 if (gold_all_set & top8) else 0.0

    missed_8 = [v for v in gold_all if v not in top8]

    return {
        "pool_recall": pool_recall,
        "recall_5": recall_5,
        "recall_8": recall_8,
        "primary_recall_8": primary_recall_8,
        "mrr_8": mrr_8,
        "ndcg_8": ndcg_8,
        "pair_hit_8": pair_hit_8,
        "missed_in_top8": missed_8,
    }


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    keys = [
        "pool_recall",
        "recall_5",
        "recall_8",
        "primary_recall_8",
        "mrr_8",
        "ndcg_8",
        "pair_hit_8",
        "effective_latency_ms",
    ]
    return {k: round(sum(r[k] for r in rows) / n, 4) for k in keys}


EXPERIMENTS: list[dict[str, Any]] = [
    {
        "name": "Exp 0 (BM25-Only)",
        "desc": "纯 BM25 关键词检索（含法律词典与主题增强文本）",
        "flags": {
            "enable_query_adapter": False,
            "enable_router": False,
            "enable_bm25": True,
            "enable_dense": False,
            "enable_graph": False,
            "enable_graph_closure": False,
            "enable_rerank": False,
            "enable_pairing_protection": False,
            "enable_prev_article_protection": False,
        },
        "uses_dense": False,
    },
    {
        "name": "Exp 1 (Baseline-Dense)",
        "desc": "纯稠密向量检索（模拟常规向量知识库基线）",
        "flags": {
            "enable_query_adapter": False,
            "enable_router": False,
            "enable_bm25": False,
            "enable_dense": True,
            "enable_graph": False,
            "enable_graph_closure": False,
            "enable_rerank": False,
            "enable_pairing_protection": False,
            "enable_prev_article_protection": False,
        },
        "uses_dense": True,
    },
    {
        "name": "Exp 2 (Hybrid-RRF)",
        "desc": "Stage 0 条号/合同路由 + BM25 + Dense + RRF 融合",
        "flags": {
            "enable_query_adapter": False,
            "enable_router": True,
            "enable_bm25": True,
            "enable_dense": True,
            "enable_graph": False,
            "enable_graph_closure": False,
            "enable_rerank": False,
            "enable_pairing_protection": False,
            "enable_prev_article_protection": False,
        },
        "uses_dense": True,
    },
    {
        "name": "Exp 3 (+Graph)",
        "desc": "Hybrid-RRF + 双向 1-Hop 图谱扩展 + 2-Hop 自引闭合",
        "flags": {
            "enable_query_adapter": False,
            "enable_router": True,
            "enable_bm25": True,
            "enable_dense": True,
            "enable_graph": True,
            "enable_graph_closure": True,
            "enable_rerank": False,
            "enable_pairing_protection": False,
            "enable_prev_article_protection": False,
        },
        "uses_dense": True,
    },
    {
        "name": "Exp 4 (+Rerank+Pairing)",
        "desc": "最终版：Hybrid + Graph + Qwen3.7 Rerank + 双向父子/前条配对保护",
        "flags": {
            "enable_query_adapter": True,
            "enable_router": True,
            "enable_bm25": True,
            "enable_dense": True,
            "enable_graph": True,
            "enable_graph_closure": True,
            "enable_rerank": True,
            "enable_pairing_protection": True,
            "enable_prev_article_protection": True,
        },
        "uses_dense": True,
    },
]


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    lines.append("# 法条检索架构消融实验评测报告")
    lines.append("")
    lines.append(f"- **评测时间**：`{meta['timestamp']}`")
    lines.append(f"- **评测样本**：共 **{meta['total_queries']} 题**（{meta['category_distribution']}）")
    lines.append(f"- **Embedding 模型**：`{meta['embedding_model']}` | **Rerank 模型**：`{meta['rerank_model']}`")
    lines.append(f"- **检索截断**：生产截断 `Top-8`（同时观测精排前候选池召回率 `Pool-Recall` 与 `Recall@5`）")
    lines.append("")

    lines.append("## 1. 全局消融对比总表")
    lines.append("")
    lines.append("| 实验组 | Pool-Recall | Recall@5 | Recall@8 | Primary@8 | MRR@8 | NDCG@8 | Pair-Hit@8 | Avg Latency (ms) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for exp in report["experiments"]:
        o = exp["overall"]
        lines.append(
            f"| **{exp['name']}** | "
            f"{o['pool_recall']*100:.1f}% | "
            f"{o['recall_5']*100:.1f}% | "
            f"{o['recall_8']*100:.1f}% | "
            f"{o['primary_recall_8']*100:.1f}% | "
            f"{o['mrr_8']:.4f} | "
            f"{o['ndcg_8']:.4f} | "
            f"{o['pair_hit_8']*100:.1f}% | "
            f"{o['effective_latency_ms']:.1f} |"
        )
    lines.append("")

    # Delta highlight: Exp 4 vs Exp 1
    exp1 = next((e for e in report["experiments"] if e["name"].startswith("Exp 1")), None)
    exp4 = next((e for e in report["experiments"] if e["name"].startswith("Exp 4")), None)
    if exp1 and exp4:
        d_pool = (exp4["overall"]["pool_recall"] - exp1["overall"]["pool_recall"]) * 100
        d_r8 = (exp4["overall"]["recall_8"] - exp1["overall"]["recall_8"]) * 100
        d_p8 = (exp4["overall"]["pair_hit_8"] - exp1["overall"]["pair_hit_8"]) * 100
        d_ndcg = exp4["overall"]["ndcg_8"] - exp1["overall"]["ndcg_8"]
        lines.append(
            f"> **核心增益（Exp 4 最终版 vs Exp 1 纯向量基线）**："
            f"`Pool-Recall` **{d_pool:+.1f} pp**，"
            f"`Recall@8` **{d_r8:+.1f} pp**，"
            f"`Pair-Hit@8` **{d_p8:+.1f} pp**，"
            f"`NDCG@8` **{d_ndcg:+.4f}**。"
        )
        lines.append("")

    lines.append("## 2. 分题型细分表现")
    lines.append("")
    categories = list(CATEGORY_LABELS.keys())
    for cat in categories:
        cat_label = CATEGORY_LABELS[cat]
        lines.append(f"### {cat_label}")
        lines.append("")
        lines.append("| 实验组 | Pool-Recall | Recall@5 | Recall@8 | Primary@8 | MRR@8 | NDCG@8 | Pair-Hit@8 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for exp in report["experiments"]:
            c = exp["by_category"].get(cat)
            if not c:
                continue
            lines.append(
                f"| {exp['name']} | "
                f"{c['pool_recall']*100:.1f}% | "
                f"{c['recall_5']*100:.1f}% | "
                f"{c['recall_8']*100:.1f}% | "
                f"{c['primary_recall_8']*100:.1f}% | "
                f"{c['mrr_8']:.4f} | "
                f"{c['ndcg_8']:.4f} | "
                f"{c['pair_hit_8']*100:.1f}% |"
            )
        lines.append("")

    # Error analysis on final model (Exp 4)
    if exp4:
        misses = [q for q in exp4["per_query"] if q["missed_in_top8"]]
        lines.append("## 3. Exp 4（最终版）错例与漏召回诊断")
        lines.append("")
        if not misses:
            lines.append("Exp 4 在全部 25 道题上实现 **Top-8 金标 100% 召回（零漏召回）**！")
        else:
            lines.append(f"共有 **{len(misses)}** 题在 Top-8 中存在部分金标未命中：")
            lines.append("")
            lines.append("| 题号 | 分类 | 问题 | 未命中金标 | 实际 Top-8 返回 |")
            lines.append("| :---: | :--- | :--- | :--- | :--- |")
            for m in misses:
                missed_str = ", ".join(m["missed_in_top8"])
                top8_str = ", ".join(m["retrieved_top8"])
                lines.append(
                    f"| `{m['id']}` | {CATEGORY_LABELS.get(m['category'], m['category'])} | "
                    f"{m['query']} | `{missed_str}` | `{top8_str}` |"
                )
        lines.append("")

    return "\n".join(lines)


def run_ablation(
    config_path: Path,
    eval_path: Path,
    report_dir: Path,
    *,
    offline: bool = False,
) -> dict[str, Any]:
    load_dotenv_if_present(ROOT / ".env")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    db_path = (ROOT / cfg.get("paths", {}).get("db_path", "data/legal_sources_civil_code.sqlite")).resolve()

    samples = load_and_validate_eval_set(eval_path, db_path)
    cat_counts: dict[str, int] = {}
    for s in samples:
        cat_counts[s["category"]] = cat_counts.get(s["category"], 0) + 1

    prov_cfg = cfg.get("providers", {})
    if offline:
        raw_emb = DeterministicHashEmbeddingProvider()
        rerank_prov = LexicalOverlapRerankProvider()
    else:
        raw_emb = create_embedding_provider(prov_cfg.get("embedding", {}))
        rerank_prov = create_rerank_provider(prov_cfg.get("rerank", {}))

    cache_file = None if offline else (report_dir / "_query_emb_cache.json")
    cached_emb = CachingEmbeddingProvider(raw_emb, cache_path=cache_file)
    pipeline = LegalRetrievalPipeline.from_config(
        config_path,
        project_root=ROOT,
        embedding_provider=cached_emb,
        rerank_provider=rerank_prov,
        offline_mode=offline,
    )

    exp_results: list[dict[str, Any]] = []
    for exp_spec in EXPERIMENTS:
        exp_name = exp_spec["name"]
        flags = exp_spec["flags"]
        uses_dense = exp_spec["uses_dense"]
        print(f"\n>>> Running {exp_name} ({len(samples)} queries)...", flush=True)

        per_query_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(samples, start=1):
            q = item["query"]
            was_cached = q in cached_emb._cache
            res = pipeline.retrieve(q, mode="qa", top_k=8, **flags)
            retrieved_vids = [a.version_id for a in res.articles]
            metrics = compute_query_metrics(
                retrieved_vids,
                res.trace.merged_candidate_ids,
                item["gold_primary"],
                item["gold_supporting"],
            )
            raw_latency = float(res.trace.latency_ms.get("total", 0.0))
            # If query embedding came from cache on a dense experiment, add back true measured embed latency
            effective_latency = raw_latency
            if uses_dense and was_cached:
                effective_latency += cached_emb.embed_latency_ms.get(q, 0.0)

            row = {
                "id": item["id"],
                "category": item["category"],
                "query": q,
                "gold_primary": item["gold_primary"],
                "gold_supporting": item["gold_supporting"],
                "retrieved_top8": retrieved_vids[:8],
                "pool_count": res.trace.merged_candidate_count,
                "pairing_events": res.trace.pairing_events,
                "effective_latency_ms": round(effective_latency, 2),
                **metrics,
            }
            per_query_rows.append(row)
            if idx % 5 == 0 or idx == len(samples):
                print(f"    [{idx}/{len(samples)}] done", flush=True)

        overall = aggregate_metrics(per_query_rows)
        by_category: dict[str, dict[str, float]] = {}
        for cat in CATEGORY_LABELS:
            cat_rows = [r for r in per_query_rows if r["category"] == cat]
            if cat_rows:
                by_category[cat] = aggregate_metrics(cat_rows)

        print(
            f"    => PoolRecall={overall['pool_recall']*100:.1f}%, "
            f"Recall@5={overall['recall_5']*100:.1f}%, "
            f"Recall@8={overall['recall_8']*100:.1f}%, "
            f"MRR@8={overall['mrr_8']:.4f}, "
            f"NDCG@8={overall['ndcg_8']:.4f}, "
            f"Pair-Hit@8={overall['pair_hit_8']*100:.1f}%, "
            f"AvgLat={overall['effective_latency_ms']:.1f}ms",
            flush=True,
        )

        exp_results.append(
            {
                "name": exp_name,
                "desc": exp_spec["desc"],
                "flags": flags,
                "overall": overall,
                "by_category": by_category,
                "per_query": per_query_rows,
            }
        )

    cat_dist_str = " / ".join(
        f"{k.split('_')[0]}类 {cat_counts.get(k, 0)} 题" for k in CATEGORY_LABELS
    )
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "meta": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "eval_file": str(eval_path),
            "total_queries": len(samples),
            "category_counts": cat_counts,
            "category_distribution": cat_dist_str,
            "embedding_model": raw_emb.model_name,
            "rerank_model": rerank_prov.model_name,
            "embedding_api_calls_actual": cached_emb.api_calls,
            "offline": offline,
        },
        "experiments": exp_results,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    cached_emb.save_disk_cache()
    md_text = render_markdown_report(report)
    md_ts_path = report_dir / f"ablation_report_{ts}.md"
    md_latest_path = report_dir / "ablation_report_latest.md"
    json_ts_path = report_dir / f"ablation_report_{ts}.json"
    json_latest_path = report_dir / "ablation_report_latest.json"

    md_ts_path.write_text(md_text, encoding="utf-8")
    md_latest_path.write_text(md_text, encoding="utf-8")
    json_payload = json.dumps(report, ensure_ascii=False, indent=2)
    json_ts_path.write_text(json_payload, encoding="utf-8")
    json_latest_path.write_text(json_payload, encoding="utf-8")

    print(f"\n[DONE] Markdown report: {md_latest_path}")
    print(f"[DONE] JSON report:     {json_latest_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--offline", action="store_true", help="Run offline smoke test without API calls")
    args = parser.parse_args()

    run_ablation(
        args.config.resolve(),
        args.eval_file.resolve(),
        args.report_dir.resolve(),
        offline=args.offline,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
