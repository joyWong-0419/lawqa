"""CLI tool for interactive & traceable legal retrieval (supports QA and Contract Clause modes)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.pipeline import LegalRetrievalPipeline  # noqa: E402


DEFAULT_CONFIG = ROOT / "config" / "retrieval_config.json"


def print_result(result, *, show_trace: bool = False) -> None:
    adapted = result.trace.adapted_query
    print("=" * 88)
    print(f"Mode: {adapted.mode} ({adapted.adapter_backend}) | ContractType: {adapted.contract_type or '未限定'}")
    if len(adapted.sub_queries) > 1 or adapted.mode == "contract_clause":
        print(f"Decomposed Sub-Queries ({len(adapted.sub_queries)}):")
        for sq in adapted.sub_queries:
            print(f"  - [{sq.sub_query_id}] ({sq.clause_type}) {sq.query_text}")
            if sq.risk_focus:
                print(f"      风险关注: {sq.risk_focus}")
    print("-" * 88)
    for rank, art in enumerate(result.articles, start=1):
        chap = " > ".join(art.chapter_path) if art.chapter_path else "正文"
        pair_tag = f" [PAIR-PROTECTED: {art.pairing_reason}]" if art.pairing_protected else ""
        print(
            f"[{rank}] {art.citation} ({art.version_id}) | score={art.final_score:.4f}{pair_tag}\n"
            f"    位阶: {art.hierarchy_label} | 施行: {art.base_effective_from} | 章节: {chap}"
        )
        if art.supersedes_note:
            print(f"    适用说明: {art.supersedes_note}")
        if art.topics:
            print(f"    主题标签: {' / '.join(art.topics)}")
        print(f"    命中来源: {', '.join(art.sources)} | 子问题: {', '.join(art.matched_sub_queries)}")
        snippet = art.text.replace("\n", " ")
        print(f"    条文内容: {snippet[:180]}{'...' if len(snippet) > 180 else ''}")
        if art.related_articles:
            rel_strs = [
                f"{'->' if r.direction == 'outgoing' else '<-'} {r.citation}[{r.ref_type}]"
                f"{'*' if r.in_final_results else ''}"
                for r in art.related_articles[:6]
            ]
            print(f"    关联图谱: {' ; '.join(rel_strs)}")

    if show_trace:
        print("-" * 88)
        print("TRACE SUMMARY:")
        print(f"  Latency (ms): {result.trace.latency_ms}")
        print(
            f"  Merged candidates: {result.trace.merged_candidate_count} | "
            f"Graph 1-Hop added: {result.trace.graph_added_count} | "
            f"Closure 2-Hop added: {result.trace.graph_closure_added_count}"
        )
        if result.trace.pairing_events:
            print("  Pairing Protection Events:")
            for ev in result.trace.pairing_events:
                print(f"    {ev}")
        for sqt in result.trace.sub_query_traces:
            print(
                f"  SubQuery {sqt['sub_query_id']}: seeds={sqt['seed_count']}, "
                f"after_graph={sqt['pool_after_graph']}, "
                f"anchors={sqt['route']['anchor_ids']}, "
                f"pref_laws={sqt['route']['preferred_law_ids']}"
            )
    print("=" * 88)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--query", type=str, default=None, help="Query or contract clause text")
    parser.add_argument("--clause-file", type=Path, default=None, help="Path to text file containing a long contract clause")
    parser.add_argument("--mode", choices=["auto", "qa", "contract_clause"], default="auto")
    parser.add_argument("--contract-type", type=str, default=None)
    parser.add_argument("--clause-type", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--offline", action="store_true", help="Run with offline hash embedding & lexical rerank (no API key required)")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--no-closure", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-pairing", action="store_true")
    args = parser.parse_args()

    text = args.query
    if not text and args.clause_file:
        text = args.clause_file.read_text(encoding="utf-8").strip()
    if not text:
        parser.error("Provide --query or --clause-file")

    pipeline = LegalRetrievalPipeline.from_config(args.config.resolve(), offline_mode=args.offline)
    result = pipeline.retrieve(
        text,
        mode=args.mode,
        contract_type=args.contract_type,
        clause_type=args.clause_type,
        top_k=args.top_k,
        enable_graph=not args.no_graph,
        enable_graph_closure=not args.no_closure,
        enable_rerank=not args.no_rerank,
        enable_pairing_protection=not args.no_pairing,
    )
    if args.as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print_result(result, show_trace=args.trace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
