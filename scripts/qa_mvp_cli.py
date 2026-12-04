"""Interactive & transparent CLI for the Legal QA MVP (retrieval Top-K -> DeepSeek OpenAI SDK -> citation verifier)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qa import (  # noqa: E402
    DeepSeekQAGenerator,
    OfflineDemoGenerator,
    build_evidence_context,
    verify_answer,
)
from src.retrieval.pipeline import LegalRetrievalPipeline  # noqa: E402


DEFAULT_CONFIG = ROOT / "config" / "retrieval_config.json"


def run_qa(
    pipeline: LegalRetrievalPipeline,
    generator: DeepSeekQAGenerator,
    query: str,
    *,
    top_k: int = 8,
    db_path: Path | None = None,
) -> dict[str, Any]:
    result = pipeline.retrieve(query, top_k=top_k)
    context = build_evidence_context(result.articles)
    messages = generator.build_messages(query, context)
    answer = generator.generate(query, context)
    report = verify_answer(answer, context, query=query, db_path=db_path)
    return {"query": query, "result": result, "context": context, "messages": messages, "answer": answer, "report": report}


def print_run(out: dict[str, Any], *, show_prompt: bool, show_thinking: bool, show_retrieval: bool) -> None:
    context = out["context"]
    answer = out["answer"]
    report = out["report"]
    print("=" * 88)
    print(f"问题：{out['query']}")
    if show_retrieval:
        print("-" * 88)
        print(f"【1. 检索与证据编排（共 {len(context.cards)} 条）】")
        for c in context.cards:
            print(f"  [{c.evidence_id}] {c.citation} | 施行: {c.base_effective_from} | score={c.article.final_score:.4f}")
        if context.has_construction_conflict_pair:
            print("  ⚠ 已触发新旧建工解释冲突警示：以2026《建工解释（二）》为准")
    if show_prompt:
        print("-" * 88)
        print("【2. 发送给 DeepSeek 的完整 Prompt】")
        print("[SYSTEM PROMPT]")
        print(out["messages"][0]["content"])
        print("[USER PROMPT]")
        print(out["messages"][1]["content"])
    if show_thinking and answer.reasoning_content:
        print("-" * 88)
        print("【思考过程 (reasoning_content)】")
        print(answer.reasoning_content.strip())
    print("-" * 88)
    status = "超出法规库边界拒答" if answer.is_out_of_scope else "正常作答"
    tok_str = f"{answer.prompt_tokens}/{answer.completion_tokens}"
    if answer.reasoning_tokens is not None:
        tok_str += f" (含思考 {answer.reasoning_tokens})"
    print(f"【3. DeepSeek 结构化法律回答】 状态：{status} | 模型：{answer.model_name} | "
          f"耗时：{answer.latency_ms}ms | tokens(prompt/completion)：{tok_str}")
    if answer.is_out_of_scope and answer.out_of_scope_reason:
        print(f"拒答原因：{answer.out_of_scope_reason}")
    print(f"\n● 结论摘要：\n{answer.conclusion}")
    if answer.analysis:
        print(f"\n● 法律分析：\n{answer.analysis}")
    if answer.citations:
        print("\n● 精确法条依据：")
        for c in answer.citations:
            print(f"  [{c.evidence_id}] {c.citation}\n      原文摘录：\"{c.verbatim_quote}\"\n      适用说明：{c.application}")
    if answer.risk_tips:
        print("\n● 实务风险与边界提示：")
        for t in answer.risk_tips:
            print(f"  - {t}")
    print("-" * 88)
    print("【4. 引用与防错位审计报告（Python Verifier）】")
    print("[PASS 零幻觉/零错位核验通过]" if report.passed else "[FAIL 检出引用异常]")
    for c in report.citation_checks:
        print(f"  依据 [{c.evidence_id}] {c.citation}: [{c.status}] {c.message}")
    inline_non_pass = [c for c in report.inline_checks if c.status != "PASS"]
    inline_pass = len(report.inline_checks) - len(inline_non_pass)
    print(f"  正文内联引用：通过 {inline_pass} 处，异常 {len(inline_non_pass)} 处")
    for c in inline_non_pass:
        print(f"    [{c.status}] {c.message}")
    print("=" * 88)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--interactive", "-i", action="store_true")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--model", type=str, default=None, help="默认 deepseek-flash，可改为 deepseek-chat 等")
    parser.add_argument("--reasoning-effort", choices=["none", "low", "high", "max"], default="high")
    parser.add_argument("--no-thinking", action="store_true", help="关闭深度思考模式")
    parser.add_argument("--show-thinking", action="store_true", help="打印模型的思考过程 reasoning_content")
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--no-retrieval-summary", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not args.query and not args.interactive:
        parser.error("Provide --query or --interactive")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    db_path = (ROOT / cfg.get("paths", {}).get("db_path", "data/legal_sources_civil_code.sqlite")).resolve()
    pipeline = LegalRetrievalPipeline.from_config(args.config.resolve(), offline_mode=args.offline)
    generator = DeepSeekQAGenerator(
        model=args.model,
        thinking=not args.no_thinking,
        reasoning_effort=args.reasoning_effort,
        completion_fn=OfflineDemoGenerator() if args.offline else None,
    )

    def handle(q: str) -> None:
        out = run_qa(pipeline, generator, q, top_k=args.top_k, db_path=db_path)
        if args.as_json:
            print(json.dumps(
                {"query": q, "context": out["context"].to_dict(), "answer": out["answer"].to_dict(),
                 "report": out["report"].to_dict()}, ensure_ascii=False, indent=2))
        else:
            print_run(
                out,
                show_prompt=args.show_prompt,
                show_thinking=args.show_thinking,
                show_retrieval=not args.no_retrieval_summary,
            )

    if args.query:
        handle(args.query)
    if args.interactive:
        while True:
            try:
                q = input("\n请输入法律问题（q 退出）> ").strip()
            except EOFError:
                break
            if not q or q.lower() in {"q", "exit", "quit"}:
                break
            handle(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
