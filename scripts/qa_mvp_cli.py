"""Interactive & transparent CLI for the Legal QA (Agentic RAG: DeepSeek tool calling -> retrieval tools -> citation verifier)."""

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
    EvidencePool,
    LegalToolExecutor,
    OfflineDemoGenerator,
    append_qa_history,
    load_recent_history,
    verify_answer,
)
from src.retrieval.pipeline import LegalRetrievalPipeline  # noqa: E402


DEFAULT_CONFIG = ROOT / "config" / "retrieval_config.json"
DEFAULT_HISTORY = ROOT / "logs" / "qa_history.jsonl"


def run_qa(
    pipeline: LegalRetrievalPipeline,
    generator: DeepSeekQAGenerator,
    query: str,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Agentic flow: the model decides when to call search_laws / get_article; evidence accumulates in the pool."""
    pool = EvidencePool()
    tool_executor = LegalToolExecutor(pipeline, pool)
    answer = generator.generate(query, tool_executor=tool_executor, db_path=db_path)
    context = pool.to_built_context()
    report = verify_answer(answer, context, query=query, db_path=db_path)
    return {
        "query": query,
        "context": context,
        "messages": list(generator.last_messages),
        "answer": answer,
        "report": report,
    }


def _print_messages(messages: list[dict[str, Any]]) -> None:
    for m in messages:
        role = m.get("role")
        if role == "system":
            print("[SYSTEM]")
            print(m.get("content", ""))
        elif role == "user":
            print("[USER]")
            print(m.get("content", ""))
        elif role == "assistant" and m.get("tool_calls"):
            print("[ASSISTANT tool_calls]")
            for tc in m["tool_calls"]:
                print(f"  {tc['function']['name']}({tc['function']['arguments']})")
        elif role == "assistant":
            print("[ASSISTANT final]")
            print(m.get("content", ""))
        elif role == "tool":
            print(f"[TOOL {m.get('tool_call_id', '')}]")
            print(m.get("content", ""))


def print_run(
    out: dict[str, Any],
    *,
    show_prompt: bool,
    show_thinking: bool,
    show_retrieval: bool,
    history_path: Path | None = None,
) -> None:
    context = out["context"]
    answer = out["answer"]
    report = out["report"]
    print("=" * 88)
    print(f"问题：{out['query']}")
    if show_retrieval:
        print("-" * 88)
        print("【1. Agent 自主查证轨迹与动态证据池】")
        if answer.tool_calls_trace:
            for t in answer.tool_calls_trace:
                note = f" | {t['note']}" if t.get("note") else ""
                print(
                    f"  第{t['round_idx']}轮调用 {t['tool_name']}({json.dumps(t['arguments'], ensure_ascii=False)}) "
                    f"-> 新增 {t['new_evidence_ids']} / 复用 {t['reused_evidence_ids']} ({t['latency_ms']}ms){note}"
                )
        else:
            print("  （本轮模型未调用检索工具）")
        print(f"  动态证据池共 {len(context.cards)} 条：")
        for c in context.cards:
            print(f"    [{c.evidence_id}] {c.citation} | 施行: {c.base_effective_from}")
        if context.has_construction_conflict_pair:
            print("  ⚠ 已触发新旧建工解释冲突警示：以2026《建工解释（二）》为准")
        if answer.verify_retry_count > 0:
            print(f"  🔄 已触发 Verifier 自动核验自修 {answer.verify_retry_count} 次")
    if show_prompt:
        print("-" * 88)
        print("【2. 与 DeepSeek 的完整多轮对话（messages）】")
        _print_messages(out["messages"])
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
        print("\n● 核心法律依据：")
        for c in answer.citations:
            print(f"  [{c.evidence_id}] {c.citation}\n      规定：\"{c.verbatim_quote}\"")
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
    if history_path is not None:
        print(f"💾 本次问答已保存至: {history_path}")
    print("=" * 88)


def print_recent(history_path: Path, limit: int) -> None:
    records = load_recent_history(history_path, limit)
    if not records:
        print(f"（暂无历史记录：{history_path}）")
        return
    for rec in records:
        ans = rec.get("answer", {})
        print("=" * 88)
        print(f"[{rec.get('timestamp')}] 问题：{rec.get('query')}")
        print(f"状态：{'拒答' if rec.get('is_out_of_scope') else '作答'} | 核验：{'PASS' if rec.get('passed') else 'FAIL'} | "
              f"模型：{rec.get('model_name')} | 耗时：{rec.get('latency_ms')}ms | 工具调用 {len(rec.get('tool_calls_trace', []))} 次 | "
              f"自修 {rec.get('verify_retry_count', 0)} 次")
        print(f"\n● 结论摘要：\n{ans.get('conclusion', '')}")
        if ans.get("analysis"):
            print(f"\n● 法律分析：\n{ans['analysis']}")
        if ans.get("citations"):
            print("\n● 核心法律依据：")
            for c in ans["citations"]:
                print(f"  [{c.get('evidence_id')}] {c.get('citation')}\n      规定：\"{c.get('verbatim_quote', '')}\"")
        for t in ans.get("risk_tips", []):
            print(f"  - {t}")
    print("=" * 88)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--interactive", "-i", action="store_true")
    parser.add_argument("--model", type=str, default=None, help="默认 deepseek-flash，可改为 deepseek-chat 等")
    parser.add_argument("--reasoning-effort", choices=["none", "low", "high", "max"], default="high")
    parser.add_argument("--no-thinking", action="store_true", help="关闭深度思考模式")
    parser.add_argument("--show-thinking", action="store_true", help="打印模型的思考过程 reasoning_content")
    parser.add_argument("--show-prompt", action="store_true", help="打印完整多轮 messages（含工具调用与工具返回）")
    parser.add_argument("--no-retrieval-summary", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-tool-rounds", type=int, default=4, help="模型最多自主调用工具的轮数")
    parser.add_argument("--verify-retries", type=int, default=1, help="核验失败后自动让模型自修的最大次数（0 关闭）")
    parser.add_argument("--history-file", type=Path, default=DEFAULT_HISTORY, help="问答历史 JSONL 路径")
    parser.add_argument("--no-save-history", action="store_true", help="不保存本次问答历史")
    parser.add_argument("--recent", type=int, default=0, help="查看最近 N 条历史问答后退出")
    args = parser.parse_args()

    if args.recent > 0:
        print_recent(args.history_file, args.recent)
        return 0
    if not args.query and not args.interactive:
        parser.error("Provide --query, --interactive or --recent N")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    db_path = (ROOT / cfg.get("paths", {}).get("db_path", "data/legal_sources_civil_code.sqlite")).resolve()
    pipeline = LegalRetrievalPipeline.from_config(args.config.resolve(), offline_mode=args.offline)
    generator = DeepSeekQAGenerator(
        model=args.model,
        thinking=not args.no_thinking,
        reasoning_effort=args.reasoning_effort,
        max_tool_rounds=args.max_tool_rounds,
        max_verify_retries=args.verify_retries,
        chat_fn=OfflineDemoGenerator() if args.offline else None,
    )

    def handle(q: str) -> None:
        out = run_qa(pipeline, generator, q, db_path=db_path)
        saved: Path | None = None
        if not args.no_save_history:
            saved = append_qa_history(
                args.history_file, query=q, context=out["context"], answer=out["answer"], report=out["report"]
            )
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
                history_path=saved,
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
