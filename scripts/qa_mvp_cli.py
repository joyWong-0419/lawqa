"""Interactive & transparent CLI for the Legal QA (Agentic RAG: DeepSeek streaming tool calling -> retrieval tools -> citation verifier)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, TextIO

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
    """Agentic flow: consumes the unified streaming generator and returns the final structured bundle."""
    pool = EvidencePool()
    tool_executor = LegalToolExecutor(pipeline, pool)
    finish_ev = None
    for ev in generator.generate_stream(query, tool_executor=tool_executor, db_path=db_path):
        if ev.type == "finish":
            finish_ev = ev
    if finish_ev is None or finish_ev.answer is None or finish_ev.context is None or finish_ev.report is None:
        raise RuntimeError("流式生成未返回最终 finish 事件")
    return {
        "query": query,
        "context": finish_ev.context,
        "messages": list(generator.last_messages),
        "answer": finish_ev.answer,
        "report": finish_ev.report,
    }


def _print_messages(messages: list[dict[str, Any]], *, out_stream: TextIO | None = None) -> None:
    stream = out_stream if out_stream is not None else sys.stdout

    def wl(text: str = "") -> None:
        stream.write(text + "\n")
        stream.flush()

    for m in messages:
        role = m.get("role")
        if role == "system":
            wl("[SYSTEM]")
            wl(m.get("content", ""))
        elif role == "user":
            wl("[USER]")
            wl(m.get("content", ""))
        elif role == "assistant" and m.get("tool_calls"):
            wl("[ASSISTANT tool_calls]")
            for tc in m["tool_calls"]:
                wl(f"  {tc['function']['name']}({tc['function']['arguments']})")
        elif role == "assistant":
            wl("[ASSISTANT final]")
            wl(m.get("content", ""))
        elif role == "tool":
            wl(f"[TOOL {m.get('tool_call_id', '')}]")
            wl(m.get("content", ""))


def stream_qa_cli(
    pipeline: LegalRetrievalPipeline,
    generator: DeepSeekQAGenerator,
    query: str,
    *,
    db_path: Path | None = None,
    show_prompt: bool = False,
    show_thinking: bool = False,
    show_retrieval: bool = True,
    history_path: Path | None = None,
    out_stream: TextIO | None = None,
) -> dict[str, Any]:
    """Run Agentic QA and stream thinking, retrieval sources, answer text, and verifier audit live."""
    stream = out_stream if out_stream is not None else sys.stdout
    is_tty = bool(getattr(stream, "isatty", lambda: False)())

    def w(text: str) -> None:
        stream.write(text)
        stream.flush()

    def wl(text: str = "") -> None:
        stream.write(text + "\n")
        stream.flush()

    pool = EvidencePool()
    tool_executor = LegalToolExecutor(pipeline, pool)

    wl("=" * 88)
    wl(f"问题：{query}")
    wl("-" * 88)
    wl("【1. Agent 实时思考与查证】")

    thinking_round: int | None = None
    thinking_chars = 0
    conflict_warned = False
    answer_header_shown = False
    active_field: str | None = None
    risk_tips_header_shown = False
    active_tip_index: int | None = None
    has_streamed_text = False
    finish_ev = None

    def close_thinking() -> None:
        nonlocal thinking_round, thinking_chars
        if thinking_round is not None:
            if show_thinking:
                wl("")
            elif is_tty:
                wl(f"\r  💭 第{thinking_round}轮思考完成 (共 {thinking_chars} 字)      ")
            else:
                wl(f" 完成 (共 {thinking_chars} 字)")
            thinking_round = None
            thinking_chars = 0

    def close_answer_line() -> None:
        nonlocal has_streamed_text
        if has_streamed_text:
            wl("")
            has_streamed_text = False

    for ev in generator.generate_stream(query, tool_executor=tool_executor, db_path=db_path):
        if ev.type == "reasoning_delta":
            r = ev.data["round"]
            delta = ev.data.get("delta") or ""
            if not delta:
                continue
            if thinking_round != r:
                close_thinking()
                thinking_round = r
                thinking_chars = 0
                if show_thinking:
                    wl(f"  💭 [第{r}轮思考]")
                    w("  ")
                elif not is_tty:
                    w(f"  💭 第{r}轮深度思考中...")
            thinking_chars += len(delta)
            if show_thinking:
                w(delta.replace("\n", "\n  "))
            elif is_tty:
                w(f"\r  💭 第{r}轮深度思考中 (已推理 {thinking_chars} 字)...")

        elif ev.type == "tool_call":
            close_thinking()
            if show_retrieval:
                args_str = json.dumps(ev.data.get("arguments") or {}, ensure_ascii=False)
                w(f"  🔍 第{ev.data['round']}轮调用 {ev.data['tool_name']}({args_str}) ...")

        elif ev.type == "source":
            close_thinking()
            if show_retrieval:
                new_cards = ev.data.get("new_cards") or []
                new_ids = [c["evidence_id"] for c in new_cards]
                reused_ids = ev.data.get("reused_evidence_ids") or []
                note = f" | {ev.data['note']}" if ev.data.get("note") else ""
                wl(f" -> 新增 {new_ids} / 复用 {reused_ids} ({ev.data['latency_ms']}ms){note}")
                for c in new_cards:
                    wl(f"    [{c['evidence_id']}] {c['citation']} | 施行: {c['base_effective_from']}")
                if ev.data.get("has_construction_conflict_pair") and not conflict_warned:
                    conflict_warned = True
                    wl("  ⚠ 已触发新旧建工解释冲突警示：以2026《建工解释（二）》为准")

        elif ev.type == "chat_delta":
            close_thinking()
            delta = ev.data.get("delta") or ""
            if not delta:
                continue
            if not answer_header_shown:
                wl("-" * 88)
                wl("💬 助手回复：")
                answer_header_shown = True
            w(delta)
            has_streamed_text = True

        elif ev.type == "field_delta":
            close_thinking()
            fname = ev.data["field"]
            delta = ev.data.get("delta") or ""
            idx = ev.data.get("index")
            if not delta:
                continue
            if not answer_header_shown:
                wl("-" * 88)
                wl("【2. DeepSeek 结构化法律回答】")
                answer_header_shown = True
            if fname == "conclusion":
                if active_field != "conclusion":
                    wl("\n● 结论摘要：" if active_field is None else "\n\n● 结论摘要：")
                    active_field = "conclusion"
                w(delta)
                has_streamed_text = True
            elif fname == "analysis":
                if active_field != "analysis":
                    wl("\n● 法律分析：" if active_field is None else "\n\n● 法律分析：")
                    active_field = "analysis"
                w(delta)
                has_streamed_text = True
            elif fname == "risk_tips":
                if not risk_tips_header_shown:
                    wl("\n● 实务风险与边界提示：" if active_field is None else "\n\n● 实务风险与边界提示：")
                    risk_tips_header_shown = True
                    active_field = "risk_tips"
                if active_tip_index != idx:
                    if active_tip_index is not None:
                        wl("")
                    w("  - ")
                    active_tip_index = idx
                w(delta)
                has_streamed_text = True

        elif ev.type == "repair_start":
            close_thinking()
            close_answer_line()
            wl(f"\n🔄 [Verifier 检出引用异常，触发第 {ev.data['attempt']} 次自动查证自修]")
            for err in ev.data.get("errors") or []:
                wl(f"   - {err}")
            wl("  --- 正在重新查证并输出修正版 ---")
            answer_header_shown = False
            active_field = None
            risk_tips_header_shown = False
            active_tip_index = None
            has_streamed_text = False

        elif ev.type == "finish":
            finish_ev = ev
            close_thinking()
            close_answer_line()
            answer = ev.answer
            context = ev.context
            report = ev.report
            if answer is None or context is None or report is None:
                raise RuntimeError("finish 事件缺少完整结果对象")

            if not answer_header_shown:
                wl("-" * 88)
                if answer.mode == "chat":
                    wl("💬 助手回复：")
                    wl(answer.conclusion)
                else:
                    wl("【2. DeepSeek 结构化法律回答】")
                    if answer.conclusion:
                        wl(f"\n● 结论摘要：\n{answer.conclusion}")
                    if answer.analysis:
                        wl(f"\n● 法律分析：\n{answer.analysis}")
                    if answer.risk_tips:
                        wl("\n● 实务风险与边界提示：")
                        for t in answer.risk_tips:
                            wl(f"  - {t}")
                answer_header_shown = True

            if answer.mode == "legal_qa" and answer.citations:
                wl("\n● 核心法律依据：")
                for c in answer.citations:
                    wl(f"  [{c.evidence_id}] {c.citation}\n      规定：\"{c.verbatim_quote}\"")

            mode_label = "直接对话" if answer.mode == "chat" else "法律查证问答"
            tok_str = f"{answer.prompt_tokens}/{answer.completion_tokens}"
            if answer.reasoning_tokens is not None:
                tok_str += f" (含思考 {answer.reasoning_tokens})"
            wl(
                f"\n[模式：{mode_label} | 模型：{answer.model_name} | 耗时：{answer.latency_ms}ms | "
                f"tokens(prompt/completion)：{tok_str}]"
            )

            if show_prompt:
                wl("-" * 88)
                wl("【完整多轮对话（messages）】")
                _print_messages(list(generator.last_messages), out_stream=stream)

            if answer.mode == "legal_qa" or not report.passed:
                wl("-" * 88)
                wl("【3. 引用与防错位审计报告（Python Verifier）】")
                wl("[PASS 零幻觉/零错位核验通过]" if report.passed else "[FAIL 检出引用异常]")
                for c in report.citation_checks:
                    wl(f"  依据 [{c.evidence_id}] {c.citation}: [{c.status}] {c.message}")
                inline_non_pass = [c for c in report.inline_checks if c.status != "PASS"]
                inline_pass = len(report.inline_checks) - len(inline_non_pass)
                wl(f"  正文内联引用：通过 {inline_pass} 处，异常 {len(inline_non_pass)} 处")
                for c in inline_non_pass:
                    wl(f"    [{c.status}] {c.message}")

            if history_path is not None:
                saved = append_qa_history(
                    history_path, query=query, context=context, answer=answer, report=report
                )
                wl(f"💾 本次问答已保存至: {saved}")
            wl("=" * 88)

    if finish_ev is None or finish_ev.answer is None or finish_ev.context is None or finish_ev.report is None:
        raise RuntimeError("流式生成未返回最终 finish 事件")
    return {
        "query": query,
        "context": finish_ev.context,
        "messages": list(generator.last_messages),
        "answer": finish_ev.answer,
        "report": finish_ev.report,
    }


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
    mode_label = "直接对话" if answer.mode == "chat" else "法律查证问答"
    tok_str = f"{answer.prompt_tokens}/{answer.completion_tokens}"
    if answer.reasoning_tokens is not None:
        tok_str += f" (含思考 {answer.reasoning_tokens})"
    if answer.mode == "chat":
        print(f"【3. 助手直接回复】 模式：{mode_label} | 模型：{answer.model_name} | "
              f"耗时：{answer.latency_ms}ms | tokens(prompt/completion)：{tok_str}")
        print(f"\n{answer.conclusion}")
    else:
        print(f"【3. DeepSeek 结构化法律回答】 模式：{mode_label} | 模型：{answer.model_name} | "
              f"耗时：{answer.latency_ms}ms | tokens(prompt/completion)：{tok_str}")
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
    if answer.mode == "legal_qa" or not report.passed:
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
        rec_mode = rec.get("mode") or ("chat" if rec.get("is_out_of_scope") else "legal_qa")
        mode_text = "直接对话" if rec_mode == "chat" else "法律查证问答"
        print("=" * 88)
        print(f"[{rec.get('timestamp')}] 问题：{rec.get('query')}")
        print(f"模式：{mode_text} | 核验：{'PASS' if rec.get('passed') else 'FAIL'} | "
              f"模型：{rec.get('model_name')} | 耗时：{rec.get('latency_ms')}ms | 工具调用 {len(rec.get('tool_calls_trace', []))} 次 | "
              f"自修 {rec.get('verify_retry_count', 0)} 次")
        if rec_mode == "chat":
            print(f"\n{ans.get('conclusion', '')}")
        else:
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
    parser.add_argument("--show-thinking", action="store_true", help="实时展开打印模型的思考过程 reasoning_content")
    parser.add_argument("--show-prompt", action="store_true", help="打印完整多轮 messages（含工具调用与工具返回）")
    parser.add_argument("--no-retrieval-summary", action="store_true")
    parser.add_argument("--no-stream", action="store_true", help="关闭实时流式输出，使用整块批处理打印")
    parser.add_argument("--sse", action="store_true", help="按标准 SSE (event/data) 帧格式实时输出事件流")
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
        if args.sse:
            pool = EvidencePool()
            tool_executor = LegalToolExecutor(pipeline, pool)
            for ev in generator.generate_stream(q, tool_executor=tool_executor, db_path=db_path):
                sys.stdout.write(ev.to_sse())
                sys.stdout.flush()
                if ev.type == "finish" and not args.no_save_history and ev.answer and ev.context and ev.report:
                    append_qa_history(
                        args.history_file, query=q, context=ev.context, answer=ev.answer, report=ev.report
                    )
            return

        if args.as_json or args.no_stream:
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
            return

        stream_qa_cli(
            pipeline,
            generator,
            q,
            db_path=db_path,
            show_prompt=args.show_prompt,
            show_thinking=args.show_thinking,
            show_retrieval=not args.no_retrieval_summary,
            history_path=None if args.no_save_history else args.history_file,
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
