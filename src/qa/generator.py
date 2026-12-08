"""Agentic legal QA generator: DeepSeek (OpenAI SDK) + tool calling + verifier self-correction.

How one question flows through `DeepSeekQAGenerator.generate()`:
1. messages = [system prompt, user question]            (NO pre-retrieved cards any more)
2. Agent loop (<= max_tool_rounds):
     model thinks -> may return `tool_calls` (search_laws / get_article)
     -> LegalToolExecutor runs them against the local retrieval pipeline
     -> real law cards ([E1], [E2]...) go back as `tool` messages -> model continues
     -> no more tool_calls => final JSON answer
3. Verifier self-correction (<= max_verify_retries): if verify_answer() finds an unverified citation /
   misaligned quote / wrong number, feed the errors back so the model can re-check with tools and fix it.
4. Everything is packed into a GeneratedAnswer (with tool trace, tokens, reasoning).

DeepSeek thinking-mode rules honoured here:
- when `tools` are sent, every earlier assistant message must carry its `reasoning_content` (else HTTP 400)
- `tool_choice` stays default (auto); never "required" in thinking mode
- `response_format=json_object` is only used on the final no-tools synthesis request
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from src.retrieval.providers import load_dotenv_if_present

from .tools import LEGAL_TOOLS_SCHEMA, LegalToolExecutor


SYSTEM_PROMPT = """你是中国民商事合同法律问答助手。本地法规库覆盖《民法典》及7部合同类司法解释（合同编通则、买卖、城镇房屋租赁、技术、建工解释一、建工解释二[2026]、融资租赁）。

【边界与引证规则】
1. 请结合民商法原理与实务直接解答问题；但凡在任何字段点名具体《法名》第X条，必须先经工具查证取得 [E#] 卡片，严禁凭记忆写出未经查证或库外法规的条号。
2. 完全超出上述民事合同/民法典范围的问题（如刑事、劳动争议、公司治理、行政法等），无需检索，直接设 "is_out_of_scope": true、"citations": [] 并说明覆盖范围；部分涉及库外领域的，仅就库内有据部分引证作答，超界部分在 "risk_tips" 提示另查相关法规（不写库外条号）。

【输出格式】查证完成后，最终回复只输出一个合法的 json 对象：
{
  "is_out_of_scope": false,
  "out_of_scope_reason": "",
  "conclusion": "核心结论",
  "citations": [
    {
      "evidence_id": "E1",
      "citation": "《民法典》第X条",
      "verbatim_quote": "正文中实际援引的该条原文原句（从[E1]逐字摘录，勿改写；未在正文引用的卡片勿列入）"
    }
  ],
  "analysis": "法律论证与适用分析",
  "risk_tips": ["实务风险或法规边界提示"]
}"""

FINAL_JSON_REQUEST = "工具查证阶段结束，请立即基于目前已查证的法条证据卡片，按系统要求输出最终合法的 json 对象。"


def build_user_prompt(query: str) -> str:
    return query.strip()


@dataclass
class CitedBasis:
    evidence_id: str
    citation: str
    verbatim_quote: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GeneratedAnswer:
    is_out_of_scope: bool = False
    out_of_scope_reason: str = ""
    conclusion: str = ""
    citations: list[CitedBasis] = field(default_factory=list)
    analysis: str = ""
    risk_tips: list[str] = field(default_factory=list)
    reasoning_content: str = ""
    raw_json: dict[str, Any] = field(default_factory=dict)
    model_name: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    tool_calls_trace: list[dict[str, Any]] = field(default_factory=list)
    verify_retry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citations"] = [c.to_dict() for c in self.citations]
        return d


def _strip_fences(content: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)


def _extract_json_dict(content: str) -> dict[str, Any]:
    """Parse the model's final text into a dict (tolerates code fences / surrounding text)."""
    text = _strip_fences(content or "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("模型输出中未找到合法 JSON")
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"模型输出 JSON 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("模型输出 JSON 顶层不是对象")
    return data


def parse_answer_json(data: dict[str, Any]) -> GeneratedAnswer:
    """把模型返回的 JSON 字典解析为结构化 GeneratedAnswer 对象。"""
    citations: list[CitedBasis] = []
    for item in data.get("citations") or []:
        if not isinstance(item, dict):
            continue
        citations.append(
            CitedBasis(
                evidence_id=str(item.get("evidence_id", "")).strip(),
                citation=str(item.get("citation", "")).strip(),
                verbatim_quote=str(item.get("verbatim_quote", "")).strip(),
            )
        )
    tips_raw = data.get("risk_tips") or []
    if isinstance(tips_raw, str):
        tips = [tips_raw] if tips_raw.strip() else []
    else:
        tips = [str(t).strip() for t in tips_raw if str(t).strip()]
    oos = data.get("is_out_of_scope", False)
    if isinstance(oos, str):
        oos = oos.strip().lower() in {"true", "1", "yes"}
    return GeneratedAnswer(
        is_out_of_scope=bool(oos),
        out_of_scope_reason=str(data.get("out_of_scope_reason", "") or ""),
        conclusion=str(data.get("conclusion", "") or ""),
        citations=citations,
        analysis=str(data.get("analysis", "") or ""),
        risk_tips=tips,
        raw_json=data,
    )


# chat_fn(messages, *, tools, force_json) -> {"content", "reasoning_content", "tool_calls", "usage"}
ChatFn = Callable[..., dict[str, Any]]


class DeepSeekQAGenerator:
    """Agentic QA generator on the official OpenAI SDK pointed at DeepSeek."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "DEEPSEEK_API_KEY",
        base_url: str | None = None,
        model: str | None = None,
        thinking: bool = True,
        reasoning_effort: str | None = "high",
        temperature: float = 0.1,
        max_tokens: int | None = None,
        timeout_sec: float = 120.0,
        max_tool_rounds: int = 4,
        max_verify_retries: int = 1,
        chat_fn: ChatFn | None = None,
    ) -> None:
        load_dotenv_if_present()
        self.api_key_env = api_key_env
        self.api_key = api_key or os.environ.get(api_key_env, "").strip()
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.model = model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-flash"
        self.thinking = False if (reasoning_effort and reasoning_effort.lower() == "none") else thinking
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.max_tool_rounds = max_tool_rounds
        self.max_verify_retries = max_verify_retries
        self.chat_fn = chat_fn
        self._client: OpenAI | None = None
        self.last_messages: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ low level
    def _get_client(self) -> OpenAI:
        if self._client is None:
            key = self.api_key or os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise RuntimeError(f"未找到密钥：请在 `.env` 中配置 {self.api_key_env}")
            self._client = OpenAI(api_key=key, base_url=self.base_url, timeout=self.timeout_sec)
        return self._client

    def build_initial_messages(self, query: str) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(query)},
        ]

    def _thinking_enabled(self) -> bool:
        return self.thinking or "reasoner" in self.model.lower()

    def _call_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        force_json: bool = False,
    ) -> dict[str, Any]:
        """One model call; returns {"content", "reasoning_content", "tool_calls", "usage"}."""
        if self.chat_fn is not None:
            return self.chat_fn(messages, tools=tools, force_json=force_json)

        client = self._get_client()
        create_kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False}
        if tools:
            create_kwargs["tools"] = tools  # tool_choice stays default "auto"
        elif force_json:
            create_kwargs["response_format"] = {"type": "json_object"}  # never together with tools
        if self.max_tokens is not None:
            create_kwargs["max_tokens"] = self.max_tokens

        if self._thinking_enabled():
            create_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            if self.reasoning_effort and self.reasoning_effort.lower() != "none":
                create_kwargs["reasoning_effort"] = self.reasoning_effort
        else:
            if "flash" in self.model.lower():
                create_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            create_kwargs["temperature"] = self.temperature

        response = client.chat.completions.create(**create_kwargs)
        msg = response.choices[0].message

        tool_calls: list[dict[str, Any]] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            tool_calls.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
            )

        usage: dict[str, Any] = {}
        if response.usage is not None:
            usage["prompt_tokens"] = response.usage.prompt_tokens
            usage["completion_tokens"] = response.usage.completion_tokens
            details = getattr(response.usage, "completion_tokens_details", None)
            if details is not None:
                usage["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)

        return {
            "content": msg.content or "",
            "reasoning_content": getattr(msg, "reasoning_content", None) or "",
            "tool_calls": tool_calls,
            "usage": usage,
        }

    @staticmethod
    def _add_usage(totals: dict[str, Any], usage: dict[str, Any]) -> None:
        for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            val = usage.get(key)
            if val is not None:
                totals[key] = (totals.get(key) or 0) + val

    # ------------------------------------------------------------------ agent loop
    def _run_agent_loop(
        self,
        messages: list[dict[str, Any]],
        tool_executor: LegalToolExecutor,
        *,
        max_rounds: int,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """Let the model call tools until it produces the final JSON. Mutates `messages`."""
        for _ in range(max_rounds):
            state["round"] += 1
            resp = self._call_chat(messages, tools=LEGAL_TOOLS_SCHEMA)
            self._add_usage(state["usage"], resp.get("usage") or {})
            if resp.get("reasoning_content"):
                state["reasoning_parts"].append(resp["reasoning_content"])

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.get("content") or ""}
            if self._thinking_enabled():
                assistant_msg["reasoning_content"] = resp.get("reasoning_content") or ""
            tool_calls = resp.get("tool_calls") or []
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
                messages.append(assistant_msg)
                for tc in tool_calls:
                    text, _ = tool_executor.execute(
                        tc["function"]["name"], tc["function"]["arguments"], round_idx=state["round"]
                    )
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
                continue

            messages.append(assistant_msg)
            try:
                return _extract_json_dict(resp.get("content") or "")
            except ValueError:
                break  # fall through to forced-JSON synthesis

        # tool budget exhausted (or final text was not JSON): ask for the final JSON without tools
        messages.append({"role": "user", "content": FINAL_JSON_REQUEST})
        state["round"] += 1
        resp = self._call_chat(messages, tools=None, force_json=True)
        self._add_usage(state["usage"], resp.get("usage") or {})
        if resp.get("reasoning_content"):
            state["reasoning_parts"].append(resp["reasoning_content"])
        final_msg: dict[str, Any] = {"role": "assistant", "content": resp.get("content") or ""}
        if self._thinking_enabled():
            final_msg["reasoning_content"] = resp.get("reasoning_content") or ""
        messages.append(final_msg)
        return _extract_json_dict(resp.get("content") or "")

    @staticmethod
    def _repair_prompt(errors: list[str]) -> str:
        lines = "\n".join(f"- {e}" for e in errors)
        return (
            "你的上一版回答未通过法条核验，检出以下问题：\n"
            f"{lines}\n\n"
            "请修正：1）对于未经查证的法条，请调用 get_article / search_laws 查证原文（若法规库中不存在或不适用，则删除该引用）；"
            "2）原文摘录（verbatim_quote）必须与卡片原文逐字一致，evidence_id 与法条名称必须对应；"
            "然后重新输出完整的、合法的 json 对象。"
        )

    # ------------------------------------------------------------------ public API
    def generate(
        self,
        query: str,
        *,
        tool_executor: LegalToolExecutor,
        db_path: Path | str | None = None,
    ) -> GeneratedAnswer:
        from .verifier import verify_answer  # local import: verifier imports GeneratedAnswer from this module

        t0 = time.perf_counter()
        messages = self.build_initial_messages(query)
        state: dict[str, Any] = {"round": 0, "usage": {}, "reasoning_parts": []}

        parsed = self._run_agent_loop(messages, tool_executor, max_rounds=self.max_tool_rounds, state=state)
        answer = parse_answer_json(parsed)

        retries = 0
        while retries < self.max_verify_retries:
            report = verify_answer(answer, tool_executor.pool.to_built_context(), query=query, db_path=db_path)
            if report.passed:
                break
            retries += 1
            messages.append({"role": "user", "content": self._repair_prompt(report.errors)})
            parsed = self._run_agent_loop(messages, tool_executor, max_rounds=2, state=state)
            answer = parse_answer_json(parsed)

        usage = state["usage"]
        answer.reasoning_content = "\n\n---\n".join(state["reasoning_parts"])
        answer.model_name = "offline-demo" if self.chat_fn is not None else self.model
        answer.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        answer.prompt_tokens = usage.get("prompt_tokens")
        answer.completion_tokens = usage.get("completion_tokens")
        answer.reasoning_tokens = usage.get("reasoning_tokens")
        answer.tool_calls_trace = [r.to_dict() for r in tool_executor.trace]
        answer.verify_retry_count = retries
        self.last_messages = messages
        return answer


class OfflineDemoGenerator:
    """离线测试替身：模拟「先调 search_laws，再摘录 E1」的两轮流程（不联网，仅用于测试与演示）。"""

    def __call__(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        force_json: bool = False,
    ) -> dict[str, Any]:
        tool_texts = [m.get("content", "") for m in messages if m.get("role") == "tool"]
        if tools and not tool_texts:
            query = next((m["content"] for m in messages if m.get("role") == "user"), "").strip()
            return {
                "content": "",
                "reasoning_content": "[OFFLINE-DEMO] 正在调用 search_laws 检索相关法条...",
                "tool_calls": [
                    {
                        "id": "offline-call-1",
                        "type": "function",
                        "function": {
                            "name": "search_laws",
                            "arguments": json.dumps({"query": query, "top_k": 6}, ensure_ascii=False),
                        },
                    }
                ],
                "usage": {},
            }

        found = re.search(r"\[E1\] ([^\n]+)\n.*?条文原文：\n([^\n]+)", "\n\n".join(tool_texts), flags=re.DOTALL)
        if not found:
            payload = {
                "is_out_of_scope": True,
                "out_of_scope_reason": "[OFFLINE-DEMO] 未检索到证据。",
                "conclusion": "[OFFLINE-DEMO] 未检索到证据。",
                "citations": [],
                "analysis": "",
                "risk_tips": [],
            }
        else:
            citation, first_line = found.group(1).strip(), found.group(2).strip()
            payload = {
                "is_out_of_scope": False,
                "out_of_scope_reason": "",
                "conclusion": "[OFFLINE-DEMO] 离线演示模式，未调用大模型，仅摘录首条证据。",
                "citations": [
                    {
                        "evidence_id": "E1",
                        "citation": citation,
                        "verbatim_quote": first_line.split("。")[0],
                    }
                ],
                "analysis": f"[OFFLINE-DEMO] 首条证据为{citation}。",
                "risk_tips": ["[OFFLINE-DEMO] 本输出非真实模型回答。"],
            }
        return {
            "content": json.dumps(payload, ensure_ascii=False),
            "reasoning_content": "[OFFLINE-DEMO] 已获得检索证据，直接摘录首条。",
            "tool_calls": [],
            "usage": {},
        }
