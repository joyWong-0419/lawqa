"""Agentic legal QA generator: DeepSeek (OpenAI SDK) + unified streaming + tool calling + verifier self-correction.

Two natural output tracks driven by whether retrieval tools populated evidence cards:
- Track A (no evidence cards in pool — greetings, capability questions, clarifications, out-of-scope refusals):
    SYSTEM_PROMPT contains NO JSON template; the model streams plain-text `delta.content` directly
    (`chat_delta` events) -> `GeneratedAnswer(mode="chat", conclusion=content)`.
    Verifier exempts `[NO_CITATIONS]` while still scanning prose to prevent unverified article citations.
- Track B (retrieval tools fetched [E#] law cards):
    Tool output injects `LEGAL_JSON_SPEC` (and fallback `FINAL_JSON_REQUEST` user message carries it too);
    the model streams 4-field legal JSON parsed incrementally via `jiter` (`field_delta` / `partial_answer`)
    -> `GeneratedAnswer(mode="legal_qa", ...)` -> full citation & verbatim quote verification.

DeepSeek thinking-mode rules honoured here:
- when `tools` are sent, every earlier assistant message must carry its `reasoning_content` (else HTTP 400)
- `tool_choice` stays default (auto); never "required" in thinking mode
- `response_format=json_object` is only used on the final no-tools synthesis request (with `"json"` in user prompt)
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
import copy
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import jiter
from openai import OpenAI

from src.retrieval.providers import load_dotenv_if_present

from .tools import LEGAL_TOOLS_SCHEMA, LegalToolExecutor


SYSTEM_PROMPT = """你是中国民商事合同法律问答助手。本地法规库覆盖《民法典》及8部合同与担保类司法解释（合同编通则、担保制度、买卖、城镇房屋租赁、技术、建工解释一、建工解释二[2026]、融资租赁）。

【应答与查证规则】
1. 属于上述民商事合同与担保范围的具体法律问题或条款审查，必须先调用 search_laws 或 get_article 工具查证法条依据取得 [E#] 卡片，严禁不调工具直接作答或凭记忆写出未经查证的条号。
2. 日常问候寒暄（如“你好”）、询问本助手功能或法规库覆盖范围、用户描述过于笼统需反问补充案情，或完全超出上述民事合同/担保范围的问题（如刑事、劳动争议、公司治理、行政法等），无需调用检索工具，直接用自然语言纯文本简明回复（回复中可提及法规名称，但严禁写出任何具体《法名》第X条）。"""

LEGAL_JSON_SPEC = """【最终法律作答格式要求】
当你完成法条查证、不再继续调用工具时，最终回复只输出一个合法的 json 对象：
{
  "conclusion": "核心结论",
  "analysis": "结合已查证法条做法律论证分析",
  "risk_tips": ["实务风险或法规边界提示"],
  "citations": [
    {
      "evidence_id": "E1",
      "citation": "《民法典》第X条",
      "verbatim_quote": "实际援引的该条原文原句（从[E1]逐字摘录）"
    }
  ]
}"""

FINAL_JSON_REQUEST = f"工具查证阶段结束，请立即基于目前已查证的法条证据卡片输出最终回答。\n\n{LEGAL_JSON_SPEC}"

_ANSWER_SCHEMA_KEYS = {
    "conclusion",
    "analysis",
    "risk_tips",
    "citations",
}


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
    mode: str = "legal_qa"  # "legal_qa" | "chat"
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


@dataclass
class QAStreamEvent:
    """Typed streaming event emitted by `DeepSeekQAGenerator.generate_stream()`.

    `data` is always JSON-serializable (safe for `to_sse()` / FastAPI SSE).
    Python callers can also read typed `.answer`, `.context`, and `.report` on
    `verify_result` and `finish` events.
    """

    type: str
    data: dict[str, Any] = field(default_factory=dict)
    answer: GeneratedAnswer | None = None
    context: Any = None  # BuiltContext on "finish"
    report: Any = None  # VerificationReport on "verify_result" and "finish"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "data": self.data}

    def to_sse(self) -> str:
        return f"event: {self.type}\ndata: {json.dumps(self.data, ensure_ascii=False)}\n\n"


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


def _parse_partial_json_dict(raw: str) -> dict[str, Any] | None:
    """Incrementally parse an in-flight JSON object prefix via `jiter`."""
    if not raw:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.lstrip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    if start < 0:
        return None
    candidate = cleaned[start:]
    try:
        obj = jiter.from_json(candidate.encode("utf-8"), partial_mode="trailing-strings")
    except ValueError:
        end = candidate.rfind("}")
        if end <= 0:
            return None
        try:
            obj = jiter.from_json(candidate[: end + 1].encode("utf-8"), partial_mode="trailing-strings")
        except ValueError:
            return None
    if not isinstance(obj, dict) or not (_ANSWER_SCHEMA_KEYS & obj.keys()):
        return None
    return obj


class _PartialAnswerDiffer:
    """Computes monotonic `field_delta` and `partial_answer` events from partial JSON dicts."""

    def __init__(self, *, round_idx: int, attempt: int) -> None:
        self.round_idx = round_idx
        self.attempt = attempt
        self.emitted_str: dict[str, str] = {
            "conclusion": "",
            "analysis": "",
        }
        self.emitted_tips: list[str] = []
        self.last_snapshot: dict[str, Any] | None = None

    def feed(self, partial: dict[str, Any]) -> list[QAStreamEvent]:
        events: list[QAStreamEvent] = []
        for fname in ("conclusion", "analysis"):
            val = partial.get(fname)
            if isinstance(val, str):
                prev = self.emitted_str[fname]
                if len(val) > len(prev) and val.startswith(prev):
                    self.emitted_str[fname] = val
                    events.append(
                        QAStreamEvent(
                            "field_delta",
                            {
                                "round": self.round_idx,
                                "attempt": self.attempt,
                                "field": fname,
                                "delta": val[len(prev) :],
                                "index": None,
                            },
                        )
                    )

        tips_raw = partial.get("risk_tips")
        if isinstance(tips_raw, str):
            tips_list: list[Any] = [tips_raw] if tips_raw else []
        elif isinstance(tips_raw, list):
            tips_list = tips_raw
        else:
            tips_list = []

        for idx, item in enumerate(tips_list):
            if not isinstance(item, str):
                continue
            while len(self.emitted_tips) <= idx:
                self.emitted_tips.append("")
            prev = self.emitted_tips[idx]
            if len(item) > len(prev) and item.startswith(prev):
                self.emitted_tips[idx] = item
                events.append(
                    QAStreamEvent(
                        "field_delta",
                        {
                            "round": self.round_idx,
                            "attempt": self.attempt,
                            "field": "risk_tips",
                            "delta": item[len(prev) :],
                            "index": idx,
                        },
                    )
                )

        if partial != self.last_snapshot:
            snap = copy.deepcopy(partial)
            self.last_snapshot = snap
            events.append(
                QAStreamEvent(
                    "partial_answer",
                    {
                        "round": self.round_idx,
                        "attempt": self.attempt,
                        "partial": copy.deepcopy(snap),
                    },
                )
            )
        return events


def parse_answer_json(data: dict[str, Any]) -> GeneratedAnswer:
    """把模型返回的法律问答 JSON 字典解析为结构化 GeneratedAnswer 对象。"""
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
    return GeneratedAnswer(
        mode="legal_qa",
        conclusion=str(data.get("conclusion", "") or ""),
        citations=citations,
        analysis=str(data.get("analysis", "") or ""),
        risk_tips=tips,
        raw_json=data,
    )


# chat_fn(messages, *, tools, force_json) -> {"content", "reasoning_content", "tool_calls", "usage"}
ChatFn = Callable[..., dict[str, Any]]


class DeepSeekQAGenerator:
    """Agentic QA generator on the official OpenAI SDK pointed at DeepSeek (unified streaming core)."""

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

    def _stream_chat_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        force_json: bool = False,
        expect_json: bool = False,
        round_idx: int,
        attempt: int,
    ) -> Generator[QAStreamEvent, None, tuple[dict[str, Any], _PartialAnswerDiffer]]:
        """Run one streaming model call; yields QAStreamEvents and returns (resp_dict, differ)."""
        differ = _PartialAnswerDiffer(round_idx=round_idx, attempt=attempt)

        if self.chat_fn is not None:
            resp = self.chat_fn(messages, tools=tools, force_json=force_json)
            reasoning = resp.get("reasoning_content") or ""
            for i in range(0, len(reasoning), 16):
                yield QAStreamEvent(
                    "reasoning_delta",
                    {"round": round_idx, "attempt": attempt, "delta": reasoning[i : i + 16]},
                )
            if not (resp.get("tool_calls") or []):
                content = resp.get("content") or ""
                if expect_json:
                    buf_parts: list[str] = []
                    for i in range(0, len(content), 12):
                        buf_parts.append(content[i : i + 12])
                        partial = _parse_partial_json_dict("".join(buf_parts))
                        if partial is not None:
                            for ev in differ.feed(partial):
                                yield ev
                else:
                    for i in range(0, len(content), 12):
                        yield QAStreamEvent(
                            "chat_delta",
                            {"round": round_idx, "attempt": attempt, "delta": content[i : i + 12]},
                        )
            return resp, differ

        client = self._get_client()
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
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

        stream = client.chat.completions.create(**create_kwargs)

        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}

        for chunk in stream:
            u = getattr(chunk, "usage", None)
            if u is not None:
                usage["prompt_tokens"] = getattr(u, "prompt_tokens", None)
                usage["completion_tokens"] = getattr(u, "completion_tokens", None)
                details = getattr(u, "completion_tokens_details", None)
                if details is not None:
                    usage["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = choices[0].delta

            r_piece = getattr(delta, "reasoning_content", None) or ""
            if r_piece:
                reasoning_parts.append(r_piece)
                yield QAStreamEvent(
                    "reasoning_delta",
                    {"round": round_idx, "attempt": attempt, "delta": r_piece},
                )

            tc_deltas = getattr(delta, "tool_calls", None) or []
            for tc_delta in tc_deltas:
                idx = getattr(tc_delta, "index", 0)
                idx = 0 if idx is None else int(idx)
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                tc_id = getattr(tc_delta, "id", None)
                if tc_id:
                    entry["id"] = tc_id
                fn = getattr(tc_delta, "function", None)
                if fn is not None:
                    fn_name = getattr(fn, "name", None)
                    if fn_name:
                        entry["function"]["name"] += fn_name
                    fn_args = getattr(fn, "arguments", None)
                    if fn_args:
                        entry["function"]["arguments"] += fn_args

            c_piece = getattr(delta, "content", None) or ""
            if c_piece:
                content_parts.append(c_piece)
                if not tool_calls_by_idx:
                    if expect_json:
                        partial = _parse_partial_json_dict("".join(content_parts))
                        if partial is not None:
                            for ev in differ.feed(partial):
                                yield ev
                    else:
                        yield QAStreamEvent(
                            "chat_delta",
                            {"round": round_idx, "attempt": attempt, "delta": c_piece},
                        )

        tool_calls: list[dict[str, Any]] = []
        for idx in sorted(tool_calls_by_idx):
            entry = tool_calls_by_idx[idx]
            if not entry["function"]["arguments"]:
                entry["function"]["arguments"] = "{}"
            tool_calls.append(entry)

        return (
            {
                "content": "".join(content_parts),
                "reasoning_content": "".join(reasoning_parts),
                "tool_calls": tool_calls,
                "usage": usage,
            },
            differ,
        )

    @staticmethod
    def _add_usage(totals: dict[str, Any], usage: dict[str, Any]) -> None:
        for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            val = usage.get(key)
            if val is not None:
                totals[key] = (totals.get(key) or 0) + val

    @staticmethod
    def _safe_parse_tool_args(raw_arguments: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(raw_arguments, dict):
            return raw_arguments
        try:
            parsed = json.loads(raw_arguments or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    # ------------------------------------------------------------------ agent loop
    def _run_agent_loop_stream(
        self,
        messages: list[dict[str, Any]],
        tool_executor: LegalToolExecutor,
        *,
        max_rounds: int,
        state: dict[str, Any],
        attempt: int,
    ) -> Generator[QAStreamEvent, None, GeneratedAnswer]:
        """Run tool loop until the model returns either a plain chat reply or a structured legal JSON answer."""
        for _ in range(max_rounds):
            state["round"] += 1
            round_idx = state["round"]
            has_evidence = bool(tool_executor.pool.cards)
            resp, differ = yield from self._stream_chat_turn(
                messages,
                tools=LEGAL_TOOLS_SCHEMA,
                force_json=False,
                expect_json=has_evidence,
                round_idx=round_idx,
                attempt=attempt,
            )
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
                for tc_idx, tc in enumerate(tool_calls):
                    args_preview = self._safe_parse_tool_args(tc["function"]["arguments"])
                    yield QAStreamEvent(
                        "tool_call",
                        {
                            "round": round_idx,
                            "attempt": attempt,
                            "tool_call_id": tc["id"],
                            "tool_name": tc["function"]["name"],
                            "arguments": args_preview,
                        },
                    )
                    text, record = tool_executor.execute(
                        tc["function"]["name"], tc["function"]["arguments"], round_idx=round_idx
                    )
                    new_cards = [
                        {
                            "evidence_id": c.evidence_id,
                            "version_id": c.version_id,
                            "citation": c.citation,
                            "hierarchy_label": c.hierarchy_label,
                            "base_effective_from": c.base_effective_from,
                            "text": c.text,
                        }
                        for eid in record.new_evidence_ids
                        if (c := tool_executor.pool.card_by_id.get(eid)) is not None
                    ]
                    yield QAStreamEvent(
                        "source",
                        {
                            "round": round_idx,
                            "attempt": attempt,
                            "tool_name": record.tool_name,
                            "arguments": record.arguments,
                            "latency_ms": record.latency_ms,
                            "note": record.note,
                            "new_cards": new_cards,
                            "reused_evidence_ids": list(record.reused_evidence_ids),
                            "has_construction_conflict_pair": tool_executor.pool.has_construction_conflict_pair,
                        },
                    )
                    # Inject JSON schema only after real evidence cards exist in pool (once on last tool of the round)
                    if tc_idx == len(tool_calls) - 1 and tool_executor.pool.cards:
                        text = f"{text}\n\n{LEGAL_JSON_SPEC}"
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
                continue

            messages.append(assistant_msg)
            # Track A: no evidence cards retrieved -> direct plain-text reply
            if not tool_executor.pool.cards:
                return GeneratedAnswer(mode="chat", conclusion=(resp.get("content") or "").strip())

            # Track B: evidence cards exist -> structured legal JSON answer
            try:
                parsed = _extract_json_dict(resp.get("content") or "")
            except ValueError:
                break  # fall through to forced-JSON synthesis
            for ev in differ.feed(parsed):
                yield ev
            return parse_answer_json(parsed)

        # Fallback when tool budget is exhausted (or Track B final text wasn't valid JSON)
        if not tool_executor.pool.cards:
            messages.append(
                {
                    "role": "user",
                    "content": "请直接用自然语言简明回复用户，不要再调用工具，也不要写出未经查证的具体法条条号。",
                }
            )
            state["round"] += 1
            resp, _ = yield from self._stream_chat_turn(
                messages,
                tools=None,
                force_json=False,
                expect_json=False,
                round_idx=state["round"],
                attempt=attempt,
            )
            self._add_usage(state["usage"], resp.get("usage") or {})
            if resp.get("reasoning_content"):
                state["reasoning_parts"].append(resp["reasoning_content"])
            final_msg: dict[str, Any] = {"role": "assistant", "content": resp.get("content") or ""}
            if self._thinking_enabled():
                final_msg["reasoning_content"] = resp.get("reasoning_content") or ""
            messages.append(final_msg)
            return GeneratedAnswer(mode="chat", conclusion=(resp.get("content") or "").strip())

        messages.append({"role": "user", "content": FINAL_JSON_REQUEST})
        state["round"] += 1
        resp, differ = yield from self._stream_chat_turn(
            messages,
            tools=None,
            force_json=True,
            expect_json=True,
            round_idx=state["round"],
            attempt=attempt,
        )
        # Guard DeepSeek JSON-mode blank-space edge case: retry once without response_format
        if not (resp.get("content") or "").strip() and self.chat_fn is None:
            self._add_usage(state["usage"], resp.get("usage") or {})
            if resp.get("reasoning_content"):
                state["reasoning_parts"].append(resp["reasoning_content"])
            state["round"] += 1
            resp, differ = yield from self._stream_chat_turn(
                messages,
                tools=None,
                force_json=False,
                expect_json=True,
                round_idx=state["round"],
                attempt=attempt,
            )

        self._add_usage(state["usage"], resp.get("usage") or {})
        if resp.get("reasoning_content"):
            state["reasoning_parts"].append(resp["reasoning_content"])
        final_msg = {"role": "assistant", "content": resp.get("content") or ""}
        if self._thinking_enabled():
            final_msg["reasoning_content"] = resp.get("reasoning_content") or ""
        messages.append(final_msg)
        parsed = _extract_json_dict(resp.get("content") or "")
        for ev in differ.feed(parsed):
            yield ev
        return parse_answer_json(parsed)

    @staticmethod
    def _repair_prompt(errors: list[str], *, has_evidence: bool) -> str:
        lines = "\n".join(f"- {e}" for e in errors)
        if has_evidence:
            return (
                "你的上一版回答未通过法条核验，检出以下问题：\n"
                f"{lines}\n\n"
                "请修正：1）对于未经查证的法条，请调用 get_article / search_laws 查证原文（若法规库中不存在或不适用，则删除该引用）；"
                "2）原文摘录（verbatim_quote）必须与卡片原文逐字一致，evidence_id 与法条名称必须对应；"
                "然后按工具返回中的格式要求，重新输出完整的、合法的 json 对象。"
            )
        return (
            "你的上一版回答未通过法条核验，检出以下问题：\n"
            f"{lines}\n\n"
            "请修正：1）凡涉及库内具体法条，必须先调用 get_article / search_laws 查证原文，并按工具返回的格式要求输出最终回答；"
            "2）若属于库外法规或无需引用具体条号，请删除所有具体《法名》第X条引用后用自然语言回复。"
        )

    # ------------------------------------------------------------------ public API
    def generate_stream(
        self,
        query: str,
        *,
        tool_executor: LegalToolExecutor,
        db_path: Path | str | None = None,
    ) -> Iterator[QAStreamEvent]:
        from .verifier import verify_answer  # local import: verifier imports GeneratedAnswer from this module

        t0 = time.perf_counter()
        messages = self.build_initial_messages(query)
        state: dict[str, Any] = {"round": 0, "usage": {}, "reasoning_parts": []}

        answer = yield from self._run_agent_loop_stream(
            messages, tool_executor, max_rounds=self.max_tool_rounds, state=state, attempt=0
        )

        retries = 0
        while True:
            context = tool_executor.pool.to_built_context()
            report = verify_answer(answer, context, query=query, db_path=db_path)
            will_retry = (not report.passed) and (retries < self.max_verify_retries)
            yield QAStreamEvent(
                "verify_result",
                {
                    "attempt": retries,
                    "passed": report.passed,
                    "will_retry": will_retry,
                    "report": report.to_dict(),
                },
                report=report,
            )
            if not will_retry:
                break
            retries += 1
            yield QAStreamEvent(
                "repair_start",
                {"attempt": retries, "errors": list(report.errors)},
            )
            messages.append(
                {
                    "role": "user",
                    "content": self._repair_prompt(report.errors, has_evidence=bool(tool_executor.pool.cards)),
                }
            )
            answer = yield from self._run_agent_loop_stream(
                messages, tool_executor, max_rounds=2, state=state, attempt=retries
            )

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

        yield QAStreamEvent(
            "finish",
            {
                "answer": answer.to_dict(),
                "context": context.to_dict(),
                "report": report.to_dict(),
            },
            answer=answer,
            context=context,
            report=report,
        )

    def generate(
        self,
        query: str,
        *,
        tool_executor: LegalToolExecutor,
        db_path: Path | str | None = None,
    ) -> GeneratedAnswer:
        final_answer: GeneratedAnswer | None = None
        for ev in self.generate_stream(query, tool_executor=tool_executor, db_path=db_path):
            if ev.type == "finish" and ev.answer is not None:
                final_answer = ev.answer
        if final_answer is None:
            raise RuntimeError("流式生成未返回最终结果")
        return final_answer


class OfflineDemoGenerator:
    """离线测试替身：模拟「寒暄直出纯文本」与「先调 search_laws，再按工具注入的 JSON 格式摘录 E1」流程。"""

    _GREETINGS = {"你好", "您好", "你是谁", "你能做什么", "hi", "hello"}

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
            if query.strip("？?！!。 ").lower() in self._GREETINGS:
                return {
                    "content": "[OFFLINE-DEMO] 你好！我是民商事合同法律问答助手，本地法规库覆盖《民法典》及8部合同与担保类司法解释，欢迎直接提问。",
                    "reasoning_content": "[OFFLINE-DEMO] 识别为日常问候，无需调用法条检索工具。",
                    "tool_calls": [],
                    "usage": {},
                }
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
            return {
                "content": "[OFFLINE-DEMO] 未在当前法规库中检索到直接适用的条文证据。",
                "reasoning_content": "[OFFLINE-DEMO] 未检索到证据，直接纯文本说明。",
                "tool_calls": [],
                "usage": {},
            }
        citation, first_line = found.group(1).strip(), found.group(2).strip()
        payload = {
            "conclusion": "[OFFLINE-DEMO] 离线演示模式，未调用大模型，仅摘录首条证据。",
            "analysis": f"[OFFLINE-DEMO] 首条证据为{citation}。",
            "risk_tips": ["[OFFLINE-DEMO] 本输出非真实模型回答。"],
            "citations": [
                {
                    "evidence_id": "E1",
                    "citation": citation,
                    "verbatim_quote": first_line.split("。")[0],
                }
            ],
        }
        return {
            "content": json.dumps(payload, ensure_ascii=False),
            "reasoning_content": "[OFFLINE-DEMO] 已获得检索证据，直接摘录首条。",
            "tool_calls": [],
            "usage": {},
        }
