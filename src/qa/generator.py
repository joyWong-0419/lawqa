"""基于官方 OpenAI SDK 调用 DeepSeek 的结构化法律问答生成器。

数据传递方式：
1. `system` 消息：规定角色、法规库覆盖边界、防条文错位规则与输出 JSON 字段结构。
2. `user` 消息：拼入「用户原问题 + 检索到的 [E1]~[Ek] 法条卡片纯文本」。
3. 通过 `OpenAI(api_key=..., base_url="https://api.deepseek.com")` 调用 `deepseek-flash`（支持深度思考模式）。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from openai import OpenAI

from src.retrieval.providers import load_dotenv_if_present

from .context_builder import BuiltContext


SYSTEM_PROMPT = """你是中国民商事合同法律问答助手。依据用户消息中提供的法条证据卡片 [E1]~[Ek] 回答，不得使用卡片以外的任何法律知识。
当前法规库覆盖范围仅为：《民法典》及7部合同类司法解释（合同编通则解释、买卖合同、城镇房屋租赁合同、技术合同、建设工程施工合同解释（一）、建设工程施工合同解释（二）（2026）、融资租赁合同）。不含刑法、劳动合同法/劳动法、公司法、行政法等，亦暂未收录担保制度解释与预付式消费解释。

【边界与拒答规则】
1. 若问题完全超出上述民事合同/民法典范围（如劳动仲裁赔偿、刑事责任、公司治理程序等），或 [E1]~[Ek] 与问题明显无关：将 "is_out_of_scope" 设为 true，在 "out_of_scope_reason" 与 "conclusion" 中说明超出当前法规库覆盖边界并列出覆盖范围，"citations" 设为 []，严禁凭记忆编造或引用任何未提供的法条。
2. 若问题部分可由 [E1]~[Ek] 回答、部分涉及库外领域："is_out_of_scope" 设为 false，仅就卡片有据可查的部分作答，并在 "risk_tips" 中声明超界部分需另行查询相关法规，严禁在任何字段写出卡片以外的法条号。

【防错位规则】
1. 严禁引用 [E1]~[Ek] 以外的任何法律名称或条号（即便某卡片条文正文提到了其他未作为独立卡片提供的条号，也不得展开或假定其具体规则）。
2. "citations" 数组中每一项必须按以下顺序填写：evidence_id（如 "E1"）→ citation（必须与该卡片标题中的《法名》第X条完全一致）→ verbatim_quote（必须符合该卡片「条文原文」核心原句，严禁改写、缩写或混入其他卡片文字）→ application（紧扣该摘录说明其在本问题中的适用结论）。
3. 在 "conclusion" 与 "analysis" 中，凡涉及期限、比例、构成要件及除外情形（如期限月数、百分比、利息、停工窝工损失等），必须与所点名法条卡片的原文严格一一对应，严禁张冠李戴；引用法条时一律写成《法名》第X条的完整形式。
4. 新旧司法解释冲突时，严格优先适用最新施行的解释并注明施行日期；案件关键事实不明（如相对人订立合同时是否知情）时，必须分情形作答。

【输出格式】只输出一个合法的 json 对象，键如下：
{
  "is_out_of_scope": false,
  "out_of_scope_reason": "",
  "conclusion": "结论摘要",
  "citations": [{"evidence_id": "E1", "citation": "《民法典》第X条", "verbatim_quote": "...", "application": "..."}],
  "analysis": "法律分析与适用要件",
  "risk_tips": ["实务风险提示或法规库边界说明"]
}
"""


def build_user_prompt(query: str, context: BuiltContext) -> str:
    """将用户问题与检索出的 [E1]~[Ek] 法条卡片拼成发送给大模型的 user 文本。"""
    return (
        f"【用户法律问题】\n{query.strip()}\n\n"
        f"【检索到的法条证据卡片（共 {len(context.cards)} 条）】\n{context.formatted_text}\n\n"
        "请严格依据上述卡片，按系统要求只输出合法的 json 对象。"
    )


@dataclass
class CitedBasis:
    evidence_id: str
    citation: str
    verbatim_quote: str
    application: str = ""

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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citations"] = [c.to_dict() for c in self.citations]
        return d


def _strip_fences(content: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)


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
                application=str(item.get("application", "")).strip(),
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


CompletionFn = Callable[[str, str], tuple[dict[str, Any], dict[str, Any]]]


class DeepSeekQAGenerator:
    """使用官方 OpenAI SDK 调用 DeepSeek 接口（默认 deepseek-flash + thinking 深度思考模式）。"""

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
        completion_fn: CompletionFn | None = None,
    ) -> None:
        # 自动从项目根目录 .env 加载环境变量（如 DEEPSEEK_API_KEY）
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
        self.completion_fn = completion_fn
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        """初始化并返回官方 OpenAI 客户端实例。"""
        if self._client is None:
            key = self.api_key or os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise RuntimeError(f"未找到密钥：请在 `.env` 中配置 {self.api_key_env}")
            self._client = OpenAI(
                api_key=key,
                base_url=self.base_url,
                timeout=self.timeout_sec,
            )
        return self._client

    def build_messages(self, query: str, context: BuiltContext) -> list[dict[str, str]]:
        """构造传给 client.chat.completions.create(messages=...) 的消息列表。"""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(query, context)},
        ]

    def _call_deepseek_sdk(
        self, messages: list[dict[str, str]]
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        """按 DeepSeek 官方文档标准方式调用 OpenAI SDK。"""
        client = self._get_client()

        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.max_tokens is not None:
            create_kwargs["max_tokens"] = self.max_tokens

        # 开启或关闭深度思考（Thinking Mode）
        is_reasoner_model = "reasoner" in self.model.lower()
        if self.thinking or is_reasoner_model:
            create_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            if self.reasoning_effort and self.reasoning_effort.lower() != "none":
                create_kwargs["reasoning_effort"] = self.reasoning_effort
        else:
            # 关闭思考模式时，显式禁用 thinking 并传入低 temperature 稳定输出
            if "flash" in self.model.lower():
                create_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            create_kwargs["temperature"] = self.temperature

        response = client.chat.completions.create(**create_kwargs)

        msg = response.choices[0].message
        content = msg.content or "{}"
        reasoning_text = getattr(msg, "reasoning_content", None) or ""

        usage_info: dict[str, Any] = {}
        if response.usage is not None:
            usage_info["prompt_tokens"] = response.usage.prompt_tokens
            usage_info["completion_tokens"] = response.usage.completion_tokens
            details = getattr(response.usage, "completion_tokens_details", None)
            if details is not None:
                usage_info["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)

        return json.loads(_strip_fences(content)), usage_info, reasoning_text

    def generate(self, query: str, context: BuiltContext) -> GeneratedAnswer:
        messages = self.build_messages(query, context)
        t0 = time.perf_counter()
        reasoning_text = ""
        if self.completion_fn is not None:
            parsed, usage = self.completion_fn(messages[0]["content"], messages[1]["content"])
        else:
            parsed, usage, reasoning_text = self._call_deepseek_sdk(messages)
        latency = round((time.perf_counter() - t0) * 1000.0, 1)

        answer = parse_answer_json(parsed)
        answer.reasoning_content = reasoning_text
        answer.model_name = self.model if self.completion_fn is None else "offline-demo"
        answer.latency_ms = latency
        answer.prompt_tokens = usage.get("prompt_tokens")
        answer.completion_tokens = usage.get("completion_tokens")
        answer.reasoning_tokens = usage.get("reasoning_tokens")
        return answer


class OfflineDemoGenerator:
    """离线测试替身（仅用于本地无网络单元测试，真实运行不经过此类）。"""

    def __call__(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        m = re.search(r"\[E1\] ([^\n]+)\n.*?条文原文：\n([^\n]+)", user_prompt, flags=re.DOTALL)
        if not m:
            return (
                {
                    "is_out_of_scope": True,
                    "out_of_scope_reason": "[OFFLINE-DEMO] 未检索到证据。",
                    "conclusion": "[OFFLINE-DEMO] 未检索到证据。",
                    "citations": [],
                    "analysis": "",
                    "risk_tips": [],
                },
                {},
            )
        citation, first_line = m.group(1).strip(), m.group(2).strip()
        quote = first_line.split("。")[0]
        return (
            {
                "is_out_of_scope": False,
                "out_of_scope_reason": "",
                "conclusion": "[OFFLINE-DEMO] 离线演示模式，未调用大模型，仅摘录首条证据。",
                "citations": [
                    {
                        "evidence_id": "E1",
                        "citation": citation,
                        "verbatim_quote": quote,
                        "application": "[OFFLINE-DEMO] 占位说明。",
                    }
                ],
                "analysis": f"[OFFLINE-DEMO] 首条证据为{citation}。",
                "risk_tips": ["[OFFLINE-DEMO] 本输出非真实模型回答。"],
            },
            {},
        )
