"""Agentic RAG tools exposed to DeepSeek (OpenAI-style function calling).

Two tools:
- search_laws(query, contract_type, top_k): wraps the full retrieval pipeline (BM25 + dense + graph + rerank)
- get_article(law_name, article_no, include_related): exact lookup of a known article (+ neighbours)

Every article returned is registered in the shared EvidencePool (stable [E#] ids), so the
verifier can later check the model's citations against exactly what the tools returned.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from src.retrieval.pipeline import LegalRetrievalPipeline
from src.retrieval.router import LAW_ALIAS_PATTERNS, cn_to_int
from src.retrieval.schemas import LAW_METADATA_REGISTRY, ArticleRecord, RetrievedArticle

from .context_builder import EvidencePool


VALID_CONTRACT_TYPES = ("general", "sale", "housing_rental", "construction", "technology", "financial_leasing", "security")

COVERED_LAWS_TEXT = (
    "《民法典》、《合同编通则解释》、《民法典担保制度解释》、《买卖合同司法解释》、《城镇房屋租赁合同司法解释》、"
    "《技术合同司法解释》、《建设工程施工合同司法解释（一）》、《建设工程施工合同司法解释（二）》（2026）、"
    "《融资租赁合同司法解释》"
)

LEGAL_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_laws",
            "description": (
                "在法规库（《民法典》及8部合同与担保类司法解释）中检索某个法律争点的适用法条。"
                "当你需要寻找适用规则、或对某个争点还没有已查证的法条依据时调用；可多次调用，每次聚焦一个争点。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "提炼后的法律专业检索词或争点描述，例如“定金数额上限 超过部分效力”"},
                    "contract_type": {
                        "type": "string",
                        "enum": list(VALID_CONTRACT_TYPES),
                        "description": "可选，合同类型提示，不确定时不要填",
                    },
                    "top_k": {"type": "integer", "description": "返回条数，1~10，默认6"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_article",
            "description": (
                "按法名和条号精确调取法条原文。当你在推理中想到某条具体法条、准备引用它或核对其中的期限/比例/数额时必须调用，"
                "严禁凭记忆引用未查证的条号。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "law_name": {"type": "string", "description": "法律或司法解释名称，支持简称，如“民法典”“合同编通则解释”“担保制度解释”“建工解释二”“买卖合同司法解释”"},
                    "article_no": {"type": "string", "description": "条号，支持阿拉伯或中文数字，如“584”“第五百八十四条”，多个用顿号分隔如“584、585”"},
                    "include_related": {"type": "boolean", "description": "是否一并调取紧邻前条与核心配套司法解释，默认 true"},
                },
                "required": ["law_name", "article_no"],
            },
        },
    },
]


@dataclass
class ToolCallRecord:
    round_idx: int
    tool_name: str
    arguments: dict[str, Any]
    new_evidence_ids: list[str] = field(default_factory=list)
    reused_evidence_ids: list[str] = field(default_factory=list)
    note: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LegalToolExecutor:
    """Runs tool calls requested by the model against the local legal retrieval pipeline."""

    def __init__(self, pipeline: LegalRetrievalPipeline, pool: EvidencePool | None = None) -> None:
        self.pipeline = pipeline
        self.pool = pool if pool is not None else EvidencePool()
        self.trace: list[ToolCallRecord] = []
        records = pipeline.hybrid.record_by_vid.values()
        self._rec_by_key: dict[tuple[str, str], ArticleRecord] = {}
        self._law_by_title: dict[str, str] = {}
        for rec in records:
            self._rec_by_key.setdefault((rec.law_id, rec.article_no), rec)
            self._law_by_title.setdefault(self._norm(rec.short_title), rec.law_id)
            self._law_by_title.setdefault(self._norm(rec.title), rec.law_id)

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"[\s《》<>（）()]", "", text or "")

    # ---- name / number parsing -------------------------------------------------
    def resolve_law_id(self, law_name: str) -> str | None:
        name = (law_name or "").strip()
        if not name:
            return None
        if name in LAW_METADATA_REGISTRY:
            return name
        for pat, law_id in LAW_ALIAS_PATTERNS:
            if re.search(pat, name):
                return law_id
        return self._law_by_title.get(self._norm(name))

    def parse_article_numbers(self, article_no_raw: str) -> list[str]:
        text = str(article_no_raw or "")
        nums: list[int] = []
        pending_range = False
        for m in re.finditer(r"([一二三四五六七八九十百千零〇两\d]+)|(至|到|-|~|－)", text):
            if m.group(2):
                pending_range = True
                continue
            n = cn_to_int(m.group(1))
            if n is None:
                continue
            if pending_range and nums and 0 < n - nums[-1] <= 5:
                nums.extend(range(nums[-1] + 1, n + 1))
            else:
                nums.append(n)
            pending_range = False
        seen: list[str] = []
        for n in nums:
            if str(n) not in seen:
                seen.append(str(n))
        return seen[:8]

    # ---- dispatcher ------------------------------------------------------------
    def execute(
        self, tool_name: str, raw_arguments: str | dict[str, Any], *, round_idx: int = 1
    ) -> tuple[str, ToolCallRecord]:
        t0 = time.perf_counter()
        args: dict[str, Any]
        if isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            try:
                parsed = json.loads(raw_arguments or "{}")
                args = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                args = {}
        record = ToolCallRecord(round_idx=round_idx, tool_name=tool_name, arguments=args)
        try:
            if tool_name == "search_laws":
                text = self._exec_search_laws(args, record)
            elif tool_name == "get_article":
                text = self._exec_get_article(args, record)
            else:
                record.note = "未知工具"
                text = f"未知工具 {tool_name!r}，可用工具：search_laws、get_article。"
        except Exception as exc:  # never crash the agent loop because of a tool error
            record.note = f"工具执行异常：{exc}"
            text = f"工具执行失败：{exc}。请调整参数后重试，或在不引用该条文的前提下作答。"
        record.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.trace.append(record)
        return text, record

    # ---- tool implementations --------------------------------------------------
    def _exec_search_laws(self, args: dict[str, Any], record: ToolCallRecord) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            record.note = "缺少 query"
            return "参数错误：query 不能为空。"
        try:
            top_k = int(args.get("top_k") or 6)
        except (TypeError, ValueError):
            top_k = 6
        top_k = max(1, min(10, top_k))
        ctype = str(args.get("contract_type") or "").strip()
        contract_type = ctype if ctype in VALID_CONTRACT_TYPES and ctype != "general" else None

        res = self.pipeline.retrieve(query, contract_type=contract_type, top_k=top_k)
        new_cards, reused_cards = self.pool.add_articles(res.articles)
        record.new_evidence_ids = [c.evidence_id for c in new_cards]
        record.reused_evidence_ids = [c.evidence_id for c in reused_cards]
        header = f"【search_laws 检索结果】query={query!r}（新增 {len(new_cards)} 条，复用 {len(reused_cards)} 条）"
        return self.pool.format_tool_output(new_cards, reused_cards, header=header)

    def _exec_get_article(self, args: dict[str, Any], record: ToolCallRecord) -> str:
        law_name = str(args.get("law_name") or "")
        article_no = str(args.get("article_no") or "")
        include_related = args.get("include_related", True)
        if isinstance(include_related, str):
            include_related = include_related.strip().lower() not in {"false", "0", "no"}

        law_id = self.resolve_law_id(law_name)
        if law_id is None:
            record.note = "未收录法规"
            return (
                f"法规库未收录 {law_name!r}。当前法规库仅覆盖：{COVERED_LAWS_TEXT}。"
                "严禁在回答中写出该法规的任何具体条号；可在 risk_tips 中提示该部分需另行查询相关法规。"
            )
        art_nos = self.parse_article_numbers(article_no)
        targets = [self._rec_by_key[(law_id, n)] for n in art_nos if (law_id, n) in self._rec_by_key]
        if not targets:
            record.note = "条号不存在"
            return (
                f"法规库中 {law_name!r}（{law_id}）不存在条号 {article_no!r}。该条不得被引用，"
                "请改用 search_laws 检索，或不引用该条。"
            )

        collected: dict[str, ArticleRecord] = {r.version_id: r for r in targets}
        if include_related:
            expander = self.pipeline.graph_expander
            rec_by_vid = self.pipeline.hybrid.record_by_vid
            for rec in targets:
                edges = list(expander.get_prev_article_edges(rec.version_id))
                edges += list(expander.get_parent_articles(rec.version_id))
                children = [
                    rec_by_vid[e.from_version_id]
                    for e in expander.get_child_interpretations(rec.version_id)
                    if e.from_version_id in rec_by_vid
                ]
                children.sort(key=lambda r: (-r.hierarchy_rank, r.article_no_sort))
                for e in edges:
                    rel = rec_by_vid.get(e.to_version_id)
                    if rel is not None:
                        collected.setdefault(rel.version_id, rel)
                for child in children[:3]:
                    collected.setdefault(child.version_id, child)

        articles = [
            RetrievedArticle.from_record(
                rec,
                final_score=1.0,
                sources=["tool:get_article"],
                related_articles=self.pipeline.graph_expander.get_related_refs(
                    rec.version_id, set(), self.pipeline.hybrid.record_by_vid
                ),
            )
            for rec in collected.values()
        ]
        new_cards, reused_cards = self.pool.add_articles(articles)
        record.new_evidence_ids = [c.evidence_id for c in new_cards]
        record.reused_evidence_ids = [c.evidence_id for c in reused_cards]
        header = f"【get_article 查证结果】{law_name} 第{'、'.join(art_nos)}条（新增 {len(new_cards)} 条，复用 {len(reused_cards)} 条）"
        return self.pool.format_tool_output(new_cards, reused_cards, header=header)
