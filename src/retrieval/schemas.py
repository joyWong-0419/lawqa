"""Unified data schemas and legal metadata registry for the retrieval engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


LAW_METADATA_REGISTRY: dict[str, dict[str, Any]] = {
    "civil-code-cn": {
        "hierarchy": "statute",
        "hierarchy_label": "法律（基本法）",
        "hierarchy_rank": 1,
        "contract_domain": "general",
        "supersedes_note": None,
    },
    "civil-code-contract-general-interpretation-2023": {
        "hierarchy": "general_judicial_interp",
        "hierarchy_label": "司法解释（合同编通则）",
        "hierarchy_rank": 2,
        "contract_domain": "general",
        "supersedes_note": "自2023-12-05起施行，系民法典合同编通则配套系统性司法解释",
    },
    "sale-contract-interpretation-2020": {
        "hierarchy": "special_judicial_interp",
        "hierarchy_label": "司法解释（买卖合同专项）",
        "hierarchy_rank": 3,
        "contract_domain": "sale",
        "supersedes_note": "2020年修正，2021-01-01起施行；特别法优于一般法，优先适用于买卖合同纠纷",
    },
    "housing-rental-contract-interpretation-2020": {
        "hierarchy": "special_judicial_interp",
        "hierarchy_label": "司法解释（城镇房屋租赁专项）",
        "hierarchy_rank": 3,
        "contract_domain": "housing_rental",
        "supersedes_note": "2020年修正，2021-01-01起施行；优先适用于城镇房屋租赁合同纠纷",
    },
    "technology-contract-interpretation-2020": {
        "hierarchy": "special_judicial_interp",
        "hierarchy_label": "司法解释（技术合同专项）",
        "hierarchy_rank": 3,
        "contract_domain": "technology",
        "supersedes_note": "2020年修正，2021-01-01起施行；优先适用于技术开发、转让、许可、咨询与服务合同纠纷",
    },
    "construction-contract-interpretation-2020-1": {
        "hierarchy": "special_judicial_interp",
        "hierarchy_label": "司法解释（建设工程施工专项一）",
        "hierarchy_rank": 3,
        "contract_domain": "construction",
        "supersedes_note": "2021-01-01起施行；与2026年建工解释（二）不一致的，以建工解释（二）为准",
    },
    "construction-contract-interpretation-2026-2": {
        "hierarchy": "special_judicial_interp",
        "hierarchy_label": "司法解释（建设工程施工专项二·最新）",
        "hierarchy_rank": 4,
        "contract_domain": "construction",
        "supersedes_note": "自2026-06-30起施行，第23条明确最高法以前发布的司法解释与本解释不一致的，以本解释为准（新法优于建工解释一冲突规则）",
    },
    "financial-leasing-contract-interpretation-2020": {
        "hierarchy": "special_judicial_interp",
        "hierarchy_label": "司法解释（融资租赁专项）",
        "hierarchy_rank": 3,
        "contract_domain": "financial_leasing",
        "supersedes_note": "2020年修正，2021-01-01起施行；优先适用于融资租赁合同纠纷",
    },
    "civil-code-security-system-interpretation-2020": {
        "hierarchy": "special_judicial_interp",
        "hierarchy_label": "司法解释（民法典担保制度）",
        "hierarchy_rank": 3,
        "contract_domain": "security",
        "supersedes_note": "自2021-01-01起施行，系民法典保证、抵押、质押、留置及非典型担保配套系统性司法解释",
    },
}


def get_law_registry_info(law_id: str) -> dict[str, Any]:
    return LAW_METADATA_REGISTRY.get(
        law_id,
        {
            "hierarchy": "unknown",
            "hierarchy_label": "其他规范性文件",
            "hierarchy_rank": 0,
            "contract_domain": "general",
            "supersedes_note": None,
        },
    )


@dataclass
class LegalSourceMeta:
    law_id: str
    title: str
    short_title: str
    enacting_body: str | None = None
    enacted_on: str | None = None
    base_effective_from: str = ""
    hierarchy: str = "unknown"
    hierarchy_label: str = ""
    hierarchy_rank: int = 0
    contract_domain: str = "general"
    supersedes_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArticleRecord:
    idx: int
    version_id: str
    law_id: str
    title: str
    short_title: str
    article_no: str
    article_no_sort: int
    chapter_path: list[str]
    text: str
    indexable_text: str
    topics: list[str] = field(default_factory=list)
    enacting_body: str | None = None
    enacted_on: str | None = None
    base_effective_from: str = ""
    hierarchy: str = "unknown"
    hierarchy_label: str = ""
    hierarchy_rank: int = 0
    contract_domain: str = "general"
    supersedes_note: str | None = None
    is_contract_core: bool = True

    @property
    def citation(self) -> str:
        return f"《{self.short_title}》第{self.article_no}条"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citation"] = self.citation
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArticleRecord:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class RelatedArticleRef:
    version_id: str
    law_id: str
    short_title: str
    article_no: str
    ref_type: str
    direction: str  # "outgoing" | "incoming"
    ref_text: str
    in_final_results: bool = False

    @property
    def citation(self) -> str:
        return f"《{self.short_title}》第{self.article_no}条"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citation"] = self.citation
        return d


@dataclass
class SubQuery:
    sub_query_id: str
    query_text: str
    intent_label: str = "general_qa"
    clause_type: str | None = None
    risk_focus: str | None = None
    preferred_law_ids: list[str] = field(default_factory=list)
    preferred_chapters: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    source_span: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdaptedQuery:
    original_text: str
    mode: str  # "qa" | "contract_clause"
    adapter_backend: str  # "passthrough" | "heuristic" | "llm"
    cleaned_text: str
    contract_type: str | None = None
    detected_clause_types: list[str] = field(default_factory=list)
    sub_queries: list[SubQuery] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "mode": self.mode,
            "adapter_backend": self.adapter_backend,
            "cleaned_text": self.cleaned_text,
            "contract_type": self.contract_type,
            "detected_clause_types": list(self.detected_clause_types),
            "sub_queries": [sq.to_dict() for sq in self.sub_queries],
        }


@dataclass
class RouteResult:
    anchor_ids: list[str] = field(default_factory=list)
    parsed_citations: list[dict[str, str]] = field(default_factory=list)
    detected_contract_types: list[str] = field(default_factory=list)
    preferred_law_ids: list[str] = field(default_factory=list)
    preferred_chapters: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedArticle:
    version_id: str
    law_id: str
    title: str
    short_title: str
    article_no: str
    article_no_sort: int
    chapter_path: list[str]
    text: str
    citation: str
    # Rich legal authority & applicability metadata (for QA + Contract Review)
    enacting_body: str | None = None
    enacted_on: str | None = None
    base_effective_from: str = ""
    hierarchy: str = "unknown"
    hierarchy_label: str = ""
    hierarchy_rank: int = 0
    contract_domain: str = "general"
    supersedes_note: str | None = None
    topics: list[str] = field(default_factory=list)
    # Retrieval scores & explainability
    final_score: float = 0.0
    rerank_score: float | None = None
    rrf_score: float | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    sources: list[str] = field(default_factory=list)
    matched_sub_queries: list[str] = field(default_factory=list)
    pairing_protected: bool = False
    pairing_reason: str | None = None
    related_articles: list[RelatedArticleRef] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["related_articles"] = [r.to_dict() for r in self.related_articles]
        return d

    @classmethod
    def from_record(
        cls,
        record: ArticleRecord,
        *,
        final_score: float = 0.0,
        rerank_score: float | None = None,
        rrf_score: float | None = None,
        bm25_score: float | None = None,
        dense_score: float | None = None,
        sources: list[str] | None = None,
        matched_sub_queries: list[str] | None = None,
        pairing_protected: bool = False,
        pairing_reason: str | None = None,
        related_articles: list[RelatedArticleRef] | None = None,
    ) -> RetrievedArticle:
        return cls(
            version_id=record.version_id,
            law_id=record.law_id,
            title=record.title,
            short_title=record.short_title,
            article_no=record.article_no,
            article_no_sort=record.article_no_sort,
            chapter_path=list(record.chapter_path),
            text=record.text,
            citation=record.citation,
            enacting_body=record.enacting_body,
            enacted_on=record.enacted_on,
            base_effective_from=record.base_effective_from,
            hierarchy=record.hierarchy,
            hierarchy_label=record.hierarchy_label,
            hierarchy_rank=record.hierarchy_rank,
            contract_domain=record.contract_domain,
            supersedes_note=record.supersedes_note,
            topics=list(record.topics),
            final_score=final_score,
            rerank_score=rerank_score,
            rrf_score=rrf_score,
            bm25_score=bm25_score,
            dense_score=dense_score,
            sources=list(sources or []),
            matched_sub_queries=list(matched_sub_queries or []),
            pairing_protected=pairing_protected,
            pairing_reason=pairing_reason,
            related_articles=list(related_articles or []),
        )


@dataclass
class RetrievalTrace:
    adapted_query: AdaptedQuery
    sub_query_traces: list[dict[str, Any]] = field(default_factory=list)
    merged_candidate_count: int = 0
    merged_candidate_ids: list[str] = field(default_factory=list)
    graph_added_count: int = 0
    graph_closure_added_count: int = 0
    pairing_events: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    ablation_flags: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapted_query": self.adapted_query.to_dict(),
            "sub_query_traces": self.sub_query_traces,
            "merged_candidate_count": self.merged_candidate_count,
            "merged_candidate_ids": self.merged_candidate_ids,
            "graph_added_count": self.graph_added_count,
            "graph_closure_added_count": self.graph_closure_added_count,
            "pairing_events": self.pairing_events,
            "latency_ms": self.latency_ms,
            "ablation_flags": self.ablation_flags,
        }


@dataclass
class RetrievalResult:
    query: str
    articles: list[RetrievedArticle]
    trace: RetrievalTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "articles": [a.to_dict() for a in self.articles],
            "trace": self.trace.to_dict(),
        }
