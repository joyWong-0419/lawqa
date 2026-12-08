"""Evidence context builder: turns Top-K RetrievedArticle objects into numbered [E#] evidence cards (plain text).

Design goals (anti-misalignment):
- every article becomes an independent, uniquely numbered card ([E1], [E2], ...)
- ordering follows legal authority: Civil Code -> general interpretation -> special interpretations
  (newer special interpretation first, e.g. 2026 construction interpretation (II) before (I))
- when both construction interpretations are present, a priority banner is prepended
- `related_articles` are shown ONLY if the related article is itself a card in this batch;
  un-retrieved neighbours are never exposed, so the LLM cannot guess their content from memory
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.retrieval.schemas import RetrievedArticle


CONSTRUCTION_OLD_LAW_ID = "construction-contract-interpretation-2020-1"
CONSTRUCTION_NEW_LAW_ID = "construction-contract-interpretation-2026-2"

CONFLICT_BANNER = (
    "【新旧司法解释适用优先级警示】当前检索证据同时包含《建设工程施工合同司法解释（二）》（2026-06-30施行）"
    "与《建设工程施工合同司法解释（一）》（2021-01-01施行）。依据《建设工程施工合同司法解释（二）》第23条，"
    "最高人民法院以前发布的司法解释与该解释不一致的，严格以2026年《建设工程施工合同司法解释（二）》为准，"
    "不得沿用已被替代的旧规则。"
)

_REF_TYPE_LABELS = {
    "explicit_ref": "明文引用",
    "prev_article": "前条",
    "judicial_interp": "司法解释关联",
    "topic_interp": "专题关联",
}

_TIER_HEADERS = {
    1: "=== 一、基本法依据（民法典） ===",
    2: "=== 二、合同编通则配套司法解释 ===",
    3: "=== 三、有名合同专项司法解释（新法优先） ===",
}


@dataclass
class EvidenceCard:
    evidence_id: str
    article: RetrievedArticle

    @property
    def version_id(self) -> str:
        return self.article.version_id

    @property
    def law_id(self) -> str:
        return self.article.law_id

    @property
    def citation(self) -> str:
        return self.article.citation

    @property
    def text(self) -> str:
        return self.article.text

    @property
    def hierarchy_rank(self) -> int:
        return self.article.hierarchy_rank

    @property
    def hierarchy_label(self) -> str:
        return self.article.hierarchy_label

    @property
    def base_effective_from(self) -> str:
        return self.article.base_effective_from

    @property
    def supersedes_note(self) -> str | None:
        return self.article.supersedes_note

    @property
    def article_no(self) -> str:
        return self.article.article_no


@dataclass
class BuiltContext:
    cards: list[EvidenceCard] = field(default_factory=list)
    card_by_id: dict[str, EvidenceCard] = field(default_factory=dict)
    card_by_vid: dict[str, EvidenceCard] = field(default_factory=dict)
    has_construction_conflict_pair: bool = False
    formatted_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cards": [
                {
                    "evidence_id": c.evidence_id,
                    "version_id": c.version_id,
                    "citation": c.citation,
                    "base_effective_from": c.base_effective_from,
                }
                for c in self.cards
            ],
            "has_construction_conflict_pair": self.has_construction_conflict_pair,
        }


def _tier_of(art: RetrievedArticle) -> int:
    if art.hierarchy_rank == 1:
        return 1
    if art.hierarchy_rank == 2:
        return 2
    return 3


def sort_articles_for_context(articles: list[RetrievedArticle]) -> list[RetrievedArticle]:
    tier1 = sorted(
        [a for a in articles if _tier_of(a) == 1],
        key=lambda a: (a.law_id, a.article_no_sort),
    )
    tier2 = sorted(
        [a for a in articles if _tier_of(a) == 2],
        key=lambda a: (a.law_id, a.article_no_sort),
    )
    tier3_all = [a for a in articles if _tier_of(a) == 3]

    law_max_rank: dict[str, int] = {}
    law_best_score: dict[str, float] = {}
    for a in tier3_all:
        law_max_rank[a.law_id] = max(law_max_rank.get(a.law_id, 0), a.hierarchy_rank)
        law_best_score[a.law_id] = max(law_best_score.get(a.law_id, float("-inf")), a.final_score)
    law_order = sorted(
        law_max_rank.keys(),
        key=lambda lid: (-law_max_rank[lid], -law_best_score[lid], lid),
    )
    tier3: list[RetrievedArticle] = []
    for lid in law_order:
        tier3.extend(sorted([a for a in tier3_all if a.law_id == lid], key=lambda a: a.article_no_sort))
    return tier1 + tier2 + tier3


def _format_card(card: EvidenceCard, card_by_vid: dict[str, EvidenceCard]) -> str:
    art = card.article
    chapter = " > ".join(art.chapter_path) if art.chapter_path else "正文"
    lines = [
        f"[{card.evidence_id}] {art.citation}",
        f"位阶：{art.hierarchy_label} | 施行日期：{art.base_effective_from} | 章节：{chapter}",
    ]
    if art.supersedes_note:
        lines.append(f"适用说明：{art.supersedes_note}")

    rel_parts: list[str] = []
    seen: set[tuple[str, str]] = set()
    for r in art.related_articles:
        target = card_by_vid.get(r.version_id)
        if target is None or target.evidence_id == card.evidence_id:
            continue  # NEVER expose related articles whose text is not in this batch
        arrow = "->" if r.direction == "outgoing" else "<-"
        key = (arrow, target.evidence_id)
        if key in seen:
            continue
        seen.add(key)
        label = _REF_TYPE_LABELS.get(r.ref_type, r.ref_type)
        rel_parts.append(f"{arrow} [{target.evidence_id}]{target.citation}（{label}）")
    if rel_parts:
        lines.append("本批内关联脉络：" + "；".join(rel_parts))

    lines.append("条文原文：")
    lines.append(art.text.strip())
    return "\n".join(lines)


def build_evidence_context(articles: list[RetrievedArticle]) -> BuiltContext:
    ordered = sort_articles_for_context(articles)
    cards = [EvidenceCard(evidence_id=f"E{i}", article=a) for i, a in enumerate(ordered, start=1)]
    card_by_id = {c.evidence_id: c for c in cards}
    card_by_vid = {c.version_id: c for c in cards}

    law_ids = {c.law_id for c in cards}
    has_conflict = CONSTRUCTION_OLD_LAW_ID in law_ids and CONSTRUCTION_NEW_LAW_ID in law_ids

    blocks: list[str] = []
    if has_conflict:
        blocks.append(CONFLICT_BANNER)
    current_tier: int | None = None
    for card in cards:
        tier = _tier_of(card.article)
        if tier != current_tier:
            blocks.append(_TIER_HEADERS[tier])
            current_tier = tier
        blocks.append(_format_card(card, card_by_vid))

    return BuiltContext(
        cards=cards,
        card_by_id=card_by_id,
        card_by_vid=card_by_vid,
        has_construction_conflict_pair=has_conflict,
        formatted_text="\n\n".join(blocks),
    )


# ---------------------------------------------------------------------------
# Agentic RAG: append-only dynamic evidence pool
# ---------------------------------------------------------------------------
class EvidencePool:
    """Evidence cards accumulated across multiple tool-calling rounds.

    Rules:
    - IDs are append-only: once [E3] is issued it never changes, so the model's memory of
      "E3" and the verifier's lookup of "E3" always agree.
    - A law article fetched twice (same version_id) reuses its original [E#].
    - `to_built_context()` exports a standard BuiltContext for `verify_answer()`.
    """

    def __init__(self) -> None:
        self.cards: list[EvidenceCard] = []
        self.card_by_id: dict[str, EvidenceCard] = {}
        self.card_by_vid: dict[str, EvidenceCard] = {}
        self._conflict_banner_emitted = False

    @property
    def has_construction_conflict_pair(self) -> bool:
        law_ids = {c.law_id for c in self.cards}
        return CONSTRUCTION_OLD_LAW_ID in law_ids and CONSTRUCTION_NEW_LAW_ID in law_ids

    def add_articles(
        self, articles: list[RetrievedArticle]
    ) -> tuple[list[EvidenceCard], list[EvidenceCard]]:
        """Add articles; returns (new_cards, reused_cards)."""
        reused: list[EvidenceCard] = []
        reused_vids: set[str] = set()
        unseen: list[RetrievedArticle] = []
        unseen_vids: set[str] = set()
        for art in articles:
            if art.version_id in self.card_by_vid:
                if art.version_id not in reused_vids:
                    reused_vids.add(art.version_id)
                    reused.append(self.card_by_vid[art.version_id])
            elif art.version_id not in unseen_vids:
                unseen_vids.add(art.version_id)
                unseen.append(art)

        new_cards: list[EvidenceCard] = []
        for art in sort_articles_for_context(unseen):  # sort only inside this new batch
            card = EvidenceCard(evidence_id=f"E{len(self.cards) + 1}", article=art)
            self.cards.append(card)
            self.card_by_id[card.evidence_id] = card
            self.card_by_vid[card.version_id] = card
            new_cards.append(card)
        return new_cards, reused

    def format_tool_output(
        self,
        new_cards: list[EvidenceCard],
        reused_cards: list[EvidenceCard],
        *,
        header: str = "",
    ) -> str:
        """Text returned to the model as the `tool` message for one tool call."""
        blocks: list[str] = []
        if self.has_construction_conflict_pair and not self._conflict_banner_emitted:
            blocks.append(CONFLICT_BANNER)
            self._conflict_banner_emitted = True
        if header:
            blocks.append(header)
        for card in new_cards:
            blocks.append(_format_card(card, self.card_by_vid))
        if reused_cards:
            blocks.append(
                "【已查证复用提示】以下条文已在前序轮次提供，请直接沿用原编号："
                + "；".join(f"[{c.evidence_id}] {c.citation}" for c in reused_cards)
            )
        if not new_cards and not reused_cards:
            blocks.append("未检索到匹配的法条卡片。")
        return "\n\n".join(blocks)

    def to_built_context(self) -> BuiltContext:
        has_conflict = self.has_construction_conflict_pair
        blocks: list[str] = []
        if has_conflict:
            blocks.append(CONFLICT_BANNER)
        for card in self.cards:
            blocks.append(_format_card(card, self.card_by_vid))
        return BuiltContext(
            cards=list(self.cards),
            card_by_id=dict(self.card_by_id),
            card_by_vid=dict(self.card_by_vid),
            has_construction_conflict_pair=has_conflict,
            formatted_text="\n\n".join(blocks),
        )
