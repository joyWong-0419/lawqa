"""Stage 3: Cross-Encoder Reranker + Bidirectional Parent-Child & prev_article Pairing Protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .graph_expander import LegalGraphExpander
from .providers import RerankProvider
from .schemas import ArticleRecord, RetrievedArticle, SubQuery


@dataclass
class MergedCandidate:
    version_id: str
    rrf_score: float = 0.0
    bm25_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None
    is_anchor: bool = False
    sources: list[str] = field(default_factory=list)
    matched_sub_queries: list[str] = field(default_factory=list)
    pairing_protected: bool = False
    pairing_reason: str | None = None

    def sort_score(self, use_rerank: bool) -> tuple[float, int, float]:
        if use_rerank and self.rerank_score is not None:
            return (self.rerank_score, 1 if self.is_anchor else 0, self.rrf_score)
        return (1.0 if self.is_anchor else 0.0, 0, self.rrf_score + (self.dense_score or 0.0) * 1e-4)


class LegalReranker:
    """Reranks candidates and enforces bidirectional parent-child + prev_article protection."""

    def __init__(self, rerank_provider: RerankProvider | None = None) -> None:
        self.rerank_provider = rerank_provider

    def rerank_and_select(
        self,
        *,
        original_query: str,
        sub_queries: list[SubQuery],
        candidates: dict[str, MergedCandidate],
        record_by_vid: dict[str, ArticleRecord],
        graph_expander: LegalGraphExpander | None = None,
        enable_rerank: bool = True,
        final_top_k: int = 8,
        enable_pairing_protection: bool = True,
        pairing_anchor_top_k: int = 3,
        pairing_lookahead_rank: int = 14,
        enable_prev_article_protection: bool = True,
    ) -> tuple[list[RetrievedArticle], list[dict[str, Any]]]:
        if not candidates:
            return [], []

        cand_list = list(candidates.values())
        use_rerank = bool(enable_rerank and self.rerank_provider is not None)

        if use_rerank and self.rerank_provider is not None:
            docs = [record_by_vid[c.version_id].indexable_text for c in cand_list]
            if len(sub_queries) <= 1:
                q_text = sub_queries[0].query_text if sub_queries else original_query
                scores = self.rerank_provider.rerank(q_text, docs)
                for c, sc in zip(cand_list, scores):
                    c.rerank_score = float(sc)
            else:
                # Multi-subquery contract review mode: score each sub-query against all candidates
                # and take each candidate's maximum relevance score across sub-queries.
                best_scores = [-1e9] * len(cand_list)
                for sq in sub_queries:
                    sq_scores = self.rerank_provider.rerank(sq.query_text, docs)
                    for i, sc in enumerate(sq_scores):
                        if float(sc) > best_scores[i]:
                            best_scores[i] = float(sc)
                for c, sc in zip(cand_list, best_scores):
                    c.rerank_score = float(sc)

        ranked = sorted(cand_list, key=lambda c: c.sort_score(use_rerank), reverse=True)

        # Multi-subquery coverage guarantee (contract review mode):
        # ensure every decomposed sub-query contributes at least its top-1 candidate before global fill.
        coverage_protected_vids: set[str] = set()
        if len(sub_queries) > 1 and final_top_k >= len(sub_queries):
            selected: list[MergedCandidate] = []
            selected_vids: set[str] = set()
            for sq in sub_queries:
                best_for_sq = next(
                    (
                        c
                        for c in ranked
                        if sq.sub_query_id in c.matched_sub_queries
                        and c.version_id not in selected_vids
                    ),
                    None,
                )
                if best_for_sq is not None:
                    selected.append(best_for_sq)
                    selected_vids.add(best_for_sq.version_id)
                    coverage_protected_vids.add(best_for_sq.version_id)
            for c in ranked:
                if len(selected) >= final_top_k:
                    break
                if c.version_id not in selected_vids:
                    selected.append(c)
                    selected_vids.add(c.version_id)
            selected.sort(key=lambda c: c.sort_score(use_rerank), reverse=True)
        else:
            selected = list(ranked[:final_top_k])
            selected_vids = {c.version_id for c in selected}

        rank_by_vid = {c.version_id: idx + 1 for idx, c in enumerate(ranked)}
        pairing_events: list[dict[str, Any]] = []

        def _promote_candidate(
            partner: MergedCandidate,
            *,
            trigger_vid: str,
            direction: str,
        ) -> bool:
            if partner.version_id in selected_vids:
                return False

            partner.pairing_protected = True
            partner.pairing_reason = f"{direction}:{trigger_vid}"
            tag = f"pairing_protection:{direction}"
            if tag not in partner.sources:
                partner.sources.append(tag)

            if len(selected) < final_top_k:
                selected.append(partner)
                selected_vids.add(partner.version_id)
                pairing_events.append(
                    {
                        "direction": direction,
                        "trigger_version_id": trigger_vid,
                        "promoted_version_id": partner.version_id,
                        "original_rank": rank_by_vid.get(partner.version_id),
                        "evicted_version_id": None,
                    }
                )
                return True

            # Find lowest-ranked replaceable item outside top anchors, coverage anchors & protected items
            protected_floor = min(pairing_anchor_top_k, len(selected))
            evict_idx: int | None = None
            for i in range(len(selected) - 1, protected_floor - 1, -1):
                cand_i = selected[i]
                if (
                    not cand_i.pairing_protected
                    and not cand_i.is_anchor
                    and cand_i.version_id not in coverage_protected_vids
                ):
                    evict_idx = i
                    break

            if evict_idx is None:
                return False

            evicted = selected[evict_idx]
            selected[evict_idx] = partner
            selected_vids.discard(evicted.version_id)
            selected_vids.add(partner.version_id)
            pairing_events.append(
                {
                    "direction": direction,
                    "trigger_version_id": trigger_vid,
                    "promoted_version_id": partner.version_id,
                    "original_rank": rank_by_vid.get(partner.version_id),
                    "evicted_version_id": evicted.version_id,
                }
            )
            return True

        # --- Bidirectional Parent-Child Pairing Protection ---
        if enable_pairing_protection and graph_expander is not None and len(ranked) > final_top_k:
            lookahead = [c for c in ranked[:pairing_lookahead_rank] if c.version_id not in selected_vids]
            # Snapshot top-N anchors before replacements
            top_anchors = list(selected[:pairing_anchor_top_k])

            for anchor in top_anchors:
                rec = record_by_vid[anchor.version_id]
                if rec.law_id == "civil-code-cn":
                    # Parent -> Child protection
                    child_vids = {
                        e.from_version_id
                        for e in graph_expander.get_child_interpretations(anchor.version_id)
                    }
                    if not child_vids or (child_vids & selected_vids):
                        continue
                    best_child = next((c for c in lookahead if c.version_id in child_vids), None)
                    if best_child is not None:
                        _promote_candidate(
                            best_child,
                            trigger_vid=anchor.version_id,
                            direction="parent_to_child",
                        )
                else:
                    # Child -> Parent protection (bounded to lookahead window so irrelevant rank-30+ items don't evict)
                    parent_vids = {
                        e.to_version_id
                        for e in graph_expander.get_parent_articles(anchor.version_id)
                    }
                    if not parent_vids or (parent_vids & selected_vids):
                        continue
                    best_parent = next((c for c in lookahead if c.version_id in parent_vids), None)
                    if best_parent is not None:
                        _promote_candidate(
                            best_parent,
                            trigger_vid=anchor.version_id,
                            direction="child_to_parent",
                        )

        # --- prev_article Protection (prevent "前条" dangling reference in final results) ---
        if enable_prev_article_protection and graph_expander is not None and len(ranked) > final_top_k:
            snapshot = list(selected)
            for item in snapshot:
                prev_targets = {
                    e.to_version_id for e in graph_expander.get_prev_article_edges(item.version_id)
                }
                if not prev_targets or (prev_targets & selected_vids):
                    continue
                best_prev = next(
                    (c for c in ranked[final_top_k:] if c.version_id in prev_targets),
                    None,
                )
                if best_prev is not None:
                    _promote_candidate(
                        best_prev,
                        trigger_vid=item.version_id,
                        direction="prev_article",
                    )

        # Assemble RetrievedArticle objects with rich legal metadata + related_articles links
        final_vid_set = {c.version_id for c in selected}
        output: list[RetrievedArticle] = []
        for c in selected:
            rec = record_by_vid[c.version_id]
            final_score = (
                c.rerank_score
                if (use_rerank and c.rerank_score is not None)
                else c.rrf_score
            )
            related = (
                graph_expander.get_related_refs(c.version_id, final_vid_set, record_by_vid)
                if graph_expander is not None
                else []
            )
            output.append(
                RetrievedArticle.from_record(
                    rec,
                    final_score=round(float(final_score), 6),
                    rerank_score=round(float(c.rerank_score), 6) if c.rerank_score is not None else None,
                    rrf_score=round(float(c.rrf_score), 6),
                    bm25_score=round(float(c.bm25_score), 6) if c.bm25_score is not None else None,
                    dense_score=round(float(c.dense_score), 6) if c.dense_score is not None else None,
                    sources=c.sources,
                    matched_sub_queries=c.matched_sub_queries,
                    pairing_protected=c.pairing_protected,
                    pairing_reason=c.pairing_reason,
                    related_articles=related,
                )
            )
        return output, pairing_events
