"""Stage 2: Bidirectional 1-Hop Graph Expander + 2-Hop Reference Closure.

Uses legal_cross_refs (read-only) to expand hybrid seed candidates:
1. Forward 1-Hop (all seeds): judicial_interp, topic_interp, explicit_ref, prev_article.
2. Reverse 1-Hop (top-5 Civil Code seeds + all Stage 0 Civil Code anchors):
   judicial_interp & topic_interp with smart contract-type-aware pre-filtering (Cap=5).
3. Lightweight 2-Hop Closure (newly added nodes only): explicit_ref & prev_article only,
   closing self-references (e.g. 民法典584 -> 通则解释62 -> 通则解释60/61) without noise explosion.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .hybrid import HybridCandidate
from .schemas import ArticleRecord, RelatedArticleRef, RouteResult


INTERP_REF_TYPES = ("judicial_interp", "topic_interp")
CLOSURE_REF_TYPES = ("explicit_ref", "prev_article")
GENERAL_INTERP_LAW_ID = "civil-code-contract-general-interpretation-2023"


@dataclass(frozen=True)
class GraphEdge:
    from_version_id: str
    to_version_id: str
    to_law_id: str
    to_article_no: str
    ref_type: str
    ref_text: str


@dataclass
class GraphExpansionOutput:
    candidates: dict[str, HybridCandidate]
    graph_added_ids: list[str] = field(default_factory=list)
    closure_added_ids: list[str] = field(default_factory=list)
    edge_logs: list[dict[str, str]] = field(default_factory=list)


class LegalGraphExpander:
    """In-memory adjacency index over legal_cross_refs (loaded read-only from SQLite)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.outgoing: dict[str, list[GraphEdge]] = {}
        self.incoming: dict[str, list[GraphEdge]] = {}
        self._load_graph()

    def _load_graph(self) -> None:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            # Resolve (law_id, article_no) -> version_id
            vid_lookup: dict[tuple[str, str], str] = {}
            for row in conn.execute(
                "SELECT version_id, law_id, article_no FROM legal_article_versions ORDER BY article_no_sort"
            ):
                vid_lookup.setdefault((row["law_id"], row["article_no"]), row["version_id"])

            seen_pairs: set[tuple[str, str]] = set()
            for row in conn.execute(
                "SELECT from_version_id, to_law_id, to_article_no, ref_type, ref_text "
                "FROM legal_cross_refs ORDER BY char_offset, ref_id"
            ):
                src = row["from_version_id"]
                dst = vid_lookup.get((row["to_law_id"], row["to_article_no"]))
                if not dst or dst == src:
                    continue
                if (src, dst) in seen_pairs:
                    continue
                seen_pairs.add((src, dst))
                edge = GraphEdge(
                    from_version_id=src,
                    to_version_id=dst,
                    to_law_id=row["to_law_id"],
                    to_article_no=row["to_article_no"],
                    ref_type=row["ref_type"],
                    ref_text=row["ref_text"],
                )
                self.outgoing.setdefault(src, []).append(edge)
                self.incoming.setdefault(dst, []).append(edge)
        finally:
            conn.close()

    def get_parent_articles(self, version_id: str) -> list[GraphEdge]:
        """For a judicial interpretation article, return outgoing edges to its Civil Code parent(s)."""
        return [
            e
            for e in self.outgoing.get(version_id, [])
            if e.to_law_id == "civil-code-cn" and e.ref_type in INTERP_REF_TYPES
        ]

    def get_child_interpretations(self, civil_code_vid: str) -> list[GraphEdge]:
        """For a Civil Code article, return incoming judicial_interp/topic_interp edges."""
        return [
            e
            for e in self.incoming.get(civil_code_vid, [])
            if e.ref_type in INTERP_REF_TYPES
        ]

    def get_prev_article_edges(self, version_id: str) -> list[GraphEdge]:
        """Return outgoing prev_article edges (e.g., 第511条 -> 第510条)."""
        return [
            e for e in self.outgoing.get(version_id, []) if e.ref_type == "prev_article"
        ]

    def get_related_refs(
        self,
        version_id: str,
        final_vid_set: set[str],
        record_by_vid: dict[str, ArticleRecord],
    ) -> list[RelatedArticleRef]:
        """Build structured RelatedArticleRef metadata for a retrieved article."""
        refs: list[RelatedArticleRef] = []
        seen: set[tuple[str, str]] = set()

        for edge in self.outgoing.get(version_id, []):
            rec = record_by_vid.get(edge.to_version_id)
            if not rec or (edge.to_version_id, "outgoing") in seen:
                continue
            seen.add((edge.to_version_id, "outgoing"))
            refs.append(
                RelatedArticleRef(
                    version_id=rec.version_id,
                    law_id=rec.law_id,
                    short_title=rec.short_title,
                    article_no=rec.article_no,
                    ref_type=edge.ref_type,
                    direction="outgoing",
                    ref_text=edge.ref_text,
                    in_final_results=rec.version_id in final_vid_set,
                )
            )

        for edge in self.incoming.get(version_id, []):
            if edge.ref_type not in INTERP_REF_TYPES and edge.ref_type != "prev_article":
                continue
            rec = record_by_vid.get(edge.from_version_id)
            if not rec or (edge.from_version_id, "incoming") in seen:
                continue
            seen.add((edge.from_version_id, "incoming"))
            refs.append(
                RelatedArticleRef(
                    version_id=rec.version_id,
                    law_id=rec.law_id,
                    short_title=rec.short_title,
                    article_no=rec.article_no,
                    ref_type=edge.ref_type,
                    direction="incoming",
                    ref_text=edge.ref_text,
                    in_final_results=rec.version_id in final_vid_set,
                )
            )
        return refs

    def expand(
        self,
        seeds: Sequence[HybridCandidate],
        *,
        record_by_vid: dict[str, ArticleRecord],
        route: RouteResult | None = None,
        dense_scorer: Callable[[Sequence[str]], dict[str, float]] | None = None,
        reverse_seed_top_k: int = 5,
        reverse_cap_per_article: int = 5,
        reverse_preferred_law_bonus: float = 0.08,
        reverse_general_interp_bonus: float = 0.03,
        enable_closure: bool = True,
        max_candidate_pool: int = 35,
    ) -> GraphExpansionOutput:
        pool: dict[str, HybridCandidate] = {
            c.version_id: HybridCandidate(
                version_id=c.version_id,
                rrf_score=c.rrf_score,
                bm25_score=c.bm25_score,
                dense_score=c.dense_score,
                bm25_rank=c.bm25_rank,
                dense_rank=c.dense_rank,
                is_anchor=c.is_anchor,
                sources=list(c.sources),
            )
            for c in seeds
        }
        seed_ids = [c.version_id for c in seeds]
        seed_set = set(seed_ids)
        preferred_laws = set(route.preferred_law_ids) if route else set()
        special_preferred_laws = {
            lid for lid in preferred_laws if lid not in {"civil-code-cn", GENERAL_INTERP_LAW_ID}
        }

        hop1_added: list[str] = []
        closure_added: list[str] = []
        edge_logs: list[dict[str, str]] = []
        # Track priority of graph-added nodes for trimming if pool > max_candidate_pool
        node_priority: dict[str, tuple[int, float]] = {}

        def _add_node(vid: str, tag: str, priority_tier: int, score_hint: float, bucket: list[str]) -> bool:
            if vid not in record_by_vid:
                return False
            is_new = vid not in pool
            if is_new:
                pool[vid] = HybridCandidate(version_id=vid, dense_score=score_hint if score_hint > 0 else None)
                bucket.append(vid)
                node_priority[vid] = (priority_tier, score_hint)
            else:
                if vid not in seed_set:
                    old_tier, old_sc = node_priority.get(vid, (0, 0.0))
                    if (priority_tier, score_hint) > (old_tier, old_sc):
                        node_priority[vid] = (priority_tier, score_hint)
            if tag not in pool[vid].sources:
                pool[vid].sources.append(tag)
            return is_new

        # --- Step 2A: Forward 1-Hop for ALL seeds ---
        for src_vid in seed_ids:
            for edge in self.outgoing.get(src_vid, []):
                dst = edge.to_version_id
                if edge.ref_type == "prev_article":
                    tier = 4
                elif edge.ref_type in INTERP_REF_TYPES:
                    tier = 3
                else:  # explicit_ref
                    tier = 3
                tag = f"graph_forward:from={src_vid}:type={edge.ref_type}"
                _add_node(dst, tag, tier, 0.0, hop1_added)
                edge_logs.append(
                    {
                        "stage": "forward_1hop",
                        "from": src_vid,
                        "to": dst,
                        "ref_type": edge.ref_type,
                        "ref_text": edge.ref_text,
                    }
                )

        # --- Step 2B: Reverse 1-Hop for top-K Civil Code seeds + ALL Stage 0 Civil Code anchors ---
        reverse_targets: list[str] = []
        cc_count = 0
        for c in seeds:
            rec = record_by_vid.get(c.version_id)
            if not rec or rec.law_id != "civil-code-cn":
                continue
            if c.is_anchor:
                if c.version_id not in reverse_targets:
                    reverse_targets.append(c.version_id)
            elif cc_count < reverse_seed_top_k:
                if c.version_id not in reverse_targets:
                    reverse_targets.append(c.version_id)
                cc_count += 1

        for cc_vid in reverse_targets:
            rev_edges = self.get_child_interpretations(cc_vid)
            if not rev_edges:
                continue

            # Pre-score with dense similarity + contract-type / general-interp bonuses
            child_vids = [e.from_version_id for e in rev_edges]
            dense_map = dense_scorer(child_vids) if dense_scorer else {}

            scored_edges: list[tuple[float, float, GraphEdge]] = []
            for e in rev_edges:
                rec = record_by_vid.get(e.from_version_id)
                if not rec:
                    continue
                d_sim = float(dense_map.get(e.from_version_id, 0.0))
                bonus = 0.0
                if rec.law_id in special_preferred_laws:
                    bonus += reverse_preferred_law_bonus
                elif rec.law_id == GENERAL_INTERP_LAW_ID:
                    bonus += reverse_general_interp_bonus
                # Slight tie-break preference for explicit judicial_interp over topic_interp
                type_tie = 0.005 if e.ref_type == "judicial_interp" else 0.0
                scored_edges.append((d_sim + bonus + type_tie, d_sim, e))

            scored_edges.sort(key=lambda x: -x[0])

            # Diversity-aware truncation when hub exceeds reverse_cap_per_article
            if len(scored_edges) > reverse_cap_per_article:
                chosen: list[tuple[float, float, GraphEdge]] = []
                chosen_vids: set[str] = set()

                # Reserve top-1 from matched special contract law if available
                if special_preferred_laws:
                    for item in scored_edges:
                        rec = record_by_vid[item[2].from_version_id]
                        if rec.law_id in special_preferred_laws:
                            chosen.append(item)
                            chosen_vids.add(item[2].from_version_id)
                            break

                # Reserve top-1 from contract-general-interpretation if available
                for item in scored_edges:
                    vid_i = item[2].from_version_id
                    if vid_i in chosen_vids:
                        continue
                    if record_by_vid[vid_i].law_id == GENERAL_INTERP_LAW_ID:
                        chosen.append(item)
                        chosen_vids.add(vid_i)
                        break

                # Fill remaining slots up to cap by combined score
                for item in scored_edges:
                    if len(chosen) >= reverse_cap_per_article:
                        break
                    vid_i = item[2].from_version_id
                    if vid_i not in chosen_vids:
                        chosen.append(item)
                        chosen_vids.add(vid_i)
                selected_edges = chosen
            else:
                selected_edges = scored_edges

            for combined_sc, d_sim, e in selected_edges:
                child_vid = e.from_version_id
                tag = f"graph_reverse:from={cc_vid}:type={e.ref_type}"
                tier = 2 if e.ref_type == "judicial_interp" else 1
                _add_node(child_vid, tag, tier, d_sim or combined_sc, hop1_added)
                edge_logs.append(
                    {
                        "stage": "reverse_1hop",
                        "from": cc_vid,
                        "to": child_vid,
                        "ref_type": e.ref_type,
                        "ref_text": e.ref_text,
                    }
                )

        # --- Step 2C: Lightweight 2-Hop Closure (explicit_ref & prev_article from newly added nodes) ---
        if enable_closure and hop1_added:
            for newly_added_vid in list(hop1_added):
                for edge in self.outgoing.get(newly_added_vid, []):
                    if edge.ref_type not in CLOSURE_REF_TYPES:
                        continue
                    dst = edge.to_version_id
                    tag = f"graph_closure:from={newly_added_vid}:type={edge.ref_type}"
                    _add_node(dst, tag, 4, 0.0, closure_added)
                    edge_logs.append(
                        {
                            "stage": "closure_2hop",
                            "from": newly_added_vid,
                            "to": dst,
                            "ref_type": edge.ref_type,
                            "ref_text": edge.ref_text,
                        }
                    )

        # --- Step 2D: Enforce candidate pool ceiling without dropping seeds ---
        if len(pool) > max_candidate_pool:
            non_seed_vids = [vid for vid in pool if vid not in seed_set]
            # Fill dense scores for non-seeds if available to break ties cleanly
            if dense_scorer and non_seed_vids:
                missing_dense = [v for v in non_seed_vids if pool[v].dense_score is None]
                if missing_dense:
                    dmap = dense_scorer(missing_dense)
                    for v, sc in dmap.items():
                        pool[v].dense_score = sc
                        tier, _ = node_priority.get(v, (1, 0.0))
                        node_priority[v] = (tier, sc)

            non_seed_vids.sort(key=lambda v: node_priority.get(v, (0, 0.0)), reverse=True)
            allowed_extra = max(0, max_candidate_pool - len(seed_set))
            keep_set = seed_set | set(non_seed_vids[:allowed_extra])
            pool = {vid: cand for vid, cand in pool.items() if vid in keep_set}
            hop1_added = [v for v in hop1_added if v in keep_set]
            closure_added = [v for v in closure_added if v in keep_set]

        return GraphExpansionOutput(
            candidates=pool,
            graph_added_ids=hop1_added,
            closure_added_ids=closure_added,
            edge_logs=edge_logs,
        )
