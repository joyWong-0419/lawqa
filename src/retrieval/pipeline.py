"""End-to-end Legal Retrieval Pipeline (Query Adapter + Stage 0/1/2/3 + Ablation Switches)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .graph_expander import LegalGraphExpander
from .hybrid import HybridRetriever
from .providers import (
    DeterministicHashEmbeddingProvider,
    EmbeddingProvider,
    LLMChatProvider,
    LexicalOverlapRerankProvider,
    RerankProvider,
    create_chat_provider,
    create_embedding_provider,
    create_rerank_provider,
    load_dotenv_if_present,
)
from .query_adapter import QueryAdapter
from .reranker import LegalReranker, MergedCandidate
from .router import QueryRouter
from .schemas import RetrievalResult, RetrievalTrace, RouteResult


class LegalRetrievalPipeline:
    """Orchestrates Query Adapter -> Stage 0 Router -> Stage 1 Hybrid -> Stage 2 Graph -> Stage 3 Rerank."""

    def __init__(
        self,
        *,
        router: QueryRouter,
        hybrid: HybridRetriever,
        graph_expander: LegalGraphExpander,
        reranker: LegalReranker,
        query_adapter: QueryAdapter,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.router = router
        self.hybrid = hybrid
        self.graph_expander = graph_expander
        self.reranker = reranker
        self.query_adapter = query_adapter
        self.config = config or {}

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        *,
        project_root: str | Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        rerank_provider: RerankProvider | None = None,
        chat_provider: LLMChatProvider | None = None,
        offline_mode: bool = False,
        use_in_memory_index: bool = False,
    ) -> LegalRetrievalPipeline:
        cfg_path = Path(config_path).resolve()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        root = Path(project_root).resolve() if project_root else cfg_path.parents[1]
        load_dotenv_if_present(root / ".env")

        paths = cfg.get("paths", {})
        db_path = (root / paths.get("db_path", "data/legal_sources_civil_code.sqlite")).resolve()
        index_dir = (root / paths.get("index_dir", "data/indexes")).resolve()
        dict_path = (root / paths.get("legal_terms_dict", "config/legal_terms_dict.txt")).resolve()

        prov_cfg = cfg.get("providers", {})
        if embedding_provider is None:
            if offline_mode:
                embedding_provider = DeterministicHashEmbeddingProvider()
            else:
                embedding_provider = create_embedding_provider(prov_cfg.get("embedding", {}))
        if rerank_provider is None:
            if offline_mode:
                rerank_provider = LexicalOverlapRerankProvider()
            else:
                rerank_provider = create_rerank_provider(prov_cfg.get("rerank", {}))
        if chat_provider is None and not offline_mode:
            chat_provider = create_chat_provider(prov_cfg.get("query_adapter_llm", {}))

        s0_cfg = cfg.get("stage0_router", {})
        hybrid_kwargs = {
            "preferred_law_boost": float(s0_cfg.get("preferred_law_boost", 0.005)),
            "preferred_chapter_boost": float(s0_cfg.get("preferred_chapter_boost", 0.003)),
            "contract_domain_prior_boost": float(s0_cfg.get("contract_domain_prior_boost", 0.0015)),
        }

        if use_in_memory_index or offline_mode or not (index_dir / "articles_meta.json").is_file():
            hybrid = HybridRetriever.from_sqlite_in_memory(
                db_path,
                dict_path=dict_path,
                embedding_provider=embedding_provider,
                **hybrid_kwargs,
            )
        else:
            hybrid = HybridRetriever.from_index_dir(
                index_dir,
                db_path=db_path,
                dict_path=dict_path,
                embedding_provider=embedding_provider,
                **hybrid_kwargs,
            )

        qa_cfg = cfg.get("query_adapter", {})
        query_adapter = QueryAdapter(
            clause_length_threshold=int(qa_cfg.get("clause_length_threshold", 65)),
            max_sub_queries=int(qa_cfg.get("max_sub_queries", 4)),
            chat_provider=chat_provider,
            use_llm=bool(qa_cfg.get("use_llm_when_enabled", False) and chat_provider is not None),
        )

        return cls(
            router=QueryRouter(db_path),
            hybrid=hybrid,
            graph_expander=LegalGraphExpander(db_path),
            reranker=LegalReranker(rerank_provider),
            query_adapter=query_adapter,
            config=cfg,
        )

    def retrieve_for_clause(
        self,
        clause_text: str,
        *,
        contract_type: str | None = None,
        clause_type: str | None = None,
        top_k: int | None = None,
        **ablation_overrides: Any,
    ) -> RetrievalResult:
        """Dedicated entry point for Contract Review legality checking."""
        return self.retrieve(
            clause_text,
            mode="contract_clause",
            contract_type=contract_type,
            clause_type=clause_type,
            top_k=top_k,
            **ablation_overrides,
        )

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "auto",
        contract_type: str | None = None,
        clause_type: str | None = None,
        top_k: int | None = None,
        enable_query_adapter: bool | None = None,
        enable_router: bool | None = None,
        enable_bm25: bool | None = None,
        enable_dense: bool | None = None,
        enable_graph: bool | None = None,
        enable_graph_closure: bool | None = None,
        enable_rerank: bool | None = None,
        enable_pairing_protection: bool | None = None,
        enable_prev_article_protection: bool | None = None,
    ) -> RetrievalResult:
        t_total_start = time.perf_counter()
        latency_ms: dict[str, float] = {}

        qa_cfg = self.config.get("query_adapter", {})
        s0_cfg = self.config.get("stage0_router", {})
        s1_cfg = self.config.get("stage1_hybrid", {})
        s2_cfg = self.config.get("stage2_graph", {})
        s3_cfg = self.config.get("stage3_rerank", {})

        flags = {
            "enable_query_adapter": bool(
                qa_cfg.get("enable_query_adapter", True)
                if enable_query_adapter is None
                else enable_query_adapter
            ),
            "enable_router": bool(
                s0_cfg.get("enable_router", True) if enable_router is None else enable_router
            ),
            "enable_bm25": bool(
                s1_cfg.get("enable_bm25", True) if enable_bm25 is None else enable_bm25
            ),
            "enable_dense": bool(
                s1_cfg.get("enable_dense", True) if enable_dense is None else enable_dense
            ),
            "enable_graph": bool(
                s2_cfg.get("enable_graph", True) if enable_graph is None else enable_graph
            ),
            "enable_graph_closure": bool(
                s2_cfg.get("enable_graph_closure", True)
                if enable_graph_closure is None
                else enable_graph_closure
            ),
            "enable_rerank": bool(
                s3_cfg.get("enable_rerank", True) if enable_rerank is None else enable_rerank
            ),
            "enable_pairing_protection": bool(
                s3_cfg.get("enable_pairing_protection", True)
                if enable_pairing_protection is None
                else enable_pairing_protection
            ),
            "enable_prev_article_protection": bool(
                s3_cfg.get("enable_prev_article_protection", True)
                if enable_prev_article_protection is None
                else enable_prev_article_protection
            ),
        }

        # --- Query Adapter ---
        t0 = time.perf_counter()
        adapted = self.query_adapter.adapt(
            query,
            mode=mode,
            contract_type=contract_type,
            clause_type=clause_type,
            enable_adapter=flags["enable_query_adapter"],
        )
        latency_ms["query_adapter"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # --- Per-SubQuery Stage 0 -> Stage 1 -> Stage 2 ---
        merged: dict[str, MergedCandidate] = {}
        sub_query_traces: list[dict[str, Any]] = []
        total_graph_added: set[str] = set()
        total_closure_added: set[str] = set()

        t_s0_total = 0.0
        t_s1_total = 0.0
        t_s2_total = 0.0

        num_sqs = max(1, len(adapted.sub_queries))
        per_sq_seed_k = int(s1_cfg.get("seed_top_k", 12)) if num_sqs == 1 else max(6, int(s1_cfg.get("seed_top_k", 12)) - 2)
        per_sq_pool_cap = int(s2_cfg.get("max_candidate_pool", 35))

        for sq in adapted.sub_queries:
            # Stage 0: Router
            ts = time.perf_counter()
            if flags["enable_router"]:
                route = self.router.route(
                    sq.query_text,
                    extra_preferred_laws=sq.preferred_law_ids,
                    extra_preferred_chapters=sq.preferred_chapters,
                    explicit_contract_type=adapted.contract_type,
                )
            else:
                route = RouteResult()
            t_s0_total += (time.perf_counter() - ts) * 1000.0

            # Stage 1: Hybrid BM25 + Dense + RRF
            ts = time.perf_counter()
            seeds, q_vec = self.hybrid.search(
                sq.query_text,
                route=route,
                enable_bm25=flags["enable_bm25"],
                enable_dense=flags["enable_dense"],
                bm25_top_k=int(s1_cfg.get("bm25_top_k", 20)),
                dense_top_k=int(s1_cfg.get("dense_top_k", 20)),
                rrf_k=int(s1_cfg.get("rrf_k", 60)),
                w_bm25=float(s1_cfg.get("w_bm25", 1.0)),
                w_dense=float(s1_cfg.get("w_dense", 1.0)),
                seed_top_k=per_sq_seed_k,
            )
            t_s1_total += (time.perf_counter() - ts) * 1000.0

            # Stage 2: Bidirectional 1-Hop + 2-Hop Closure
            ts = time.perf_counter()
            if flags["enable_graph"]:
                dense_scorer = (
                    (lambda vids, _qv=q_vec: self.hybrid.dense_score_for_ids(_qv, vids))
                    if q_vec is not None
                    else None
                )
                graph_out = self.graph_expander.expand(
                    seeds,
                    record_by_vid=self.hybrid.record_by_vid,
                    route=route,
                    dense_scorer=dense_scorer,
                    reverse_seed_top_k=int(s2_cfg.get("reverse_seed_top_k", 5)),
                    reverse_cap_per_article=int(s2_cfg.get("reverse_cap_per_article", 5)),
                    reverse_preferred_law_bonus=float(s2_cfg.get("reverse_preferred_law_bonus", 0.08)),
                    reverse_general_interp_bonus=float(s2_cfg.get("reverse_general_interp_bonus", 0.03)),
                    enable_closure=flags["enable_graph_closure"],
                    max_candidate_pool=per_sq_pool_cap,
                )
                sq_pool = graph_out.candidates
                total_graph_added.update(graph_out.graph_added_ids)
                total_closure_added.update(graph_out.closure_added_ids)
                edge_logs = graph_out.edge_logs
            else:
                sq_pool = {c.version_id: c for c in seeds}
                edge_logs = []
            t_s2_total += (time.perf_counter() - ts) * 1000.0

            # Merge sub-query pool into global candidate pool
            for vid, hc in sq_pool.items():
                if vid not in merged:
                    merged[vid] = MergedCandidate(
                        version_id=vid,
                        rrf_score=hc.rrf_score,
                        bm25_score=hc.bm25_score,
                        dense_score=hc.dense_score,
                        is_anchor=hc.is_anchor,
                        sources=list(hc.sources),
                        matched_sub_queries=[sq.sub_query_id],
                    )
                else:
                    m = merged[vid]
                    # Multi-subquery hit: accumulate small consensus bonus while tracking best single-query RRF
                    m.rrf_score = max(m.rrf_score, hc.rrf_score) + min(m.rrf_score, hc.rrf_score) * 0.25
                    if hc.bm25_score is not None:
                        m.bm25_score = max(m.bm25_score or 0.0, hc.bm25_score)
                    if hc.dense_score is not None:
                        m.dense_score = max(m.dense_score or -1.0, hc.dense_score)
                    m.is_anchor = m.is_anchor or hc.is_anchor
                    for src_tag in hc.sources:
                        if src_tag not in m.sources:
                            m.sources.append(src_tag)
                    if sq.sub_query_id not in m.matched_sub_queries:
                        m.matched_sub_queries.append(sq.sub_query_id)

            sub_query_traces.append(
                {
                    "sub_query_id": sq.sub_query_id,
                    "query_text": sq.query_text,
                    "clause_type": sq.clause_type,
                    "route": route.to_dict(),
                    "seed_count": len(seeds),
                    "pool_after_graph": len(sq_pool),
                    "edge_logs": edge_logs,
                }
            )

        latency_ms["stage0_router"] = round(t_s0_total, 2)
        latency_ms["stage1_hybrid"] = round(t_s1_total, 2)
        latency_ms["stage2_graph"] = round(t_s2_total, 2)

        # Enforce global ceiling across merged multi-subquery pools before Rerank
        global_pool_cap = int(s2_cfg.get("max_candidate_pool", 35))
        if num_sqs > 1:
            global_pool_cap = min(50, global_pool_cap + (num_sqs - 1) * 5)
        if len(merged) > global_pool_cap:
            ordered_merged = sorted(
                merged.values(),
                key=lambda c: (1 if c.is_anchor else 0, len(c.matched_sub_queries), c.rrf_score, c.dense_score or 0.0),
                reverse=True,
            )[:global_pool_cap]
            merged = {c.version_id: c for c in ordered_merged}

        # --- Stage 3: Rerank + Bidirectional Parent-Child & prev_article Protection ---
        t3 = time.perf_counter()
        resolved_top_k = int(top_k if top_k is not None else s3_cfg.get("final_top_k", 8))
        articles, pairing_events = self.reranker.rerank_and_select(
            original_query=query,
            sub_queries=adapted.sub_queries,
            candidates=merged,
            record_by_vid=self.hybrid.record_by_vid,
            graph_expander=self.graph_expander if flags["enable_graph"] else None,
            enable_rerank=flags["enable_rerank"],
            final_top_k=resolved_top_k,
            enable_pairing_protection=flags["enable_pairing_protection"],
            pairing_anchor_top_k=int(s3_cfg.get("pairing_anchor_top_k", 3)),
            pairing_lookahead_rank=int(s3_cfg.get("pairing_lookahead_rank", 14)),
            enable_prev_article_protection=flags["enable_prev_article_protection"],
        )
        latency_ms["stage3_rerank"] = round((time.perf_counter() - t3) * 1000.0, 2)
        latency_ms["total"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)

        trace = RetrievalTrace(
            adapted_query=adapted,
            sub_query_traces=sub_query_traces,
            merged_candidate_count=len(merged),
            merged_candidate_ids=list(merged.keys()),
            graph_added_count=len(total_graph_added),
            graph_closure_added_count=len(total_closure_added),
            pairing_events=pairing_events,
            latency_ms=latency_ms,
            ablation_flags=flags,
        )
        return RetrievalResult(query=query, articles=articles, trace=trace)
