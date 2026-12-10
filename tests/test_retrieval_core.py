"""Unit and integration tests for the upgraded legal retrieval architecture."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.graph_expander import LegalGraphExpander
from src.retrieval.hybrid import HybridCandidate, HybridRetriever, compute_file_sha256, load_articles_from_sqlite
from src.retrieval.pipeline import LegalRetrievalPipeline
from src.retrieval.providers import (
    DashScopeEmbeddingProvider,
    DashScopeRerankProvider,
    LLMChatProvider,
    OpenAICompatibleEmbeddingProvider,
    RerankProvider,
    load_dotenv_if_present,
)
from src.retrieval.query_adapter import QueryAdapter
from src.retrieval.reranker import LegalReranker, MergedCandidate
from src.retrieval.router import QueryRouter, cn_to_int, parse_article_citations
from src.retrieval.schemas import RouteResult, SubQuery


DB_PATH = ROOT / "data" / "legal_sources_civil_code.sqlite"
CONFIG_PATH = ROOT / "config" / "retrieval_config.json"


class FixedScoreReranker(RerankProvider):
    """Deterministic reranker that assigns explicit scores by substring match for testing Stage 3."""

    def __init__(self, score_by_vid_marker: dict[str, float]) -> None:
        self.model_name = "test-fixed-reranker"
        self.score_map = score_by_vid_marker

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        scores: list[float] = []
        for doc in documents:
            sc = 0.05
            for marker, val in self.score_map.items():
                if marker in doc:
                    sc = max(sc, val)
            scores.append(sc)
        return scores


class StubChatProvider(LLMChatProvider):
    def __init__(self, payload: dict[str, Any] | None = None, should_fail: bool = False) -> None:
        self.model_name = "test-stub-llm"
        self.payload = payload or {}
        self.should_fail = should_fail

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.should_fail:
            raise RuntimeError("Simulated LLM outage")
        return self.payload


class TestLegalMetadataAndIndexEnrichment(unittest.TestCase):
    def test_load_articles_metadata_and_topics(self) -> None:
        records = load_articles_from_sqlite(DB_PATH)
        self.assertEqual(len(records), 1579)
        self.assertTrue(all(len(r.chapter_path) > 0 for r in records))

        by_vid = {r.version_id: r for r in records}
        ji2_17 = by_vid["construction-contract-interpretation-2026-2:17:v1"]
        self.assertEqual(ji2_17.hierarchy, "special_judicial_interp")
        self.assertEqual(ji2_17.hierarchy_rank, 4)
        self.assertEqual(ji2_17.base_effective_from, "2026-06-30")
        self.assertIn("2026-06-30", ji2_17.supersedes_note or "")
        self.assertIn("建设工程价款优先受偿权", " > ".join(ji2_17.chapter_path))
        self.assertIn("主题:", ji2_17.indexable_text)

        general_65 = by_vid["civil-code-contract-general-interpretation-2023:65:v1"]
        self.assertIn("违约金过高判断规则", general_65.topics)
        self.assertIn("主题:违约金过高判断规则", general_65.indexable_text)

        sec_17 = by_vid["civil-code-security-system-interpretation-2020:17:v1"]
        self.assertEqual(sec_17.hierarchy, "special_judicial_interp")
        self.assertEqual(sec_17.hierarchy_rank, 3)
        self.assertEqual(sec_17.contract_domain, "security")
        self.assertEqual(sec_17.short_title, "民法典担保制度解释")
        self.assertNotIn("三、关于担保物权", by_vid["civil-code-security-system-interpretation-2020:36:v1"].text)
        self.assertNotIn("（二）不动产抵押", by_vid["civil-code-security-system-interpretation-2020:45:v1"].text)
        self.assertNotIn("（三）动产与权利担保", by_vid["civil-code-security-system-interpretation-2020:52:v1"].text)
        self.assertEqual(
            by_vid["civil-code-security-system-interpretation-2020:46:v1"].chapter_path,
            ["三、关于担保物权", "（二）不动产抵押"],
        )


class TestQueryAdapter(unittest.TestCase):
    def test_short_qa_passthrough(self) -> None:
        adapter = QueryAdapter()
        res = adapter.adapt("买卖合同解除后还能主张违约金吗？")
        self.assertEqual(res.mode, "qa")
        self.assertEqual(res.adapter_backend, "passthrough")
        self.assertEqual(res.contract_type, "sale")
        self.assertEqual(len(res.sub_queries), 1)
        self.assertIn("sale-contract-interpretation-2020", res.sub_queries[0].preferred_law_ids)

    def test_long_multi_issue_contract_clause_decomposition(self) -> None:
        clause = (
            "第十二条 违约与免责：乙方于2026年5月1日前逾期完工或存在质量瑕疵的，"
            "须向甲方支付合同总价人民币500万元30%的惩罚性违约金，且甲方有权单方立即解除合同。"
            "同时，乙方自愿无条件放弃建设工程价款优先受偿权，且合同履行中无论发生任何原因造成人身损害"
            "或财产损失，甲方概不负责、不承担任何责任，一切后果由乙方承担。"
        )
        adapter = QueryAdapter(max_sub_queries=4)
        res = adapter.adapt(clause)
        self.assertEqual(res.mode, "contract_clause")
        self.assertEqual(res.adapter_backend, "heuristic")
        self.assertEqual(res.contract_type, "construction")
        self.assertNotIn("500万元", res.cleaned_text)
        self.assertNotIn("2026年5月1日", res.cleaned_text)
        self.assertGreaterEqual(len(res.sub_queries), 3)
        clause_types = set(res.detected_clause_types)
        self.assertIn("standard_clause_exemption", clause_types)
        self.assertIn("liquidated_damages", clause_types)
        self.assertIn("construction_priority_payment", clause_types)

    def test_llm_adapter_success_and_graceful_fallback(self) -> None:
        clause = (
            "甲方出租商铺给乙方，若乙方提前退租，定金不予退还，且乙方经甲方同意花费人民币80万元"
            "进行的全部装饰装修物无偿归甲方所有，甲方概不补偿。"
        )
        stub_ok = StubChatProvider(
            payload={
                "contract_type": "housing_rental",
                "sub_queries": [
                    {
                        "query_text": "房屋租赁合同解除后已附合装饰装修物的处理与补偿规则",
                        "clause_type": "lease_decoration_sublease",
                        "risk_focus": "附合装修物归属与残值赔偿",
                        "keywords": ["装饰装修物", "附合"],
                    },
                    {
                        "query_text": "房屋租赁合同定金罚则适用条件及单方违约解除定金处理",
                        "clause_type": "deposit_penalty",
                        "risk_focus": "定金上限及定金罚则",
                        "keywords": ["定金", "定金罚则"],
                    },
                ],
            }
        )
        res_llm = QueryAdapter(chat_provider=stub_ok, use_llm=True).adapt(clause)
        self.assertEqual(res_llm.adapter_backend, "llm")
        self.assertEqual(len(res_llm.sub_queries), 2)
        self.assertIn("housing-rental-contract-interpretation-2020", res_llm.sub_queries[0].preferred_law_ids)

        stub_fail = StubChatProvider(should_fail=True)
        res_fallback = QueryAdapter(chat_provider=stub_fail, use_llm=True).adapt(clause)
        self.assertEqual(res_fallback.adapter_backend, "heuristic")
        self.assertGreaterEqual(len(res_fallback.sub_queries), 2)


class TestStage0Router(unittest.TestCase):
    def test_cn_to_int(self) -> None:
        self.assertEqual(cn_to_int("五百八十五"), 585)
        self.assertEqual(cn_to_int("一千二百六十"), 1260)
        self.assertEqual(cn_to_int("一百零五"), 105)
        self.assertEqual(cn_to_int("十五"), 15)
        self.assertEqual(cn_to_int("65"), 65)

    def test_exact_citations_and_clause_false_positive_guard(self) -> None:
        router = QueryRouter(DB_PATH)
        r1 = router.route("民法典第五百八十五条与合同编通则解释第64、65条怎么衔接？")
        self.assertIn("civil-code-cn:585:v1", r1.anchor_ids)
        self.assertIn("civil-code-contract-general-interpretation-2023:64:v1", r1.anchor_ids)
        self.assertIn("civil-code-contract-general-interpretation-2023:65:v1", r1.anchor_ids)

        r2 = router.route("建工解释二第17条和买卖解释第20条规定了什么？")
        self.assertIn("construction-contract-interpretation-2026-2:17:v1", r2.anchor_ids)
        self.assertIn("sale-contract-interpretation-2020:20:v1", r2.anchor_ids)

        r3 = router.route("最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释第17条和担保制度解释第七条怎么适用？")
        self.assertIn("civil-code-security-system-interpretation-2020:17:v1", r3.anchor_ids)
        self.assertIn("civil-code-security-system-interpretation-2020:7:v1", r3.anchor_ids)
        self.assertNotIn("civil-code-cn:17:v1", r3.anchor_ids)
        self.assertNotIn("civil-code-cn:7:v1", r3.anchor_ids)

        # Contract's own "本合同第一条" must NOT trigger civil-code-cn:1:v1
        cits = parse_article_citations("本合同第一条约定甲方向乙方采购设备。")
        self.assertEqual(cits, [])


class TestStage2GraphExpanderAndClosure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_articles_from_sqlite(DB_PATH)
        cls.record_by_vid = {r.version_id: r for r in cls.records}
        cls.expander = LegalGraphExpander(DB_PATH)

    def test_reverse_hub_cap_on_article_807(self) -> None:
        # Article 807 has 13 reverse judicial interpretations; cap=4 must bound added nodes to 4
        seeds = [HybridCandidate(version_id="civil-code-cn:807:v1", rrf_score=0.05, is_anchor=True)]
        out = self.expander.expand(
            seeds,
            record_by_vid=self.record_by_vid,
            reverse_cap_per_article=4,
            enable_closure=False,
        )
        self.assertEqual(len(out.graph_added_ids), 4)

    def test_composite_diversity_on_article_585(self) -> None:
        # Article 585 has both sale-contract-interpretation and contract-general-interpretation children.
        # With sale preferred and cap=4, both laws must be represented!
        seeds = [HybridCandidate(version_id="civil-code-cn:585:v1", rrf_score=0.05, is_anchor=True)]
        route = RouteResult(
            anchor_ids=["civil-code-cn:585:v1"],
            preferred_law_ids=[
                "sale-contract-interpretation-2020",
                "civil-code-contract-general-interpretation-2023",
            ],
        )
        out = self.expander.expand(
            seeds,
            record_by_vid=self.record_by_vid,
            route=route,
            reverse_cap_per_article=4,
            enable_closure=False,
        )
        added_laws = {self.record_by_vid[vid].law_id for vid in out.graph_added_ids}
        self.assertIn("sale-contract-interpretation-2020", added_laws)
        self.assertIn("civil-code-contract-general-interpretation-2023", added_laws)

    def test_2hop_reference_closure_584_to_62_to_60_61(self) -> None:
        # Seed = civil-code-cn:584:v1 -> reverse 1-hop pulls in 通则解释:62:v1 ->
        # 2-hop explicit_ref closure must pull in 通则解释:60:v1 and 61:v1!
        seeds = [HybridCandidate(version_id="civil-code-cn:584:v1", rrf_score=0.05, is_anchor=True)]
        # Make 62 top-scored so it is guaranteed inside cap=2, while 60/61 are NOT selected by reverse 1-hop
        fake_dense = lambda vids: {
            v: (0.95 if v == "civil-code-contract-general-interpretation-2023:62:v1" else 0.1)
            for v in vids
        }
        out_with_closure = self.expander.expand(
            seeds,
            record_by_vid=self.record_by_vid,
            dense_scorer=fake_dense,
            reverse_cap_per_article=2,
            enable_closure=True,
        )
        self.assertIn("civil-code-contract-general-interpretation-2023:62:v1", out_with_closure.candidates)
        self.assertIn("civil-code-contract-general-interpretation-2023:60:v1", out_with_closure.candidates)
        self.assertIn("civil-code-contract-general-interpretation-2023:61:v1", out_with_closure.candidates)
        self.assertTrue(
            any("graph_closure:" in s for s in out_with_closure.candidates["civil-code-contract-general-interpretation-2023:60:v1"].sources)
        )

        # With enable_closure=False, 60 and 61 should NOT be pulled via closure
        out_no_closure = self.expander.expand(
            seeds,
            record_by_vid=self.record_by_vid,
            dense_scorer=fake_dense,
            reverse_cap_per_article=1,
            enable_closure=False,
        )
        self.assertEqual(len(out_no_closure.closure_added_ids), 0)
        self.assertNotIn("civil-code-contract-general-interpretation-2023:60:v1", out_no_closure.candidates)

    def test_prev_article_forward_1hop(self) -> None:
        seeds = [HybridCandidate(version_id="civil-code-cn:511:v1", rrf_score=0.05, is_anchor=True)]
        out = self.expander.expand(seeds, record_by_vid=self.record_by_vid)
        self.assertIn("civil-code-cn:510:v1", out.candidates)
        self.assertTrue(any("prev_article" in s for s in out.candidates["civil-code-cn:510:v1"].sources))


class TestStage3BidirectionalPairingProtection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_articles_from_sqlite(DB_PATH)
        cls.record_by_vid = {r.version_id: r for r in cls.records}
        cls.expander = LegalGraphExpander(DB_PATH)

    def _make_filler_pool(self, core_vids: list[str], extra_count: int = 10) -> dict[str, MergedCandidate]:
        pool: dict[str, MergedCandidate] = {}
        for vid in core_vids:
            pool[vid] = MergedCandidate(version_id=vid, rrf_score=0.02, matched_sub_queries=["sq_1"])
        added = 0
        for r in self.records:
            if r.version_id in pool or r.law_id != "civil-code-cn":
                continue
            if r.article_no_sort < 100 or r.article_no_sort > 130:
                continue
            pool[r.version_id] = MergedCandidate(version_id=r.version_id, rrf_score=0.01, matched_sub_queries=["sq_1"])
            added += 1
            if added >= extra_count:
                break
        return pool

    def test_parent_to_child_protection(self) -> None:
        # 民法典第585条 ranked #1; 通则解释第65条 ranked #9 (outside Top-6) -> must be promoted!
        parent_vid = "civil-code-cn:585:v1"
        child_vid = "civil-code-contract-general-interpretation-2023:65:v1"
        pool = self._make_filler_pool([parent_vid, child_vid], extra_count=8)

        # Give parent #1 (0.99), 6 fillers 0.70..0.50, child 0.30 (rank #8 > top_k=6)
        score_map = {
            "第585条": 0.99,
            "第65条": 0.30,
        }
        filler_vids = [v for v in pool if v not in {parent_vid, child_vid}]
        for idx, fv in enumerate(filler_vids):
            art_no = self.record_by_vid[fv].article_no
            score_map[f"第{art_no}条"] = 0.80 - idx * 0.05

        reranker = LegalReranker(FixedScoreReranker(score_map))
        results, events = reranker.rerank_and_select(
            original_query="违约金过高怎么调减",
            sub_queries=[SubQuery(sub_query_id="sq_1", query_text="违约金过高怎么调减")],
            candidates=pool,
            record_by_vid=self.record_by_vid,
            graph_expander=self.expander,
            final_top_k=6,
            enable_pairing_protection=True,
            pairing_anchor_top_k=3,
            pairing_lookahead_rank=12,
        )
        returned_vids = [a.version_id for a in results]
        self.assertIn(parent_vid, returned_vids)
        self.assertIn(child_vid, returned_vids)
        child_art = next(a for a in results if a.version_id == child_vid)
        self.assertTrue(child_art.pairing_protected)
        self.assertEqual(child_art.pairing_reason, f"parent_to_child:{parent_vid}")
        self.assertTrue(any(e["direction"] == "parent_to_child" for e in events))

    def test_child_to_parent_protection(self) -> None:
        # 通则解释第65条 ranked #1; 民法典第585条 ranked #8 (outside Top-6) -> must be promoted!
        parent_vid = "civil-code-cn:585:v1"
        child_vid = "civil-code-contract-general-interpretation-2023:65:v1"
        pool = self._make_filler_pool([parent_vid, child_vid], extra_count=8)

        score_map = {
            "第65条": 0.99,
            "第585条": 0.25,
        }
        filler_vids = [v for v in pool if v not in {parent_vid, child_vid}]
        for idx, fv in enumerate(filler_vids):
            art_no = self.record_by_vid[fv].article_no
            score_map[f"第{art_no}条"] = 0.80 - idx * 0.05

        reranker = LegalReranker(FixedScoreReranker(score_map))
        results, events = reranker.rerank_and_select(
            original_query="违约金超过损失30%怎么调减",
            sub_queries=[SubQuery(sub_query_id="sq_1", query_text="违约金超过损失30%怎么调减")],
            candidates=pool,
            record_by_vid=self.record_by_vid,
            graph_expander=self.expander,
            final_top_k=6,
            enable_pairing_protection=True,
            pairing_anchor_top_k=3,
            pairing_lookahead_rank=12,
        )
        returned_vids = [a.version_id for a in results]
        self.assertIn(child_vid, returned_vids)
        self.assertIn(parent_vid, returned_vids)
        parent_art = next(a for a in results if a.version_id == parent_vid)
        self.assertTrue(parent_art.pairing_protected)
        self.assertEqual(parent_art.pairing_reason, f"child_to_parent:{child_vid}")
        self.assertTrue(any(e["direction"] == "child_to_parent" for e in events))

    def test_prev_article_protection(self) -> None:
        art_511 = "civil-code-cn:511:v1"
        art_510 = "civil-code-cn:510:v1"
        pool = self._make_filler_pool([art_511, art_510], extra_count=8)

        score_map = {"第511条": 0.99, "第510条": 0.20}
        filler_vids = [v for v in pool if v not in {art_511, art_510}]
        for idx, fv in enumerate(filler_vids):
            art_no = self.record_by_vid[fv].article_no
            score_map[f"第{art_no}条"] = 0.80 - idx * 0.05

        reranker = LegalReranker(FixedScoreReranker(score_map))
        results, events = reranker.rerank_and_select(
            original_query="民法典第511条适用前提",
            sub_queries=[SubQuery(sub_query_id="sq_1", query_text="民法典第511条适用前提")],
            candidates=pool,
            record_by_vid=self.record_by_vid,
            graph_expander=self.expander,
            final_top_k=6,
            enable_pairing_protection=False,
            enable_prev_article_protection=True,
        )
        returned_vids = [a.version_id for a in results]
        self.assertIn(art_511, returned_vids)
        self.assertIn(art_510, returned_vids)
        self.assertTrue(any(e["direction"] == "prev_article" for e in events))


class TestEndToEndPipelineOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sha_before = compute_file_sha256(DB_PATH)
        cls.pipeline = LegalRetrievalPipeline.from_config(CONFIG_PATH, offline_mode=True)

    def test_qa_retrieval_and_metadata(self) -> None:
        res = self.pipeline.retrieve("民法典第585条违约金过高的认定标准是什么？", top_k=8)
        self.assertEqual(res.trace.adapted_query.mode, "qa")
        vids = [a.version_id for a in res.articles]
        self.assertIn("civil-code-cn:585:v1", vids)
        self.assertTrue(
            any(a.law_id == "civil-code-contract-general-interpretation-2023" for a in res.articles),
            f"Expected contract general interpretation in results, got {vids}",
        )
        # Verify rich metadata & related_articles populated
        art_585 = next(a for a in res.articles if a.version_id == "civil-code-cn:585:v1")
        self.assertEqual(art_585.hierarchy, "statute")
        self.assertEqual(art_585.base_effective_from, "2021-01-01")
        self.assertTrue(len(art_585.related_articles) > 0)

    def test_contract_clause_retrieval_end_to_end(self) -> None:
        clause = (
            "本建设工程施工合同约定：承包人自愿放弃建设工程价款优先受偿权；"
            "工程款以发包人单方委托审计机关出具的审计结论为准；"
            "若发包人未经竣工验收擅自使用工程后发现质量问题，承包人须承担全部无条件返工责任并支付30%违约金。"
        )
        res = self.pipeline.retrieve_for_clause(clause, contract_type="construction", top_k=8)
        self.assertEqual(res.trace.adapted_query.mode, "contract_clause")
        self.assertGreaterEqual(len(res.trace.adapted_query.sub_queries), 2)
        self.assertEqual(len(res.articles), 8)
        # Must retrieve construction interpretations (including 2026-2 or 2020-1)
        laws_hit = {a.law_id for a in res.articles}
        self.assertTrue(
            "construction-contract-interpretation-2020-1" in laws_hit
            or "construction-contract-interpretation-2026-2" in laws_hit,
            f"Expected construction interpretations, got {laws_hit}",
        )
        # Every decomposed sub-query must have at least 1 matched article in final Top-8
        sq_ids = {sq.sub_query_id for sq in res.trace.adapted_query.sub_queries}
        covered_sqs = {sq_id for a in res.articles for sq_id in a.matched_sub_queries}
        self.assertTrue(sq_ids.issubset(covered_sqs), f"Missing sub-query coverage: {sq_ids - covered_sqs}")

    def test_database_readonly_integrity(self) -> None:
        sha_after = compute_file_sha256(DB_PATH)
        self.assertEqual(self.sha_before, sha_after)


class TestDashScopeProvidersAndDotenv(unittest.TestCase):
    def test_dashscope_native_qwen37_embedding_payload_and_parsing(self) -> None:
        emb = DashScopeEmbeddingProvider(
            model="qwen3.7-text-embedding",
            api_key="dummy-key",
            batch_size=20,
            dimensions=1024,
            query_instruction="Retrieve relevant PRC Civil Code articles.",
        )
        doc_payload = emb._build_payload(["条文一", "条文二"], text_type="document")
        self.assertEqual(doc_payload["model"], "qwen3.7-text-embedding")
        self.assertEqual(doc_payload["input"]["texts"], ["条文一", "条文二"])
        self.assertEqual(doc_payload["parameters"]["text_type"], "document")
        self.assertEqual(doc_payload["parameters"]["dimension"], 1024)
        self.assertNotIn("instruct", doc_payload["parameters"])

        q_payload = emb._build_payload(["违约金过高怎么调"], text_type="query")
        self.assertEqual(q_payload["parameters"]["text_type"], "query")
        self.assertEqual(q_payload["parameters"]["instruct"], "Retrieve relevant PRC Civil Code articles.")

        mock_resp = {
            "output": {
                "embeddings": [
                    {"text_index": 1, "embedding": [0.0, 3.0, 4.0]},
                    {"text_index": 0, "embedding": [3.0, 4.0, 0.0]},
                ]
            }
        }
        vecs = emb._parse_embeddings(mock_resp)
        self.assertAlmostEqual(vecs[0][0], 0.6, places=5)
        self.assertAlmostEqual(vecs[1][2], 0.8, places=5)

    def test_dashscope_embedding_payload_dimensions(self) -> None:
        emb = OpenAICompatibleEmbeddingProvider(
            model="text-embedding-v4",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="dummy-key",
            batch_size=10,
            dimensions=1024,
        )
        payload = emb._build_payload(["条文一", "条文二"])
        self.assertEqual(payload["model"], "text-embedding-v4")
        self.assertEqual(payload["dimensions"], 1024)
        self.assertEqual(len(payload["input"]), 2)
        self.assertEqual(emb.batch_size, 10)

    def test_dashscope_rerank_payload_and_response_parsing(self) -> None:
        rr = DashScopeRerankProvider(
            model="qwen3-rerank",
            api_key="dummy-key",
            instruct="Rank legal articles by relevance.",
        )
        payload = rr._build_payload("违约金调整", ["doc0", "doc1"])
        self.assertEqual(payload["model"], "qwen3-rerank")
        self.assertEqual(payload["input"]["query"], "违约金调整")
        self.assertEqual(payload["parameters"]["top_n"], 2)
        self.assertEqual(payload["parameters"]["return_documents"], False)
        self.assertIn("instruct", payload["parameters"])

        # gte-rerank-v2 should NOT send instruct parameter
        rr_gte = DashScopeRerankProvider(
            model="gte-rerank-v2",
            api_key="dummy-key",
            instruct="ignored for gte",
        )
        self.assertNotIn("instruct", rr_gte._build_payload("q", ["d"])["parameters"])

        # Response parsing out-of-order indexes
        mock_resp = {
            "output": {
                "results": [
                    {"index": 1, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.23},
                ]
            }
        }
        scores = rr._parse_scores(mock_resp, 2)
        self.assertEqual(scores, [0.23, 0.91])

    def test_dotenv_loader_does_not_override_existing_env(self) -> None:
        import os
        import tempfile

        test_key = "_TEST_CONTRACT_QA_ENV_VAR"
        os.environ.pop(test_key, None)
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text(f'# comment\n{test_key}="sk-from-dotenv"\n', encoding="utf-8")
            load_dotenv_if_present(env_file)
            self.assertEqual(os.environ.get(test_key), "sk-from-dotenv")

            # Existing env var must NOT be overwritten
            os.environ[test_key] = "sk-from-os"
            load_dotenv_if_present(env_file)
            self.assertEqual(os.environ.get(test_key), "sk-from-os")
        os.environ.pop(test_key, None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
