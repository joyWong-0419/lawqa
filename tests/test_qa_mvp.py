"""Offline tests for the Legal QA MVP (context builder + verifier + offline CLI wiring). No network."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qa import (  # noqa: E402
    CitedBasis,
    GeneratedAnswer,
    build_evidence_context,
    extract_citations,
    extract_quantities,
    verify_answer,
)
from src.retrieval.hybrid import load_articles_from_sqlite  # noqa: E402
from src.retrieval.schemas import RelatedArticleRef, RetrievedArticle  # noqa: E402


DB_PATH = ROOT / "data" / "legal_sources_civil_code.sqlite"
_RECORDS = {r.version_id: r for r in load_articles_from_sqlite(DB_PATH)}

VID_807 = "civil-code-cn:807:v1"
VID_J1_40 = "construction-contract-interpretation-2020-1:40:v1"
VID_J1_41 = "construction-contract-interpretation-2020-1:41:v1"
VID_J2_17 = "construction-contract-interpretation-2026-2:17:v1"


def _art(vid: str, score: float = 0.5, related=None) -> RetrievedArticle:
    return RetrievedArticle.from_record(_RECORDS[vid], final_score=score, related_articles=related or [])


def _ctx():
    # input deliberately shuffled; expected order: 807 | J2-17 | J1-40 | J1-41
    return build_evidence_context([_art(VID_J1_41), _art(VID_J2_17), _art(VID_807), _art(VID_J1_40)])


def _quote(ctx, vid: str, sentence_idx: int = 0) -> str:
    text = ctx.card_by_vid[vid].text.strip()
    body = text.split(" ", 1)[1] if " " in text else text
    return body.split("。")[sentence_idx].strip()


def _answer(**kw) -> GeneratedAnswer:
    base = dict(is_out_of_scope=False, conclusion="", analysis="", risk_tips=[], citations=[])
    base.update(kw)
    return GeneratedAnswer(**base)


class TestContextBuilder(unittest.TestCase):
    def test_ordering_conflict_and_no_unretrieved_leak(self) -> None:
        unretrieved = RelatedArticleRef(
            version_id="civil-code-cn:585:v1", law_id="civil-code-cn", short_title="民法典",
            article_no="585", ref_type="explicit_ref", direction="outgoing", ref_text="第585条", in_final_results=False,
        )
        retrieved = RelatedArticleRef(
            version_id=VID_J2_17, law_id="construction-contract-interpretation-2026-2",
            short_title="建设工程施工合同司法解释（二）", article_no="17", ref_type="judicial_interp",
            direction="incoming", ref_text="第807条", in_final_results=True,
        )
        ctx = build_evidence_context([
            _art(VID_J1_41), _art(VID_J2_17), _art(VID_807, related=[unretrieved, retrieved]), _art(VID_J1_40),
        ])
        order = [c.version_id for c in ctx.cards]
        self.assertEqual(order, [VID_807, VID_J2_17, VID_J1_40, VID_J1_41])
        self.assertEqual([c.evidence_id for c in ctx.cards], ["E1", "E2", "E3", "E4"])
        self.assertTrue(ctx.has_construction_conflict_pair)
        self.assertIn("新旧司法解释适用优先级警示", ctx.formatted_text)
        self.assertNotIn("第585条", ctx.formatted_text)
        self.assertIn("本批内关联脉络：<- [E2]", ctx.formatted_text)


class TestParsers(unittest.TestCase):
    def test_extract_citations_aliases_ranges_lists(self) -> None:
        cites = extract_citations("依据《建工解释（二）》第十七条、第23条及《民法典》第584条至第586条，另见《劳动合同法》第47条")
        keys = {(c["law_id"], c["article_no"]) for c in cites}
        self.assertIn(("construction-contract-interpretation-2026-2", "17"), keys)
        self.assertIn(("construction-contract-interpretation-2026-2", "23"), keys)
        for n in ("584", "585", "586"):
            self.assertIn(("civil-code-cn", n), keys)
        self.assertIn((None, "47"), keys)

    def test_extract_quantities(self) -> None:
        self.assertEqual(extract_quantities("最长不得超过十八个月"), {"18_个月"})
        self.assertEqual(extract_quantities("超过百分之三十或30%"), {"30_pct"})
        self.assertEqual(extract_quantities("自2026年6月30日起施行"), set())


class TestVerifier(unittest.TestCase):
    def test_passes_accurate_answer(self) -> None:
        ctx = _ctx()
        ans = _answer(
            conclusion="根据《民法典》第807条和《建设工程施工合同司法解释（一）》第41条，优先受偿权行使期限最长不得超过18个月。"
                       "发包人已付80%货款的，不影响承包人行使该权利。",
            analysis="《建设工程施工合同司法解释（二）》自2026年6月30日起施行。",
            citations=[
                CitedBasis("E4", "《建设工程施工合同司法解释（一）》第41条",
                           "承包人应当在合理期限内行使建设工程价款优先受偿权，但最长不得超过十八个月", ""),
                CitedBasis("E2", "《建设工程施工合同司法解释（二）》第17条",
                           "承包人就发包人原因造成的停工、窝工等损失主张享有建设工程价款优先受偿权的，人民法院不予支持", ""),
            ],
        )
        rep = verify_answer(ans, ctx, query="发包人已付80%货款，优先受偿权多久？", db_path=DB_PATH)
        self.assertTrue(rep.passed, rep.errors)
        self.assertEqual(rep.errors, [])

    def test_catches_quote_misalignment(self) -> None:
        ctx = _ctx()
        ans = _answer(citations=[CitedBasis(
            "E3", "《建设工程施工合同司法解释（一）》第40条",
            "承包人就发包人原因造成的停工、窝工等损失主张享有建设工程价款优先受偿权的，人民法院不予支持", "")])
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        self.assertFalse(rep.passed)
        item = rep.citation_checks[0]
        self.assertEqual(item.status, "QUOTE_MISALIGNED")
        self.assertIn("E2", item.message)
        self.assertIn("第17条", item.message)

    def test_catches_citation_id_mismatch_and_invalid_id(self) -> None:
        ctx = _ctx()
        ans = _answer(citations=[
            CitedBasis("E1", "《民法典》第585条", _quote(ctx, VID_807), ""),
            CitedBasis("E9", "《民法典》第807条", _quote(ctx, VID_807), ""),
        ])
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        self.assertEqual([c.status for c in rep.citation_checks], ["CITATION_MISMATCH", "INVALID_EVIDENCE_ID"])
        self.assertFalse(rep.passed)

    def test_catches_fabricated_quote(self) -> None:
        ctx = _ctx()
        ans = _answer(citations=[CitedBasis("E1", "《民法典》第807条", "发包人应当在三十日内无条件支付全部工程价款并承担双倍赔偿", "")])
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        self.assertEqual(rep.citation_checks[0].status, "QUOTE_NOT_VERBATIM")

    def test_catches_inline_hallucinations_and_number_misalignment(self) -> None:
        ctx = _ctx()
        ans = _answer(
            conclusion="依据《劳动合同法》第47条应支付补偿。"
                       "依据《建设工程施工合同司法解释（二）》第99条另有规定。"
                       "依据《民法典》第585条可调整违约金。"
                       "根据《民法典》第807条，优先受偿权行使期限最长不得超过十八个月。",
            citations=[CitedBasis("E1", "《民法典》第807条", _quote(ctx, VID_807), "")],
        )
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        statuses = {c.status for c in rep.inline_checks}
        self.assertTrue({"OUT_OF_SCOPE_LAW", "NONEXISTENT_ARTICLE", "UNRETRIEVED_ARTICLE", "NUMBER_MISALIGNMENT"} <= statuses,
                        statuses)
        num = [c for c in rep.inline_checks if c.status == "NUMBER_MISALIGNMENT"][0]
        self.assertIn("E4", num.message)
        self.assertFalse(rep.passed)

    def test_out_of_scope_refusal_passes_without_citations(self) -> None:
        ctx = _ctx()
        ans = _answer(is_out_of_scope=True, out_of_scope_reason="劳动法不在库内", conclusion="超出法规库覆盖范围，无法回答。")
        self.assertTrue(verify_answer(ans, ctx, db_path=DB_PATH).passed)

    def test_normal_answer_without_citations_fails(self) -> None:
        self.assertFalse(verify_answer(_answer(conclusion="随便说说"), _ctx(), db_path=DB_PATH).passed)


class TestOpenAISDKWiring(unittest.TestCase):
    def test_sdk_thinking_and_non_thinking_kwargs(self) -> None:
        import json as _json
        from types import SimpleNamespace
        from src.qa.generator import DeepSeekQAGenerator

        ctx = _ctx()
        captured_kwargs: list[dict] = []

        class FakeCompletions:
            def create(self, **kwargs):
                captured_kwargs.append(kwargs)
                payload = {
                    "is_out_of_scope": False,
                    "out_of_scope_reason": "",
                    "conclusion": "结论",
                    "citations": [
                        {
                            "evidence_id": "E1",
                            "citation": "《民法典》第807条",
                            "verbatim_quote": _quote(ctx, VID_807),
                            "application": "适用",
                        }
                    ],
                    "analysis": "分析",
                    "risk_tips": [],
                }
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=_json.dumps(payload, ensure_ascii=False),
                                reasoning_content="先核对E1原文...",
                            )
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=100,
                        completion_tokens=80,
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=50),
                    ),
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

        gen_thinking = DeepSeekQAGenerator(api_key="sk-test")
        gen_thinking._client = fake_client  # type: ignore[assignment]
        ans = gen_thinking.generate("测试问题", ctx)
        self.assertEqual(captured_kwargs[0]["model"], "deepseek-flash")
        self.assertEqual(captured_kwargs[0]["stream"], False)
        self.assertEqual(captured_kwargs[0]["reasoning_effort"], "high")
        self.assertEqual(captured_kwargs[0]["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertEqual(captured_kwargs[0]["response_format"], {"type": "json_object"})
        self.assertNotIn("temperature", captured_kwargs[0])
        self.assertEqual(ans.reasoning_content, "先核对E1原文...")
        self.assertEqual(ans.reasoning_tokens, 50)

        gen_fast = DeepSeekQAGenerator(api_key="sk-test", thinking=False)
        gen_fast._client = fake_client  # type: ignore[assignment]
        gen_fast.generate("测试问题", ctx)
        self.assertEqual(captured_kwargs[1]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(captured_kwargs[1]["temperature"], 0.1)


class TestOfflineCli(unittest.TestCase):
    def test_offline_cli_smoke(self) -> None:
        spec = importlib.util.spec_from_file_location("qa_mvp_cli", ROOT / "scripts" / "qa_mvp_cli.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        from src.qa import OfflineDemoGenerator
        from src.qa.generator import DeepSeekQAGenerator
        from src.retrieval.pipeline import LegalRetrievalPipeline

        pipeline = LegalRetrievalPipeline.from_config(mod.DEFAULT_CONFIG, offline_mode=True)
        gen = DeepSeekQAGenerator(completion_fn=OfflineDemoGenerator())
        out = mod.run_qa(pipeline, gen, "民法典第585条违约金过高的认定标准是什么？", top_k=8, db_path=DB_PATH)
        self.assertGreaterEqual(len(out["context"].cards), 1)
        self.assertTrue(out["report"].passed, out["report"].errors)
        self.assertIn("[OFFLINE-DEMO]", out["answer"].conclusion)


if __name__ == "__main__":
    unittest.main()
