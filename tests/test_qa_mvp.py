"""Offline tests for the Legal QA MVP (context builder + verifier + offline CLI wiring). No network."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qa import (  # noqa: E402
    CitedBasis,
    EvidencePool,
    GeneratedAnswer,
    LegalToolExecutor,
    build_evidence_context,
    extract_citations,
    verify_answer,
)
from src.retrieval.hybrid import load_articles_from_sqlite  # noqa: E402
from src.retrieval.schemas import RelatedArticleRef, RetrievedArticle  # noqa: E402


DB_PATH = ROOT / "data" / "legal_sources_civil_code.sqlite"
_RECORDS = {r.version_id: r for r in load_articles_from_sqlite(DB_PATH)}

VID_807 = "civil-code-cn:807:v1"
VID_586 = "civil-code-cn:586:v1"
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


class TestVerifier(unittest.TestCase):
    def test_passes_accurate_answer(self) -> None:
        ctx = _ctx()
        ans = _answer(
            conclusion="根据《民法典》第807条和《建设工程施工合同司法解释（一）》第41条，优先受偿权行使期限最长不得超过18个月。"
                       "发包人已付80%货款的，不影响承包人行使该权利。",
            analysis="《建设工程施工合同司法解释（二）》自2026年6月30日起施行。",
            citations=[
                CitedBasis("E4", "《建设工程施工合同司法解释（一）》第41条",
                           "承包人应当在合理期限内行使建设工程价款优先受偿权，但最长不得超过十八个月"),
                CitedBasis("E2", "《建设工程施工合同司法解释（二）》第17条",
                           "承包人就发包人原因造成的停工、窝工等损失主张享有建设工程价款优先受偿权的，人民法院不予支持"),
            ],
        )
        rep = verify_answer(ans, ctx, query="发包人已付80%货款，优先受偿权多久？", db_path=DB_PATH)
        self.assertTrue(rep.passed, rep.errors)
        self.assertEqual(rep.errors, [])

    def test_catches_quote_misalignment(self) -> None:
        ctx = _ctx()
        ans = _answer(citations=[CitedBasis(
            "E3", "《建设工程施工合同司法解释（一）》第40条",
            "承包人就发包人原因造成的停工、窝工等损失主张享有建设工程价款优先受偿权的，人民法院不予支持")])
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        self.assertFalse(rep.passed)
        item = rep.citation_checks[0]
        self.assertEqual(item.status, "QUOTE_MISALIGNED")
        self.assertIn("E2", item.message)
        self.assertIn("第17条", item.message)

    def test_catches_citation_id_mismatch_and_invalid_id(self) -> None:
        ctx = _ctx()
        ans = _answer(citations=[
            CitedBasis("E1", "《民法典》第585条", _quote(ctx, VID_807)),
            CitedBasis("E9", "《民法典》第807条", _quote(ctx, VID_807)),
        ])
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        self.assertEqual([c.status for c in rep.citation_checks], ["CITATION_MISMATCH", "INVALID_EVIDENCE_ID"])
        self.assertFalse(rep.passed)

    def test_catches_fabricated_quote(self) -> None:
        ctx = _ctx()
        ans = _answer(citations=[CitedBasis("E1", "《民法典》第807条", "发包人应当在三十日内无条件支付全部工程价款并承担双倍赔偿")])
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        self.assertEqual(rep.citation_checks[0].status, "QUOTE_NOT_VERBATIM")

    def test_catches_inline_hallucinations(self) -> None:
        ctx = _ctx()
        ans = _answer(
            conclusion="依据《劳动合同法》第47条应支付补偿。"
                       "依据《建设工程施工合同司法解释（二）》第99条另有规定。"
                       "依据《民法典》第585条可调整违约金。"
                       "根据《民法典》第807条，优先受偿权行使期限最长不得超过十八个月。",
            citations=[CitedBasis("E1", "《民法典》第807条", _quote(ctx, VID_807))],
        )
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        statuses = {c.status for c in rep.inline_checks}
        self.assertTrue({"OUT_OF_SCOPE_LAW", "NONEXISTENT_ARTICLE", "UNRETRIEVED_ARTICLE"} <= statuses, statuses)
        self.assertFalse(rep.passed)

    def test_allows_composite_reasoning_numbers_with_valid_citation(self) -> None:
        ctx = _ctx()
        ans = _answer(
            analysis="宜将条款拆分为20%定金＋10%预付款，以便在损失不能覆盖时依《民法典》第807条另行索赔。",
            citations=[CitedBasis("E1", "《民法典》第807条", _quote(ctx, VID_807))],
        )
        rep = verify_answer(ans, ctx, query="约定定金30%有效吗", db_path=DB_PATH)
        self.assertTrue(rep.passed, rep.errors)

    def test_out_of_scope_refusal_passes_without_citations(self) -> None:
        ctx = _ctx()
        ans = _answer(is_out_of_scope=True, out_of_scope_reason="劳动法不在库内", conclusion="超出法规库覆盖范围，无法回答。")
        self.assertTrue(verify_answer(ans, ctx, db_path=DB_PATH).passed)

    def test_normal_answer_without_citations_fails(self) -> None:
        self.assertFalse(verify_answer(_answer(conclusion="随便说说"), _ctx(), db_path=DB_PATH).passed)



class TestEvidencePool(unittest.TestCase):
    def test_append_only_numbering_and_reuse(self) -> None:
        pool = EvidencePool()
        new1, reused1 = pool.add_articles([_art(VID_J2_17), _art(VID_807)])
        self.assertEqual([(c.evidence_id, c.version_id) for c in new1], [("E1", VID_807), ("E2", VID_J2_17)])
        self.assertEqual(reused1, [])
        text1 = pool.format_tool_output(new1, reused1)
        self.assertNotIn("新旧司法解释适用优先级警示", text1)

        new2, reused2 = pool.add_articles([_art(VID_807), _art(VID_J1_40), _art(VID_J1_40)])
        self.assertEqual([c.evidence_id for c in new2], ["E3"])
        self.assertEqual([c.evidence_id for c in reused2], ["E1"])
        self.assertEqual(pool.card_by_vid[VID_807].evidence_id, "E1")  # never renumbered
        self.assertEqual(pool.card_by_vid[VID_J2_17].evidence_id, "E2")
        self.assertTrue(pool.has_construction_conflict_pair)
        text2 = pool.format_tool_output(new2, reused2)
        self.assertIn("新旧司法解释适用优先级警示", text2)
        self.assertIn("已查证复用提示", text2)

        new3, reused3 = pool.add_articles([_art(VID_J1_41)])
        self.assertNotIn("新旧司法解释适用优先级警示", pool.format_tool_output(new3, reused3))  # banner only once

        ctx = pool.to_built_context()
        self.assertEqual([c.evidence_id for c in ctx.cards], ["E1", "E2", "E3", "E4"])
        self.assertIn("E3", ctx.card_by_id)


_PIPELINE = None


def _pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        from src.retrieval.pipeline import LegalRetrievalPipeline

        _PIPELINE = LegalRetrievalPipeline.from_config(ROOT / "config" / "retrieval_config.json", offline_mode=True)
    return _PIPELINE


class TestLegalToolExecutor(unittest.TestCase):
    def test_get_article_alias_and_chinese_numerals(self) -> None:
        ex = LegalToolExecutor(_pipeline())
        text, rec = ex.execute(
            "get_article", {"law_name": "民法典", "article_no": "第五百八十五条", "include_related": False}
        )
        self.assertIn("《民法典》第585条", text)
        self.assertEqual(rec.new_evidence_ids, ["E1"])

        text2, rec2 = ex.execute("get_article", {"law_name": "建工解释二", "article_no": "17", "include_related": False})
        self.assertIn("第17条", text2)
        self.assertEqual(len(rec2.new_evidence_ids), 1)

    def test_get_article_boundaries(self) -> None:
        ex = LegalToolExecutor(_pipeline())
        text, rec = ex.execute("get_article", {"law_name": "劳动合同法", "article_no": "47"})
        self.assertEqual(rec.note, "未收录法规")
        self.assertIn("未收录", text)
        self.assertEqual(ex.pool.cards, [])

        text2, rec2 = ex.execute("get_article", {"law_name": "民法典", "article_no": "9999"})
        self.assertEqual(rec2.note, "条号不存在")
        self.assertEqual(ex.pool.cards, [])

        _, rec3 = ex.execute("get_article", "not json at all")  # bad arguments must not crash
        self.assertTrue(rec3.note)

    def test_search_laws_populates_pool(self) -> None:
        ex = LegalToolExecutor(_pipeline())
        text, rec = ex.execute("search_laws", {"query": "定金 百分之二十 超过部分", "top_k": 4})
        self.assertGreaterEqual(len(ex.pool.cards), 1)
        self.assertEqual(rec.new_evidence_ids[0], "E1")
        self.assertIn("[E1]", text)


def _fake_response(content="", reasoning="", tool_calls=None, usage=(100, 80, 50)):
    msg = SimpleNamespace(content=content, reasoning_content=reasoning, tool_calls=tool_calls)
    u = SimpleNamespace(
        prompt_tokens=usage[0],
        completion_tokens=usage[1],
        completion_tokens_details=SimpleNamespace(reasoning_tokens=usage[2]),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=u)


def _fake_tool_call(call_id: str, name: str, args: dict):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)))


def _install_fake_client(gen, responses: list, captured: list):
    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(copy.deepcopy(kwargs))  # messages list keeps growing, so snapshot it
            return responses.pop(0)

    gen._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))


def _answer_payload(quote: str, **kw) -> str:
    payload = {
        "is_out_of_scope": False,
        "out_of_scope_reason": "",
        "conclusion": "结论",
        "citations": [{"evidence_id": "E1", "citation": "《民法典》第807条", "verbatim_quote": quote}],
        "analysis": "分析",
        "risk_tips": [],
    }
    payload.update(kw)
    return json.dumps(payload, ensure_ascii=False)


class TestAgenticGeneratorWiring(unittest.TestCase):
    def test_thinking_tool_loop_keeps_reasoning_and_aggregates(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        captured: list = []
        responses = [
            _fake_response(
                reasoning="需要核实第807条原文",
                tool_calls=[_fake_tool_call("call_1", "get_article",
                                            {"law_name": "民法典", "article_no": "807", "include_related": False})],
            ),
            _fake_response(content=_answer_payload(quote), reasoning="核对完毕"),
        ]
        gen = DeepSeekQAGenerator(api_key="sk-test")
        _install_fake_client(gen, responses, captured)
        ex = LegalToolExecutor(_pipeline())
        ans = gen.generate("承包人优先受偿权怎么行使？", tool_executor=ex, db_path=DB_PATH)

        first = captured[0]
        self.assertEqual(first["model"], "deepseek-flash")
        self.assertIn("tools", first)
        self.assertNotIn("response_format", first)
        self.assertNotIn("tool_choice", first)
        self.assertEqual(first["stream"], False)
        self.assertEqual(first["reasoning_effort"], "high")
        self.assertEqual(first["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertNotIn("temperature", first)
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user"])

        second_msgs = captured[1]["messages"]
        self.assertEqual([m["role"] for m in second_msgs], ["system", "user", "assistant", "tool"])
        self.assertEqual(second_msgs[2]["reasoning_content"], "需要核实第807条原文")
        self.assertEqual(second_msgs[2]["tool_calls"][0]["function"]["name"], "get_article")
        self.assertEqual(second_msgs[3]["tool_call_id"], "call_1")
        self.assertIn("[E1] 《民法典》第807条", second_msgs[3]["content"])

        self.assertEqual(ans.conclusion, "结论")
        self.assertEqual(ans.prompt_tokens, 200)
        self.assertEqual(ans.completion_tokens, 160)
        self.assertEqual(ans.reasoning_tokens, 100)
        self.assertIn("需要核实第807条原文", ans.reasoning_content)
        self.assertEqual(len(ans.tool_calls_trace), 1)
        self.assertEqual(ans.verify_retry_count, 0)
        self.assertEqual(gen.last_messages[-1]["role"], "assistant")
        rep = verify_answer(ans, ex.pool.to_built_context(), db_path=DB_PATH)
        self.assertTrue(rep.passed, rep.errors)

    def test_non_thinking_kwargs(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        captured: list = []
        refusal = json.dumps(
            {"is_out_of_scope": True, "out_of_scope_reason": "劳动法不在库内", "conclusion": "超出范围",
             "citations": [], "analysis": "", "risk_tips": []}, ensure_ascii=False)
        gen = DeepSeekQAGenerator(api_key="sk-test", thinking=False, max_verify_retries=0)
        _install_fake_client(gen, [_fake_response(content=refusal)], captured)
        ans = gen.generate("劳动合同解除补偿怎么算？", tool_executor=LegalToolExecutor(_pipeline()), db_path=DB_PATH)
        self.assertEqual(captured[0]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(captured[0]["temperature"], 0.1)
        self.assertNotIn("reasoning_effort", captured[0])
        self.assertTrue(ans.is_out_of_scope)
        self.assertEqual(ans.tool_calls_trace, [])

    def test_tool_budget_exhausted_falls_back_to_forced_json(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        captured: list = []
        call = lambda i: _fake_response(  # noqa: E731
            tool_calls=[_fake_tool_call(f"c{i}", "get_article",
                                        {"law_name": "民法典", "article_no": "807", "include_related": False})])
        responses = [call(1), call(2), _fake_response(content=_answer_payload(quote))]
        gen = DeepSeekQAGenerator(api_key="sk-test", max_tool_rounds=2, max_verify_retries=0)
        _install_fake_client(gen, responses, captured)
        ans = gen.generate("问题", tool_executor=LegalToolExecutor(_pipeline()), db_path=DB_PATH)
        last = captured[2]
        self.assertNotIn("tools", last)
        self.assertEqual(last["response_format"], {"type": "json_object"})
        self.assertEqual(ans.conclusion, "结论")

    def test_verifier_failure_triggers_one_self_correction(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        captured: list = []
        responses = [
            # turn 1: model cites from memory without any tool call -> verifier must reject
            _fake_response(content=_answer_payload(quote, conclusion="根据《民法典》第807条可以优先受偿。")),
            # turn 2 (after repair prompt): model verifies via tool
            _fake_response(tool_calls=[_fake_tool_call("c1", "get_article",
                                                       {"law_name": "民法典", "article_no": "807", "include_related": False})]),
            # turn 3: grounded final answer
            _fake_response(content=_answer_payload(quote, conclusion="根据《民法典》第807条可以优先受偿。")),
        ]
        gen = DeepSeekQAGenerator(api_key="sk-test")
        _install_fake_client(gen, responses, captured)
        ex = LegalToolExecutor(_pipeline())
        ans = gen.generate("问题", tool_executor=ex, db_path=DB_PATH)
        self.assertEqual(len(captured), 3)
        self.assertEqual(ans.verify_retry_count, 1)
        repair_msg = captured[1]["messages"][-1]
        self.assertEqual(repair_msg["role"], "user")
        self.assertIn("未通过法条核验", repair_msg["content"])
        rep = verify_answer(ans, ex.pool.to_built_context(), db_path=DB_PATH)
        self.assertTrue(rep.passed, rep.errors)


class TestOfflineCliAndHistory(unittest.TestCase):
    def _load_cli(self):
        spec = importlib.util.spec_from_file_location("qa_mvp_cli", ROOT / "scripts" / "qa_mvp_cli.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    def test_offline_agentic_run_and_history_roundtrip(self) -> None:
        from src.qa import OfflineDemoGenerator, append_qa_history, load_recent_history
        from src.qa.generator import DeepSeekQAGenerator

        mod = self._load_cli()
        gen = DeepSeekQAGenerator(chat_fn=OfflineDemoGenerator())
        out = mod.run_qa(_pipeline(), gen, "民法典第585条违约金过高的认定标准是什么？", db_path=DB_PATH)
        self.assertEqual(len(out["answer"].tool_calls_trace), 1)
        self.assertEqual(out["answer"].tool_calls_trace[0]["tool_name"], "search_laws")
        self.assertGreaterEqual(len(out["context"].cards), 1)
        self.assertTrue(out["report"].passed, out["report"].errors)
        self.assertIn("[OFFLINE-DEMO]", out["answer"].conclusion)
        roles = [m["role"] for m in out["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs" / "qa_history.jsonl"
            append_qa_history(path, query=out["query"], context=out["context"], answer=out["answer"], report=out["report"])
            append_qa_history(path, query="第二问", context=out["context"], answer=out["answer"], report=out["report"])
            recs = load_recent_history(path, limit=1)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["query"], "第二问")
            self.assertTrue(recs[0]["passed"])
            self.assertEqual(len(load_recent_history(path, limit=5)), 2)
            self.assertEqual(load_recent_history(Path(tmp) / "none.jsonl"), [])


if __name__ == "__main__":
    unittest.main()
