"""Offline tests for the Legal QA MVP (context builder + verifier + offline CLI wiring). No network."""

from __future__ import annotations

import copy
import importlib.util
import io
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
    base = dict(mode="legal_qa", conclusion="", analysis="", risk_tips=[], citations=[])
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

    def test_chat_mode_passes_without_citations_but_still_guards_unverified_articles(self) -> None:
        ctx = _ctx()
        greeting = _answer(mode="chat", conclusion="你好！请问有什么民商事合同或担保问题可以帮您？")
        self.assertTrue(verify_answer(greeting, ctx, db_path=DB_PATH).passed)
        refusal = _answer(mode="chat", conclusion="劳动争议超出当前法规库覆盖范围，建议另查相关劳动法规。")
        self.assertTrue(verify_answer(refusal, ctx, db_path=DB_PATH).passed)
        # Even in chat mode, citing an unretrieved article number must still fail verification
        cheating = _answer(mode="chat", conclusion="根据《民法典》第586条，定金不得超过20%。")
        rep = verify_answer(cheating, ctx, db_path=DB_PATH)
        self.assertFalse(rep.passed)
        self.assertIn("UNRETRIEVED_ARTICLE", {c.status for c in rep.inline_checks})

    def test_normal_answer_without_citations_fails(self) -> None:
        self.assertFalse(verify_answer(_answer(conclusion="随便说说"), _ctx(), db_path=DB_PATH).passed)

    def test_security_system_interpretation_citation_passes(self) -> None:
        vid_sec_17 = "civil-code-security-system-interpretation-2020:17:v1"
        ctx = build_evidence_context([_art(vid_sec_17)])
        ans = _answer(
            conclusion="根据《民法典担保制度解释》第17条及《中华人民共和国民法典》有关担保制度的解释第17条，担保合同无效按过错承担赔偿责任。",
            citations=[CitedBasis("E1", "《民法典担保制度解释》第17条", _quote(ctx, vid_sec_17))],
        )
        rep = verify_answer(ans, ctx, db_path=DB_PATH)
        self.assertTrue(rep.passed, rep.errors)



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

        text3, rec3 = ex.execute("get_article", {"law_name": "担保制度解释", "article_no": "第十七条", "include_related": False})
        self.assertIn("《民法典担保制度解释》第17条", text3)
        self.assertEqual(len(rec3.new_evidence_ids), 1)

        text4, rec4 = ex.execute(
            "get_article",
            {"law_name": "《中华人民共和国民法典》有关担保制度的解释", "article_no": "7", "include_related": False},
        )
        self.assertIn("《民法典担保制度解释》第7条", text4)
        self.assertEqual(len(rec4.new_evidence_ids), 1)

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


def _fake_tool_call(call_id: str, name: str, args: dict):
    return {"id": call_id, "name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def _fake_stream(content="", reasoning="", tool_calls=None, usage=(100, 80, 50), chunk_size: int = 7):
    """Yield realistic OpenAI-SDK streaming chunks (reasoning, fragmented tool_calls, content, final usage)."""
    chunks = []
    for i in range(0, len(reasoning), chunk_size):
        delta = SimpleNamespace(reasoning_content=reasoning[i : i + chunk_size], content=None, tool_calls=None)
        chunks.append(SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None))

    for idx, tc in enumerate(tool_calls or []):
        args = tc["arguments"]
        parts = [args[i : i + chunk_size] for i in range(0, len(args), chunk_size)] or [""]
        for p_idx, piece in enumerate(parts):
            tc_delta = SimpleNamespace(
                index=idx,
                id=tc["id"] if p_idx == 0 else None,
                function=SimpleNamespace(
                    name=tc["name"] if p_idx == 0 else None,
                    arguments=piece,
                ),
            )
            delta = SimpleNamespace(reasoning_content=None, content=None, tool_calls=[tc_delta])
            chunks.append(SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None))

    for i in range(0, len(content), chunk_size):
        delta = SimpleNamespace(reasoning_content=None, content=content[i : i + chunk_size], tool_calls=None)
        chunks.append(SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None))

    u = SimpleNamespace(
        prompt_tokens=usage[0],
        completion_tokens=usage[1],
        completion_tokens_details=SimpleNamespace(reasoning_tokens=usage[2]),
    )
    # Final include_usage chunk has choices=[]
    chunks.append(SimpleNamespace(choices=[], usage=u))
    return iter(chunks)


def _install_fake_client(gen, responses: list, captured: list):
    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(copy.deepcopy(kwargs))  # messages list keeps growing, so snapshot it
            return responses.pop(0)

    gen._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))


def _answer_payload(quote: str, **kw) -> str:
    payload = {
        "conclusion": "结论",
        "analysis": "分析",
        "risk_tips": [],
        "citations": [{"evidence_id": "E1", "citation": "《民法典》第807条", "verbatim_quote": quote}],
    }
    payload.update(kw)
    return json.dumps(payload, ensure_ascii=False)


class TestAgenticGeneratorWiring(unittest.TestCase):
    def test_thinking_tool_loop_keeps_reasoning_and_aggregates(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        captured: list = []
        responses = [
            _fake_stream(
                reasoning="需要核实第807条原文",
                tool_calls=[_fake_tool_call("call_1", "get_article",
                                            {"law_name": "民法典", "article_no": "807", "include_related": False})],
            ),
            _fake_stream(content=_answer_payload(quote), reasoning="核对完毕"),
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
        self.assertIs(first["stream"], True)
        self.assertEqual(first["stream_options"], {"include_usage": True})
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
        refusal_text = "劳动合同解除经济补偿属于劳动争议范畴，超出当前民商事合同法规库覆盖范围。"
        gen = DeepSeekQAGenerator(api_key="sk-test", thinking=False, max_verify_retries=0)
        _install_fake_client(gen, [_fake_stream(content=refusal_text)], captured)
        ans = gen.generate("劳动合同解除补偿怎么算？", tool_executor=LegalToolExecutor(_pipeline()), db_path=DB_PATH)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(captured[0]["temperature"], 0.1)
        self.assertNotIn("reasoning_effort", captured[0])
        self.assertIs(captured[0]["stream"], True)
        self.assertEqual(ans.mode, "chat")
        self.assertEqual(ans.conclusion, refusal_text)
        self.assertEqual(ans.tool_calls_trace, [])

    def test_tool_budget_exhausted_falls_back_to_forced_json(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        captured: list = []
        call = lambda i: _fake_stream(  # noqa: E731
            tool_calls=[_fake_tool_call(f"c{i}", "get_article",
                                        {"law_name": "民法典", "article_no": "807", "include_related": False})])
        responses = [call(1), call(2), _fake_stream(content=_answer_payload(quote))]
        gen = DeepSeekQAGenerator(api_key="sk-test", max_tool_rounds=2, max_verify_retries=0)
        _install_fake_client(gen, responses, captured)
        ans = gen.generate("问题", tool_executor=LegalToolExecutor(_pipeline()), db_path=DB_PATH)
        last = captured[2]
        self.assertNotIn("tools", last)
        self.assertEqual(last["response_format"], {"type": "json_object"})
        self.assertIn("json", last["messages"][-1]["content"].lower())
        self.assertEqual(ans.mode, "legal_qa")
        self.assertEqual(ans.conclusion, "结论")

    def test_verifier_failure_triggers_one_self_correction(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        captured: list = []
        responses = [
            # turn 1: model lazily cites from memory in plain text without any tool call -> verifier must reject
            _fake_stream(content="根据《民法典》第807条，承包人可以主张工程价款优先受偿权。"),
            # turn 2 (after repair prompt): model verifies via tool -> receives [E1] + LEGAL_JSON_SPEC
            _fake_stream(tool_calls=[_fake_tool_call("c1", "get_article",
                                                     {"law_name": "民法典", "article_no": "807", "include_related": False})]),
            # turn 3: grounded structured JSON final answer
            _fake_stream(content=_answer_payload(quote, conclusion="根据《民法典》第807条可以优先受偿。")),
        ]
        gen = DeepSeekQAGenerator(api_key="sk-test")
        _install_fake_client(gen, responses, captured)
        ex = LegalToolExecutor(_pipeline())
        ans = gen.generate("问题", tool_executor=ex, db_path=DB_PATH)
        self.assertEqual(len(captured), 3)
        self.assertEqual(ans.mode, "legal_qa")
        self.assertEqual(ans.verify_retry_count, 1)
        repair_msg = captured[1]["messages"][-1]
        self.assertEqual(repair_msg["role"], "user")
        self.assertIn("未通过法条核验", repair_msg["content"])
        tool_msg = captured[2]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertIn("合法的 json 对象", tool_msg["content"])
        rep = verify_answer(ans, ex.pool.to_built_context(), db_path=DB_PATH)
        self.assertTrue(rep.passed, rep.errors)


class TestStreamingEventsAndPartialJson(unittest.TestCase):
    def test_event_sequence_field_deltas_partial_snapshots_and_sse(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        conclusion_txt = '依据《民法典》第807条，承包人享有“优先受偿权”。'
        analysis_txt = "第一段分析。\n第二段结合实务展开说明。"
        tips_list = ["注意18个月行使期限。", "停工窝工损失不享有优先受偿权。"]
        payload = _answer_payload(
            quote,
            conclusion=conclusion_txt,
            analysis=analysis_txt,
            risk_tips=tips_list,
        )
        captured: list = []
        responses = [
            _fake_stream(
                reasoning="先调取民法典第807条原文核对。",
                tool_calls=[_fake_tool_call("tc_1", "get_article",
                                            {"law_name": "民法典", "article_no": "807", "include_related": False})],
                chunk_size=5,
            ),
            _fake_stream(
                reasoning="已获取[E1]，开始组织结构化回答。",
                content="```json\n" + payload + "\n```",
                chunk_size=5,
            ),
        ]
        gen = DeepSeekQAGenerator(api_key="sk-test")
        _install_fake_client(gen, responses, captured)
        ex = LegalToolExecutor(_pipeline())

        events = list(gen.generate_stream("优先受偿权怎么行使？", tool_executor=ex, db_path=DB_PATH))
        types = [e.type for e in events]

        # Key lifecycle phases appear in order
        first_idx = lambda t: types.index(t)  # noqa: E731
        self.assertLess(first_idx("reasoning_delta"), first_idx("tool_call"))
        self.assertLess(first_idx("tool_call"), first_idx("source"))
        self.assertLess(first_idx("source"), first_idx("field_delta"))
        self.assertLess(first_idx("field_delta"), first_idx("verify_result"))
        self.assertEqual(types[-1], "finish")

        # Monotonic field_delta reconstruction matches final GeneratedAnswer exactly
        recon_str: dict[str, list[str]] = {"conclusion": [], "analysis": []}
        recon_tips: dict[int, list[str]] = {}
        for ev in events:
            if ev.type == "field_delta":
                f = ev.data["field"]
                if f in recon_str:
                    recon_str[f].append(ev.data["delta"])
                elif f == "risk_tips":
                    recon_tips.setdefault(ev.data["index"], []).append(ev.data["delta"])

        finish_ev = events[-1]
        assert finish_ev.answer is not None
        assert finish_ev.report is not None
        self.assertTrue(finish_ev.report.passed, finish_ev.report.errors)
        self.assertEqual("".join(recon_str["conclusion"]), conclusion_txt)
        self.assertEqual("".join(recon_str["analysis"]), analysis_txt)
        self.assertEqual(["".join(recon_tips[i]) for i in sorted(recon_tips)], tips_list)

        # Partial answer snapshots grow progressively
        partials = [e.data["partial"] for e in events if e.type == "partial_answer"]
        self.assertGreater(len(partials), 3)
        self.assertEqual(partials[-1]["conclusion"], conclusion_txt)

        # Every single event formats cleanly as SSE with valid JSON data
        for ev in events:
            sse = ev.to_sse()
            self.assertTrue(sse.startswith(f"event: {ev.type}\ndata: "))
            self.assertTrue(sse.endswith("\n\n"))
            data_line = sse.splitlines()[1][len("data: ") :]
            parsed_data = json.loads(data_line)
            self.assertEqual(parsed_data, ev.data)

    def test_verifier_repair_stream_events(self) -> None:
        from src.qa.generator import DeepSeekQAGenerator

        quote = _quote(_ctx(), VID_807)
        captured: list = []
        responses = [
            _fake_stream(content="初稿直接凭记忆引用《民法典》第807条。"),
            _fake_stream(tool_calls=[_fake_tool_call("c1", "get_article",
                                                     {"law_name": "民法典", "article_no": "807", "include_related": False})]),
            _fake_stream(content=_answer_payload(quote, conclusion="修正稿引用《民法典》第807条。")),
        ]
        gen = DeepSeekQAGenerator(api_key="sk-test")
        _install_fake_client(gen, responses, captured)
        ex = LegalToolExecutor(_pipeline())

        events = list(gen.generate_stream("问题", tool_executor=ex, db_path=DB_PATH))
        verify_evs = [e for e in events if e.type == "verify_result"]
        repair_evs = [e for e in events if e.type == "repair_start"]
        self.assertEqual(len(verify_evs), 2)
        self.assertFalse(verify_evs[0].data["passed"])
        self.assertTrue(verify_evs[0].data["will_retry"])
        self.assertTrue(verify_evs[1].data["passed"])
        self.assertFalse(verify_evs[1].data["will_retry"])
        self.assertEqual(len(repair_evs), 1)
        self.assertEqual(repair_evs[0].data["attempt"], 1)

        attempt1_deltas = "".join(
            e.data["delta"]
            for e in events
            if e.type == "field_delta" and e.data["attempt"] == 1 and e.data["field"] == "conclusion"
        )
        self.assertEqual(attempt1_deltas, "修正稿引用《民法典》第807条。")
        self.assertEqual(events[-1].type, "finish")
        assert events[-1].answer is not None
        self.assertEqual(events[-1].answer.mode, "legal_qa")
        self.assertEqual(events[-1].answer.verify_retry_count, 1)

    def test_direct_chat_greeting_streams_content_without_json_or_tools(self) -> None:
        from src.qa.generator import SYSTEM_PROMPT, DeepSeekQAGenerator

        self.assertNotIn("json", SYSTEM_PROMPT.lower())
        self.assertNotIn("citations", SYSTEM_PROMPT)

        greeting_reply = "你好！我是中国民商事合同法律问答助手，欢迎咨询合同与担保相关法律问题。"
        captured: list = []
        gen = DeepSeekQAGenerator(api_key="sk-test")
        _install_fake_client(
            gen,
            [_fake_stream(reasoning="用户只是打招呼，直接自然回复。", content=greeting_reply, chunk_size=6)],
            captured,
        )
        ex = LegalToolExecutor(_pipeline())
        events = list(gen.generate_stream("你好", tool_executor=ex, db_path=DB_PATH))
        types = [e.type for e in events]

        self.assertEqual(len(captured), 1)
        self.assertIn("reasoning_delta", types)
        self.assertIn("chat_delta", types)
        self.assertNotIn("tool_call", types)
        self.assertNotIn("field_delta", types)
        self.assertNotIn("partial_answer", types)
        self.assertEqual(types[-1], "finish")

        chat_text = "".join(e.data["delta"] for e in events if e.type == "chat_delta")
        finish_ev = events[-1]
        assert finish_ev.answer is not None and finish_ev.report is not None
        self.assertEqual(finish_ev.answer.mode, "chat")
        self.assertEqual(finish_ev.answer.conclusion, greeting_reply)
        self.assertEqual(chat_text, greeting_reply)
        self.assertTrue(finish_ev.report.passed, finish_ev.report.errors)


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

    def test_stream_qa_cli_offline_renders_all_sections(self) -> None:
        from src.qa import OfflineDemoGenerator
        from src.qa.generator import DeepSeekQAGenerator

        mod = self._load_cli()
        gen = DeepSeekQAGenerator(chat_fn=OfflineDemoGenerator())
        buf = io.StringIO()
        out = mod.stream_qa_cli(
            _pipeline(),
            gen,
            "买卖合同约定的定金超过20%部分有效吗？",
            db_path=DB_PATH,
            out_stream=buf,
        )
        rendered = buf.getvalue()
        self.assertTrue(out["report"].passed, out["report"].errors)
        self.assertIn("search_laws", rendered)
        self.assertIn("结论摘要", rendered)
        self.assertIn("法律分析", rendered)
        self.assertIn("核心法律依据", rendered)
        self.assertIn("PASS", rendered)

    def test_stream_qa_cli_offline_greeting_renders_chat_without_audit_box(self) -> None:
        from src.qa import OfflineDemoGenerator
        from src.qa.generator import DeepSeekQAGenerator

        mod = self._load_cli()
        gen = DeepSeekQAGenerator(chat_fn=OfflineDemoGenerator())
        buf = io.StringIO()
        out = mod.stream_qa_cli(_pipeline(), gen, "你好", db_path=DB_PATH, out_stream=buf)
        rendered = buf.getvalue()
        self.assertEqual(out["answer"].mode, "chat")
        self.assertEqual(out["answer"].tool_calls_trace, [])
        self.assertTrue(out["report"].passed, out["report"].errors)
        self.assertIn("💬 助手回复：", rendered)
        self.assertNotIn("引用与防错位审计报告", rendered)
        self.assertNotIn("核心法律依据", rendered)


if __name__ == "__main__":
    unittest.main()
