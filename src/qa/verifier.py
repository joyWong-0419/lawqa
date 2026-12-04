"""Deterministic anti-misalignment verifier for generated legal answers.

Checks (all pure Python, no LLM):
1. structured `citations`: evidence_id valid, citation matches the card, verbatim_quote really is in the card text
   (and, if it belongs to another card, report the exact misalignment)
2. prose (conclusion / analysis / risk_tips): every inline 《法名》第X条 must be a card of this batch; out-of-scope
   laws, non-existent and un-retrieved articles are flagged
3. statutory quantities (e.g. 十八个月 / 30%) in a sentence must appear in the card(s) cited by that sentence
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.retrieval.router import LAW_ALIAS_PATTERNS, cn_to_int

from .context_builder import CONSTRUCTION_NEW_LAW_ID, BuiltContext, EvidenceCard
from .generator import GeneratedAnswer


_NUM = r"[一二三四五六七八九十百千零〇两\d]+"
_ART_GROUP = rf"第\s*({_NUM}(?:\s*条?\s*(?:[、,，和及/]|至|到)\s*第?\s*{_NUM})*)\s*条"
_ART_GROUP_RE = re.compile(_ART_GROUP)
_BRACKET_CITE_RE = re.compile(rf"《([^》]{{2,30}})》\s*{_ART_GROUP}")
_GENERIC_TITLES = ("合同", "协议", "补充协议", "章程", "本合同", "本协议")

_DATE_RE = re.compile(r"(?:19|20)\d\d年(?:\d{1,2}月(?:\d{1,2}日)?)?|\d{1,2}月\d{1,2}日")
_QTY_NUM = r"\d+|[一二三四五六七八九十百两零〇]+"
_QTY_RE = re.compile(rf"(?:({_QTY_NUM})\s*(个月|年|日|天))|(?:百分之({_NUM}))|(?:(\d+(?:\.\d+)?)\s*%)")


def _normalize_for_match(text: str) -> str:
    return "".join(ch for ch in text if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum())


def _to_int(token: str) -> int | None:
    return cn_to_int(token)


def extract_citations(text: str) -> list[dict[str, Any]]:
    """Return citations found in `text`: {law_id|None, law_name, article_no, raw}."""
    found: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def overlap(s: int, e: int) -> bool:
        return any(not (e <= a or s >= b) for a, b in occupied)

    def expand(group: str) -> list[str]:
        nums: list[tuple[int, bool]] = []
        pending_range = False
        for m in re.finditer(rf"({_NUM})|(至|到)", group):
            if m.group(2):
                pending_range = True
                continue
            n = _to_int(m.group(1))
            if n is None:
                continue
            nums.append((n, pending_range))
            pending_range = False
        out: list[int] = []
        for n, is_range_end in nums:
            if is_range_end and out and 0 < n - out[-1] <= 30:
                out.extend(range(out[-1] + 1, n + 1))
            else:
                out.append(n)
        return [str(n) for n in out]

    for alias_pat, law_id in LAW_ALIAS_PATTERNS:
        for m in re.finditer(rf"({alias_pat})\s*{_ART_GROUP}", text):
            if overlap(m.start(), m.end()):
                continue
            occupied.append((m.start(), m.end()))
            for art in expand(m.group(2)):
                found.append({"law_id": law_id, "law_name": m.group(1), "article_no": art, "raw": m.group(0)})

    for m in _BRACKET_CITE_RE.finditer(text):
        if overlap(m.start(), m.end()):
            continue
        title = m.group(1)
        if title in _GENERIC_TITLES:
            continue
        occupied.append((m.start(), m.end()))
        for art in expand(m.group(2)):
            found.append({"law_id": None, "law_name": title, "article_no": art, "raw": m.group(0)})
    return found


def extract_quantities(text: str) -> set[str]:
    cleaned = _DATE_RE.sub(" ", text)
    keys: set[str] = set()
    for m in _QTY_RE.finditer(cleaned):
        if m.group(1) is not None:
            n = _to_int(m.group(1))
            if n is None:
                continue
            unit = "日" if m.group(2) == "天" else m.group(2)
            keys.add(f"{n}_{unit}")
        elif m.group(3) is not None:
            n = _to_int(m.group(3))
            if n is not None:
                keys.add(f"{n}_pct")
        elif m.group(4) is not None:
            v = m.group(4)
            keys.add(f"{int(float(v)) if float(v).is_integer() else v}_pct")
    return keys


@dataclass
class CitationCheckItem:
    evidence_id: str
    citation: str
    status: str  # PASS | INVALID_EVIDENCE_ID | CITATION_MISMATCH | QUOTE_MISALIGNED | QUOTE_NOT_VERBATIM
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InlineCitationCheck:
    field_name: str
    raw: str
    status: str  # PASS | OUT_OF_SCOPE_LAW | NONEXISTENT_ARTICLE | UNRETRIEVED_ARTICLE | NUMBER_MISALIGNMENT
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    passed: bool
    citation_checks: list[CitationCheckItem] = field(default_factory=list)
    inline_checks: list[InlineCitationCheck] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "citation_checks": [c.to_dict() for c in self.citation_checks],
            "inline_checks": [c.to_dict() for c in self.inline_checks],
            "errors": list(self.errors),
        }


def _quote_segments(quote: str) -> list[str]:
    parts = re.split(r"……|\.{3,}|…", quote)
    return [n for n in (_normalize_for_match(p) for p in parts) if n]


def _segments_in_order(segments: list[str], norm_text: str) -> bool:
    pos = 0
    for seg in segments:
        idx = norm_text.find(seg, pos)
        if idx < 0:
            return False
        pos = idx + len(seg)
    return True


def _article_exists(db_path: Path | str | None, law_id: str, article_no: str) -> bool:
    if db_path is None:
        return False
    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    try:
        row = conn.execute(
            "SELECT 1 FROM legal_article_versions WHERE law_id = ? AND article_no = ? LIMIT 1",
            (law_id, article_no),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def _check_structured_citations(answer: GeneratedAnswer, context: BuiltContext) -> list[CitationCheckItem]:
    results: list[CitationCheckItem] = []
    for item in answer.citations:
        card = context.card_by_id.get(item.evidence_id)
        if card is None:
            results.append(
                CitationCheckItem(item.evidence_id, item.citation, "INVALID_EVIDENCE_ID",
                                  f"证据编号 {item.evidence_id!r} 不在本次提供的 [E1]~[E{len(context.cards)}] 中")
            )
            continue
        parsed = extract_citations(item.citation)
        if not parsed or not any(p["law_id"] == card.law_id and p["article_no"] == card.article_no for p in parsed):
            results.append(
                CitationCheckItem(item.evidence_id, item.citation, "CITATION_MISMATCH",
                                  f"标注的引文 {item.citation!r} 与 [{card.evidence_id}] 实际条文 {card.citation} 不一致")
            )
            continue
        segments = _quote_segments(item.verbatim_quote)
        total_len = sum(len(s) for s in segments)
        if total_len < 6:
            results.append(
                CitationCheckItem(item.evidence_id, item.citation, "QUOTE_NOT_VERBATIM",
                                  f"原文失真：摘录过短或为空（{item.verbatim_quote!r}）")
            )
            continue
        if _segments_in_order(segments, _normalize_for_match(card.text)):
            results.append(CitationCheckItem(item.evidence_id, item.citation, "PASS", "摘录原文与条文一致"))
            continue
        owner: EvidenceCard | None = None
        for other in context.cards:
            if other.evidence_id != card.evidence_id and _segments_in_order(segments, _normalize_for_match(other.text)):
                owner = other
                break
        if owner is not None:
            results.append(
                CitationCheckItem(item.evidence_id, item.citation, "QUOTE_MISALIGNED",
                                  f"条文错位：标注为 {card.citation}，但所摘录原文实际属于 [{owner.evidence_id}] {owner.citation}")
            )
        else:
            results.append(
                CitationCheckItem(item.evidence_id, item.citation, "QUOTE_NOT_VERBATIM",
                                  f"原文失真：摘录片段未在 [{card.evidence_id}] {card.citation} 原文中逐字命中")
            )
    return results


def _check_prose(
    answer: GeneratedAnswer,
    context: BuiltContext,
    query: str,
    db_path: Path | str | None,
) -> list[InlineCitationCheck]:
    checks: list[InlineCitationCheck] = []
    card_by_key = {(c.law_id, c.article_no): c for c in context.cards}
    query_qty = extract_quantities(query)
    fields = {
        "conclusion": answer.conclusion,
        "analysis": answer.analysis,
        "risk_tips": "；".join(answer.risk_tips),
    }
    for fname, text in fields.items():
        for sentence in re.split(r"[。！？；\n]+", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            cites = extract_citations(sentence)
            if not cites:
                continue
            all_in_context = True
            cited_cards: list[EvidenceCard] = []
            for c in cites:
                raw = f"《{c['law_name'].strip('《》')}》第{c['article_no']}条" if c["law_id"] is None else f"{c['law_name']}第{c['article_no']}条"
                if c["law_id"] is None:
                    all_in_context = False
                    checks.append(InlineCitationCheck(fname, raw, "OUT_OF_SCOPE_LAW",
                                                      f"越界引用库外法规：{raw}（不属于当前法规库的8部法规）"))
                    continue
                card = card_by_key.get((c["law_id"], c["article_no"]))
                if card is not None:
                    cited_cards.append(card)
                    checks.append(InlineCitationCheck(fname, raw, "PASS", f"命中 [{card.evidence_id}]"))
                    continue
                if (
                    context.has_construction_conflict_pair
                    and c["law_id"] == CONSTRUCTION_NEW_LAW_ID
                    and c["article_no"] == "23"
                ):
                    checks.append(InlineCitationCheck(fname, raw, "PASS", "命中冲突警示头中的第23条施行与新旧衔接条款"))
                    continue
                all_in_context = False
                if _article_exists(db_path, c["law_id"], c["article_no"]) or db_path is None:
                    checks.append(InlineCitationCheck(fname, raw, "UNRETRIEVED_ARTICLE",
                                                      f"{raw} 未出现在本次提供的证据卡片中（无原文背书的记忆引用）"))
                else:
                    checks.append(InlineCitationCheck(fname, raw, "NONEXISTENT_ARTICLE",
                                                      f"{raw} 在法规库中不存在"))
            if not (all_in_context and cited_cards):
                continue
            # statutory quantity alignment against the cards cited in this very sentence
            sentence_qty = extract_quantities(sentence) - query_qty
            if not sentence_qty:
                continue
            union_qty: set[str] = set()
            for card in cited_cards:
                union_qty |= extract_quantities(card.text)
                if card.supersedes_note:
                    union_qty |= extract_quantities(card.supersedes_note)
            for q in sorted(sentence_qty - union_qty):
                other = next((c for c in context.cards if q in extract_quantities(c.text)), None)
                hint = f"（该数值实际见于 [{other.evidence_id}] {other.citation}）" if other else ""
                cited_names = "、".join(f"[{c.evidence_id}]{c.citation}" for c in cited_cards)
                checks.append(InlineCitationCheck(
                    fname, sentence[:60], "NUMBER_MISALIGNMENT",
                    f"数值错位：句中数值 {q} 未出现在所引条文 {cited_names} 的原文中{hint}"))
    return checks


def verify_answer(
    answer: GeneratedAnswer,
    context: BuiltContext,
    *,
    query: str = "",
    db_path: Path | str | None = None,
) -> VerificationReport:
    citation_checks = _check_structured_citations(answer, context)
    inline_checks = _check_prose(answer, context, query, db_path)
    errors: list[str] = []
    for c in citation_checks:
        if c.status != "PASS":
            errors.append(f"[{c.status}] {c.message}")
    for c in inline_checks:
        if c.status != "PASS":
            errors.append(f"[{c.status}] {c.message}")
    if not answer.is_out_of_scope and not answer.citations:
        errors.append("[NO_CITATIONS] 正常作答但未给出任何法条依据")
    return VerificationReport(
        passed=not errors,
        citation_checks=citation_checks,
        inline_checks=inline_checks,
        errors=list(dict.fromkeys(errors)),
    )
