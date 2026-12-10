"""Stage 0: Exact article citation router + contract-type soft preference router."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .query_adapter import CONTRACT_TYPE_PROFILES
from .schemas import RouteResult


LAW_ALIAS_PATTERNS: list[tuple[str, str]] = [
    # Longer / more specific aliases MUST come before shorter ones
    (r"(?:最高人民法院关于适用)?《?中华人民共和国民法典》?合同编通则(?:若干问题的)?解释", "civil-code-contract-general-interpretation-2023"),
    (r"《?民法典合同编通则(?:司法)?解释》?", "civil-code-contract-general-interpretation-2023"),
    (r"《?合同编通则(?:司法)?解释》?", "civil-code-contract-general-interpretation-2023"),
    (r"《?通则(?:司法)?解释》?", "civil-code-contract-general-interpretation-2023"),
    (r"(?:最高人民法院关于适用)?《?中华人民共和国民法典》?有关担保制度的解释", "civil-code-security-system-interpretation-2020"),
    (r"《?民法典(?:有关)?担保制度(?:司法)?解释》?", "civil-code-security-system-interpretation-2020"),
    (r"《?有关担保制度的(?:司法)?解释》?", "civil-code-security-system-interpretation-2020"),
    (r"《?担保制度(?:司法)?解释》?", "civil-code-security-system-interpretation-2020"),
    (r"《?担保(?:司法)?解释》?", "civil-code-security-system-interpretation-2020"),
    (r"《?建设工程施工合同(?:纠纷案件适用法律问题的)?(?:司法)?解释[（(]?二[）)]?》?", "construction-contract-interpretation-2026-2"),
    (r"《?建工(?:施工合同)?(?:司法)?解释[（(]?[二2][）)]?》?", "construction-contract-interpretation-2026-2"),
    (r"建工二", "construction-contract-interpretation-2026-2"),
    (r"《?建设工程施工合同(?:纠纷案件适用法律问题的)?(?:司法)?解释[（(]?一[）)]?》?", "construction-contract-interpretation-2020-1"),
    (r"《?建工(?:施工合同)?(?:司法)?解释[（(]?[一1][）)]?》?", "construction-contract-interpretation-2020-1"),
    (r"建工一", "construction-contract-interpretation-2020-1"),
    (r"《?买卖合同(?:纠纷案件适用法律问题的)?(?:司法)?解释》?", "sale-contract-interpretation-2020"),
    (r"《?买卖(?:司法)?解释》?", "sale-contract-interpretation-2020"),
    (r"《?城镇房屋租赁合同(?:纠纷案件具体应用法律若干问题的)?(?:司法)?解释》?", "housing-rental-contract-interpretation-2020"),
    (r"《?房屋租赁(?:合同)?(?:司法)?解释》?", "housing-rental-contract-interpretation-2020"),
    (r"《?租赁(?:合同)?(?:司法)?解释》?", "housing-rental-contract-interpretation-2020"),
    (r"《?融资租赁(?:合同)?(?:纠纷案件适用法律问题的)?(?:司法)?解释》?", "financial-leasing-contract-interpretation-2020"),
    (r"《?技术合同(?:纠纷案件适用法律问题的)?(?:司法)?解释》?", "technology-contract-interpretation-2020"),
    (r"《?技术(?:司法)?解释》?", "technology-contract-interpretation-2020"),
    (r"《?中华人民共和国民法典》?", "civil-code-cn"),
    (r"《?民法典》?", "civil-code-cn"),
]

_CN_DIGITS: dict[str, int] = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1000}

_ART_NUM_TOKEN = r"[一二三四五六七八九十百千零〇\d]+"
_MULTI_ART_GROUP = rf"第\s*({_ART_NUM_TOKEN}(?:\s*[、,，和及/]\s*第?\s*{_ART_NUM_TOKEN})*)\s*条"


def cn_to_int(token: str) -> int | None:
    """Convert Arabic or Chinese numeral (1..9999) into integer."""
    s = token.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = 0
    num = 0
    for ch in s:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if num == 0:
                num = 1
            total += num * unit
            num = 0
        else:
            return None
    result = total + num
    return result if result > 0 else None


def parse_article_citations(query: str) -> list[dict[str, str]]:
    """Extract explicit (law_id, article_no, raw_match) citations from a query."""
    citations: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    occupied_spans: list[tuple[int, int]] = []

    def _is_overlapping(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied_spans)

    # 1. Explicit "<law_alias>第X条" (including lists like "第584、585条")
    for alias_pat, law_id in LAW_ALIAS_PATTERNS:
        full_pat = re.compile(rf"({alias_pat})\s*{_MULTI_ART_GROUP}")
        for m in full_pat.finditer(query):
            if _is_overlapping(m.start(), m.end()):
                continue
            occupied_spans.append((m.start(), m.end()))
            raw_nums = re.split(r"[、,，和及/]\s*第?\s*", m.group(2))
            for tok in raw_nums:
                art_int = cn_to_int(tok)
                if art_int is None:
                    continue
                art_str = str(art_int)
                if (law_id, art_str) not in seen:
                    seen.add((law_id, art_str))
                    citations.append(
                        {
                            "law_id": law_id,
                            "article_no": art_str,
                            "raw_match": m.group(0),
                        }
                    )

    # 2. Bare "第X条" / "第五百八十五条" without explicit law name
    bare_pat = re.compile(_MULTI_ART_GROUP)
    for m in bare_pat.finditer(query):
        if _is_overlapping(m.start(), m.end()):
            continue
        # Only default bare citations to civil-code-cn when no other law name immediately precedes it
        raw_nums = re.split(r"[、,，和及/]\s*第?\s*", m.group(1))
        for tok in raw_nums:
            art_int = cn_to_int(tok)
            if art_int is None:
                continue
            # Avoid false positives on small contract clause numbers like "第一条 违约责任" in long clauses
            # unless the query looks like a statutory reference or article_no > 69
            preceding = query[max(0, m.start() - 12) : m.start()]
            if any(w in preceding for w in ("本合同", "合同", "协议", "甲方", "乙方")):
                continue
            if art_int <= 69 and not any(w in query for w in ("民法典", "法条", "条规定", "条怎么")):
                continue
            art_str = str(art_int)
            law_id = "civil-code-cn"
            if (law_id, art_str) not in seen:
                seen.add((law_id, art_str))
                citations.append(
                    {
                        "law_id": law_id,
                        "article_no": art_str,
                        "raw_match": m.group(0),
                    }
                )

    return citations


class QueryRouter:
    """Stage 0 router: exact SQLite article lookup + contract-type soft preferences."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()

    def _lookup_version_id(self, law_id: str, article_no: str) -> str | None:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT version_id FROM legal_article_versions "
                "WHERE law_id = ? AND article_no = ? "
                "ORDER BY article_no_sort LIMIT 1",
                (law_id, article_no),
            ).fetchone()
            return str(row[0]) if row else None
        finally:
            conn.close()

    def route(
        self,
        query: str,
        *,
        extra_preferred_laws: list[str] | None = None,
        extra_preferred_chapters: list[str] | None = None,
        explicit_contract_type: str | None = None,
    ) -> RouteResult:
        citations = parse_article_citations(query)
        anchor_ids: list[str] = []
        valid_citations: list[dict[str, str]] = []

        for cit in citations:
            vid = self._lookup_version_id(cit["law_id"], cit["article_no"])
            if vid:
                if vid not in anchor_ids:
                    anchor_ids.append(vid)
                valid_citations.append({**cit, "version_id": vid})

        detected_types: list[str] = []
        pref_laws: list[str] = list(extra_preferred_laws or [])
        pref_chaps: list[str] = list(extra_preferred_chapters or [])

        if explicit_contract_type and explicit_contract_type in CONTRACT_TYPE_PROFILES:
            detected_types.append(explicit_contract_type)
            prof = CONTRACT_TYPE_PROFILES[explicit_contract_type]
            pref_laws.extend(prof["preferred_law_ids"])
            pref_chaps.extend(prof["preferred_chapters"])

        for ctype, profile in CONTRACT_TYPE_PROFILES.items():
            if ctype == "general":
                continue
            if any(kw in query for kw in profile["triggers"]):
                if ctype not in detected_types:
                    detected_types.append(ctype)
                pref_laws.extend(profile["preferred_law_ids"])
                pref_chaps.extend(profile["preferred_chapters"])

        # Also boost laws explicitly cited in query
        for cit in valid_citations:
            if cit["law_id"] != "civil-code-cn":
                pref_laws.append(cit["law_id"])

        return RouteResult(
            anchor_ids=anchor_ids,
            parsed_citations=valid_citations,
            detected_contract_types=detected_types,
            preferred_law_ids=list(dict.fromkeys(pref_laws)),
            preferred_chapters=list(dict.fromkeys(pref_chaps)),
        )
