"""Query Adapter for bridging Legal QA and Contract Review (long clause decomposition).

Capabilities:
1. Auto-detects short QA queries vs long/multi-issue contract clauses.
2. Cleans contract boilerplate (party names, amounts, dates, blank placeholders).
3. Decomposes long or multi-risk contract clauses into 1..N focused legal retrieval SubQueries,
   each enriched with clause_type, risk_focus, preferred_law_ids, and preferred_chapters.
4. Supports an optional LLM-backed decomposition mode with automatic fallback to the
   zero-latency deterministic HeuristicClauseAdapter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .providers import LLMChatProvider
from .schemas import AdaptedQuery, SubQuery


CONTRACT_TYPE_PROFILES: dict[str, dict[str, Any]] = {
    "sale": {
        "label": "买卖合同",
        "aliases": ["sale", "sales", "买卖", "买卖合同", "购销", "采购", "供货"],
        "triggers": [
            "买卖合同", "买卖", "购销合同", "买受人", "出卖人", "采购方", "供货方", "货款", "交货", "送货单",
            "收货单", "标的物", "质量异议", "检验期间", "所有权保留", "分期付款",
            "试用买卖", "凭样品", "增值税专用发票", "一物数卖",
        ],
        "preferred_law_ids": [
            "sale-contract-interpretation-2020",
            "civil-code-contract-general-interpretation-2023",
        ],
        "preferred_chapters": ["买卖合同"],
    },
    "housing_rental": {
        "label": "房屋租赁合同",
        "aliases": ["housing_rental", "rental", "lease", "租赁", "房屋租赁", "租房"],
        "triggers": [
            "房东", "租客", "出租人", "承租人", "租房", "租金", "房屋租赁", "城镇房屋",
            "装饰装修", "附合", "转租", "次承租人", "腾房", "买卖不破租赁", "优先购买权",
            "一房数租", "临时建筑",
        ],
        "preferred_law_ids": [
            "housing-rental-contract-interpretation-2020",
            "civil-code-contract-general-interpretation-2023",
        ],
        "preferred_chapters": ["租赁合同"],
    },
    "construction": {
        "label": "建设工程施工合同",
        "aliases": ["construction", "建工", "建设工程", "施工合同", "工程施工"],
        "triggers": [
            "建设工程", "施工合同", "发包人", "承包人", "总承包人", "分包人", "实际施工人", "工程款", "工程价款",
            "竣工验收", "竣工结算", "开工日期", "工期顺延", "转包", "违法分包", "劳务分包",
            "挂靠", "借用资质", "出借资质", "黑白合同", "中标合同", "优先受偿权",
            "质量保证金", "缺陷责任期", "工程造价鉴定", "固定总价", "垫资", "停窝工",
            "审计结论", "财政评审", "农民工工资",
        ],
        "preferred_law_ids": [
            "construction-contract-interpretation-2026-2",
            "construction-contract-interpretation-2020-1",
            "civil-code-contract-general-interpretation-2023",
        ],
        "preferred_chapters": ["建设工程合同"],
    },
    "financial_leasing": {
        "label": "融资租赁合同",
        "aliases": ["financial_leasing", "融资租赁", "售后回租"],
        "triggers": [
            "融资租赁", "售后回租", "租赁物", "名义货价", "留购价款", "欠付租金",
            "出租人购买", "直租",
        ],
        "preferred_law_ids": [
            "financial-leasing-contract-interpretation-2020",
            "civil-code-contract-general-interpretation-2023",
        ],
        "preferred_chapters": ["融资租赁合同"],
    },
    "technology": {
        "label": "技术合同",
        "aliases": ["technology", "tech", "技术", "技术合同", "软件开发", "技术开发", "技术许可"],
        "triggers": [
            "技术合同", "技术开发", "技术转让", "技术许可", "技术咨询", "技术服务",
            "技术秘密", "技术成果", "职务技术成果", "后续改进", "独占实施许可",
            "排他实施许可", "非法垄断技术", "专利实施许可", "专利申请权", "软件开发",
        ],
        "preferred_law_ids": [
            "technology-contract-interpretation-2020",
            "civil-code-contract-general-interpretation-2023",
        ],
        "preferred_chapters": ["技术合同"],
    },
    "security": {
        "label": "担保合同",
        "aliases": ["security", "guarantee", "担保", "担保合同", "保证", "保证合同", "抵押", "抵押合同", "质押", "质押合同"],
        "triggers": [
            "担保", "保证人", "保证合同", "一般保证", "连带责任保证", "保证期间", "保证责任",
            "反担保", "最高额保证", "最高额抵押", "最高额担保", "抵押权", "抵押人", "抵押财产",
            "抵押登记", "抵押预告登记", "动产浮动抵押", "质押", "质权", "出质人", "应收账款质押",
            "仓单质押", "留置权", "差额补足", "流动性支持", "增信措施", "让与担保", "保证金账户",
            "公司对外担保", "越权担保",
        ],
        "preferred_law_ids": [
            "civil-code-security-system-interpretation-2020",
            "civil-code-contract-general-interpretation-2023",
        ],
        "preferred_chapters": ["保证合同", "担保物权", "一般规定", "抵押权", "质权", "留置权", "非典型担保"],
    },
    "general": {
        "label": "合同",
        "aliases": ["general", "通用", "通用合同", "一般合同"],
        "triggers": [],
        "preferred_law_ids": [
            "civil-code-contract-general-interpretation-2023",
        ],
        "preferred_chapters": ["第一分编 通则"],
    },
}


@dataclass(frozen=True)
class ClauseIssueRule:
    clause_type: str
    intent_label: str
    risk_focus: str
    triggers: tuple[str, ...]
    query_template: str
    extra_law_ids: tuple[str, ...] = ()
    extra_chapters: tuple[str, ...] = ()


CLAUSE_ISSUE_RULES: tuple[ClauseIssueRule, ...] = (
    ClauseIssueRule(
        clause_type="standard_clause_exemption",
        intent_label="格式条款与免责条款效力审查",
        risk_focus="免除己方主要义务、排除对方主要权利、免除人身损害或故意重大过失责任、未尽提示说明义务",
        triggers=(
            "概不负责", "不承担任何责任", "免除全部责任", "免除责任", "免责", "格式条款",
            "最终解释权", "一切责任由", "一切后果由", "人身损害", "故意或者重大过失",
            "提示说明", "提示义务", "弹窗", "勾选", "放弃追究", "无条件放弃",
        ),
        query_template="{contract_label}中免责条款和格式条款的效力认定、提示说明义务及人身损害或故意重大过失免责无效规则",
        extra_law_ids=("civil-code-contract-general-interpretation-2023",),
        extra_chapters=("合同的订立", "合同的效力"),
    ),
    ClauseIssueRule(
        clause_type="liquidated_damages",
        intent_label="违约金与逾期利息合法性审查",
        risk_focus="违约金过分高于实际损失（超过30%）、逾期付款违约金与LPR计算标准、可得利益与减损规则",
        triggers=(
            "违约金", "惩罚性", "日万分之", "每日按", "逾期付款", "逾期利息", "滞纳金",
            "可得利益", "赔偿全部损失", "加倍赔偿", "损失的30%", "百分之三十",
        ),
        query_template="{contract_label}违约金过高认定与调整标准、逾期付款违约金计算及可得利益损失赔偿规则",
        extra_law_ids=("civil-code-contract-general-interpretation-2023",),
        extra_chapters=("违约责任",),
    ),
    ClauseIssueRule(
        clause_type="deposit_penalty",
        intent_label="定金上限与定金罚则审查",
        risk_focus="定金不得超过主合同标的额20%、定金与违约金不得并用、不完全履行按比例适用定金罚则",
        triggers=(
            "定金", "定金罚则", "双倍返还", "没收定金", "不予退还定金", "立约定金", "违约定金",
        ),
        query_template="{contract_label}定金数额上限、定金罚则适用条件及定金与违约金并用限制规则",
        extra_law_ids=("civil-code-contract-general-interpretation-2023",),
        extra_chapters=("违约责任",),
    ),
    ClauseIssueRule(
        clause_type="termination_rescission",
        intent_label="合同解除权与解除后责任审查",
        risk_focus="单方解除/任意解除条件、根本违约标准、解除通知到达生效及解除后违约金/恢复原状/赔偿规则",
        triggers=(
            "单方解除", "有权解除", "立即解除", "提前解除", "解除合同", "合同解除",
            "合同终止", "任意解除", "自动解除", "根本违约", "不能实现合同目的",
        ),
        query_template="{contract_label}约定解除与法定解除条件、解除通知效力及合同解除后违约金和赔偿责任规则",
        extra_law_ids=("civil-code-contract-general-interpretation-2023",),
        extra_chapters=("合同的权利义务终止", "违约责任"),
    ),
    ClauseIssueRule(
        clause_type="validity_mandatory",
        intent_label="合同效力与强制性规定审查",
        risk_focus="无资质/借用资质/转包/违法分包/未招标/无规划许可/黑白合同/恶意串通/虚假意思表示导致合同无效及无效折价补偿",
        triggers=(
            "挂靠", "借用资质", "出借资质", "管理费", "转包", "违法分包", "无资质",
            "规划许可证", "临时建筑", "未经招标", "必须招标", "黑白合同", "阴阳合同",
            "中标合同", "虚假意思表示", "恶意串通", "公序良俗", "强制性规定", "报批",
        ),
        query_template="{contract_label}违反强制性规定、资质借用转包违法分包或黑白合同的效力认定及合同无效后折价补偿规则",
        extra_law_ids=("civil-code-contract-general-interpretation-2023",),
        extra_chapters=("合同的效力", "民事法律行为的效力"),
    ),
    ClauseIssueRule(
        clause_type="construction_priority_payment",
        intent_label="建设工程优先受偿权与结算质量条款审查",
        risk_focus="放弃/限制优先受偿权损害建筑工人利益无效、18个月期限与范围（不含利息停窝工）、以审计为准逾期、质保金返还与擅自使用质量责任",
        triggers=(
            "优先受偿权", "放弃优先受偿", "审计结论", "审计结果", "财政评审", "质量保证金",
            "质保金", "缺陷责任期", "擅自使用", "未经竣工验收", "停窝工", "固定总价",
            "垫资", "实际施工人", "农民工工资", "工程造价鉴定",
        ),
        query_template="建设工程施工合同优先受偿权放弃限制效力与范围期限、审计结算条款、质量保证金返还及擅自使用质量责任",
        extra_law_ids=(
            "construction-contract-interpretation-2026-2",
            "construction-contract-interpretation-2020-1",
        ),
        extra_chapters=("建设工程合同",),
    ),
    ClauseIssueRule(
        clause_type="force_majeure_change",
        intent_label="不可抗力与情势变更条款审查",
        risk_focus="不可抗力通知与免责范围、政策调整或主要材料价格异常波动构成情势变更的调价或解除规则",
        triggers=(
            "不可抗力", "情势变更", "价格波动", "材料涨价", "政策调整", "异常变动",
            "商业风险", "概不调整价款", "不予调价", "人工费", "主要建筑材料",
        ),
        query_template="{contract_label}不可抗力免责范围与情势变更请求重新协商变更或解除合同的适用规则",
        extra_law_ids=("civil-code-contract-general-interpretation-2023",),
        extra_chapters=("合同的履行", "违约责任"),
    ),
    ClauseIssueRule(
        clause_type="sale_delivery_quality",
        intent_label="买卖交付、检验期与所有权保留审查",
        risk_focus="标的物交付与风险转移、质量检验期间与二年最长合理期限、所有权保留登记与取回权、发票凭证效力",
        triggers=(
            "交付", "风险转移", "风险负担", "质量异议", "检验期间", "质量保证期",
            "所有权保留", "取回标的物", "送货单", "增值税专用发票", "分期付款", "试用",
        ),
        query_template="买卖合同标的物交付风险负担、质量检验期间、所有权保留及发票交付付款凭证认定规则",
        extra_law_ids=("sale-contract-interpretation-2020",),
        extra_chapters=("买卖合同",),
    ),
    ClauseIssueRule(
        clause_type="lease_decoration_sublease",
        intent_label="房屋租赁装修、转租与优先购买权审查",
        risk_focus="附合/未附合装修物归属与补偿、未经同意装修扩建责任、转租与次承租人腾房、买卖不破租赁与优先购买权",
        triggers=(
            "装饰装修", "装修物", "无偿归出租人", "附合", "扩建", "转租", "次承租人",
            "腾房", "占有使用费", "优先购买权", "买卖不破租赁", "一房数租", "房屋所有权变动",
        ),
        query_template="城镇房屋租赁合同装饰装修物处理补偿、转租与次承租人责任、买卖不破租赁及承租人优先购买权规则",
        extra_law_ids=("housing-rental-contract-interpretation-2020",),
        extra_chapters=("租赁合同",),
    ),
    ClauseIssueRule(
        clause_type="financial_leasing_terms",
        intent_label="融资租赁法律关系与取回清算审查",
        risk_focus="售后回租与融资租赁关系认定、欠付租金解除条件、租赁物取回与价值清算、名义货价",
        triggers=(
            "融资租赁", "售后回租", "租赁物", "欠付租金", "名义货价", "留购", "取回租赁物",
        ),
        query_template="融资租赁与售后回租法律关系认定、欠付租金解除合同条件及租赁物取回价值清算规则",
        extra_law_ids=("financial-leasing-contract-interpretation-2020",),
        extra_chapters=("融资租赁合同",),
    ),
    ClauseIssueRule(
        clause_type="tech_ip_ownership",
        intent_label="技术成果归属与垄断限制条款审查",
        risk_focus="职务技术成果归属、后续改进分享、非法垄断技术合同无效、专利实施许可范围与技术秘密保密",
        triggers=(
            "技术成果", "职务技术成果", "后续改进", "技术秘密", "商业秘密", "独占实施许可",
            "排他实施许可", "非法垄断技术", "专利申请权", "知识产权归属", "禁止改进", "限制研发",
        ),
        query_template="技术合同技术成果与后续改进权属、非法垄断技术无效情形及专利实施许可与技术秘密保护规则",
        extra_law_ids=("technology-contract-interpretation-2020",),
        extra_chapters=("技术合同",),
    ),
    ClauseIssueRule(
        clause_type="setoff_assignment_third_party",
        intent_label="债权转让、债务加入、抵销与以物抵债审查",
        risk_focus="禁止债权转让约定对抗效力、债务加入认定、以物抵债协议及流押禁止、法定抵销与代位权",
        triggers=(
            "债权转让", "不得转让债权", "债务加入", "债务转移", "以物抵债", "抵债",
            "法定抵销", "抵销", "代位权", "第三人代为履行", "清偿抵充",
        ),
        query_template="债权转让限制效力、债务加入认定、以物抵债协议效力、法定抵销及债权人代位权适用规则",
        extra_law_ids=(
            "civil-code-contract-general-interpretation-2023",
            "civil-code-security-system-interpretation-2020",
        ),
        extra_chapters=("合同的保全", "合同的变更和转让", "合同的权利义务终止"),
    ),
    ClauseIssueRule(
        clause_type="agency_representation",
        intent_label="越权代表、无权代理与表见代理审查",
        risk_focus="法定代表人越权担保/签约、工作人员超越职权、公章效力、表见代理与无权代理追认",
        triggers=(
            "法定代表人", "越权代表", "超越职权", "表见代理", "无权代理", "公章",
            "印章", "自己代理", "双方代理", "转委托", "追认",
        ),
        query_template="法定代表人越权代表、工作人员超越职权、公章效力、无权代理及表见代理合同效力认定规则",
        extra_law_ids=(
            "civil-code-contract-general-interpretation-2023",
            "civil-code-security-system-interpretation-2020",
        ),
        extra_chapters=("代理", "合同的效力"),
    ),
    ClauseIssueRule(
        clause_type="security_guarantee_collateral",
        intent_label="担保效力、保证责任与担保物权审查",
        risk_focus="公司对外担保决议与越权担保、担保独立性无效与过错赔偿比例、一般/连带保证与保证期间、抵押质押登记与流押让与担保、差额补足与债务加入区分",
        triggers=(
            "担保合同", "对外担保", "越权担保", "一般保证", "连带责任保证", "保证期间",
            "保证责任", "最高额担保", "最高额抵押", "最高额保证", "反担保", "抵押登记",
            "抵押预告登记", "质押", "应收账款质押", "留置权", "差额补足", "流动性支持",
            "增信措施", "让与担保", "保证金账户", "担保独立性",
        ),
        query_template="担保合同效力与无效过错赔偿、公司越权对外担保决议审查、保证方式与保证期间、担保物权及非典型担保适用规则",
        extra_law_ids=(
            "civil-code-security-system-interpretation-2020",
            "civil-code-contract-general-interpretation-2023",
        ),
        extra_chapters=("保证合同", "担保物权", "抵押权", "质权"),
    ),
    ClauseIssueRule(
        clause_type="preliminary_contract",
        intent_label="预约合同认定与违约赔偿审查",
        risk_focus="认购书/意向书/备忘录是否构成预约合同、拒绝订立本约的违约认定及交易机会损失赔偿",
        triggers=(
            "预约合同", "认购书", "订购书", "预订书", "意向书", "备忘录", "正式合同", "本约",
        ),
        query_template="预约合同与意向书认定标准及违反预约合同拒签正式合同的违约赔偿责任规则",
        extra_law_ids=("civil-code-contract-general-interpretation-2023",),
        extra_chapters=("合同的订立",),
    ),
)

_CLAUSE_STRUCTURAL_SIGNALS = (
    "甲方", "乙方", "丙方", "发包人", "承包人", "出租人", "承租人", "出卖人", "买受人",
    "本合同", "本协议", "如下条款", "概不负责", "应当承担", "有权单方", "须向对方支付",
)

_LLM_SYSTEM_PROMPT = """你是一名资深的中国民商法与合同审查法务专家。
请将用户输入的合同条款或复杂法律问题，拆解为 1~4 个高精准度、聚焦具体法律争议点的检索子问题，用于检索《中华人民共和国民法典》及配套合同司法解释。

严格输出 JSON 对象，格式如下：
{
  "contract_type": "sale|housing_rental|construction|financial_leasing|technology|security|general",
  "sub_queries": [
    {
      "query_text": "聚焦法律要件与法条术语的中文检索问句（20~55字）",
      "clause_type": "英文蛇形标识，如 liquidated_damages / standard_clause_exemption",
      "risk_focus": "该子问题对应的合法性或风险审查要点（简短）",
      "keywords": ["关键法条术语1", "关键法条术语2"]
    }
  ]
}
要求：
1. 去除甲乙方名称、具体金额、日期等无关噪声，提炼核心法律关系与争议点。
2. 如果条款同时包含多个风险维度（如高额违约金 + 免责格式条款 + 单方解除），拆分成独立子问题；最多 4 个。
3. 只输出合法 JSON，不要输出额外解释。"""


def normalize_contract_type(raw: str | None) -> str | None:
    if not raw:
        return None
    val = raw.strip().lower()
    for canonical, profile in CONTRACT_TYPE_PROFILES.items():
        if val == canonical or val in [a.lower() for a in profile["aliases"]]:
            return canonical
    return None


def detect_contract_type(text: str, explicit_contract_type: str | None = None) -> str | None:
    normalized = normalize_contract_type(explicit_contract_type)
    if normalized:
        return normalized
    best_type: str | None = None
    best_hits = 0
    for ctype, profile in CONTRACT_TYPE_PROFILES.items():
        if ctype == "general":
            continue
        hits = sum(1 for kw in profile["triggers"] if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_type = ctype
    return best_type


def clean_clause_text(text: str) -> str:
    """Remove noisy contract placeholders, amounts, dates, and clause numbering prefixes."""
    s = text.strip()
    # Normalize whitespace
    s = re.sub(r"[\r\t]+", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    # Remove leading clause header like "第十二条 违约责任：" or "12.1 "
    s = re.sub(r"^(?:第[一二三四五六七八九十百千\d]+条|\d+(?:\.\d+)*)\s*[、.．:：]?\s*", "", s)
    # Remove underscores / blank fill-ins
    s = re.sub(r"[_＿]{2,}", " ", s)
    # Compress explicit calendar dates and large monetary strings that hurt BM25
    # NOTE: avoid "约定金额" because its substring "定金" falsely triggers deposit rules!
    s = re.sub(r"\d{4}年\d{1,2}月\d{1,2}日", "某日期", s)
    s = re.sub(r"(?:人民币)?\s*\d[\d,]*(?:\.\d+)?\s*(?:万元|元|美元|USD|RMB)", "某价款", s)
    # Collapse redundant spaces
    s = re.sub(r"[ ]{2,}", " ", s)
    return s.strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"[。；;\n]+", text)
    return [p.strip() for p in parts if p.strip()]


class QueryAdapter:
    """Adapts short QA queries or long contract review clauses into structured retrieval SubQueries."""

    def __init__(
        self,
        *,
        clause_length_threshold: int = 65,
        max_sub_queries: int = 4,
        chat_provider: LLMChatProvider | None = None,
        use_llm: bool = False,
    ) -> None:
        self.clause_length_threshold = clause_length_threshold
        self.max_sub_queries = max(1, int(max_sub_queries))
        self.chat_provider = chat_provider
        self.use_llm = bool(use_llm and chat_provider is not None)

    def detect_mode(
        self,
        text: str,
        *,
        mode: str = "auto",
        clause_type: str | None = None,
    ) -> str:
        if mode in {"qa", "contract_clause"}:
            return mode
        if clause_type:
            return "contract_clause"
        stripped = text.strip()
        signal_hits = sum(1 for sig in _CLAUSE_STRUCTURAL_SIGNALS if sig in stripped)
        has_question_mark = ("？" in stripped or "?" in stripped) and len(stripped) < self.clause_length_threshold
        if has_question_mark and signal_hits < 2:
            return "qa"
        if len(stripped) >= self.clause_length_threshold and (
            signal_hits >= 1 or stripped.count("。") >= 2 or stripped.count("；") >= 2
        ):
            return "contract_clause"
        if signal_hits >= 2 and ("？" not in stripped and "?" not in stripped):
            return "contract_clause"
        return "qa"

    def adapt(
        self,
        text: str,
        *,
        mode: str = "auto",
        contract_type: str | None = None,
        clause_type: str | None = None,
        enable_adapter: bool = True,
    ) -> AdaptedQuery:
        raw = text.strip()
        resolved_contract_type = detect_contract_type(raw, contract_type)
        resolved_mode = self.detect_mode(raw, mode=mode, clause_type=clause_type) if enable_adapter else "qa"

        if not enable_adapter or resolved_mode == "qa":
            profile = CONTRACT_TYPE_PROFILES.get(resolved_contract_type or "general", CONTRACT_TYPE_PROFILES["general"])
            pref_laws = list(profile["preferred_law_ids"]) if resolved_contract_type else []
            pref_chaps = list(profile["preferred_chapters"]) if resolved_contract_type else []
            return AdaptedQuery(
                original_text=raw,
                mode="qa",
                adapter_backend="passthrough",
                cleaned_text=raw,
                contract_type=resolved_contract_type,
                detected_clause_types=[clause_type] if clause_type else [],
                sub_queries=[
                    SubQuery(
                        sub_query_id="sq_1",
                        query_text=raw,
                        intent_label="direct_qa",
                        clause_type=clause_type,
                        preferred_law_ids=pref_laws,
                        preferred_chapters=pref_chaps,
                        source_span=raw,
                    )
                ],
            )

        cleaned = clean_clause_text(raw)

        # Optional LLM decomposition with graceful fallback to heuristic
        if self.use_llm and self.chat_provider is not None:
            llm_result = self._adapt_with_llm(raw, cleaned, resolved_contract_type, clause_type)
            if llm_result is not None:
                return llm_result

        return self._adapt_heuristic(raw, cleaned, resolved_contract_type, clause_type)

    def _adapt_with_llm(
        self,
        raw: str,
        cleaned: str,
        contract_type: str | None,
        clause_type: str | None,
    ) -> AdaptedQuery | None:
        assert self.chat_provider is not None
        hint_parts = []
        if contract_type:
            hint_parts.append(f"合同类型提示：{CONTRACT_TYPE_PROFILES[contract_type]['label']}({contract_type})")
        if clause_type:
            hint_parts.append(f"条款类型提示：{clause_type}")
        user_prompt = ("\n".join(hint_parts) + "\n\n" if hint_parts else "") + f"待审查条款：\n{cleaned}"
        try:
            data = self.chat_provider.complete_json(_LLM_SYSTEM_PROMPT, user_prompt)
            raw_sqs = data.get("sub_queries") or []
            if not isinstance(raw_sqs, list) or not raw_sqs:
                return None
            ctype = normalize_contract_type(data.get("contract_type")) or contract_type
            profile = CONTRACT_TYPE_PROFILES.get(ctype or "general", CONTRACT_TYPE_PROFILES["general"])
            sub_queries: list[SubQuery] = []
            detected_types: list[str] = []
            for idx, item in enumerate(raw_sqs[: self.max_sub_queries], start=1):
                q_text = str(item.get("query_text", "")).strip()
                if not q_text:
                    continue
                ct = str(item.get("clause_type") or clause_type or "contract_clause").strip()
                detected_types.append(ct)
                kws = [str(k).strip() for k in (item.get("keywords") or []) if str(k).strip()]
                sub_queries.append(
                    SubQuery(
                        sub_query_id=f"sq_{idx}",
                        query_text=q_text,
                        intent_label=ct,
                        clause_type=ct,
                        risk_focus=str(item.get("risk_focus") or "").strip() or None,
                        preferred_law_ids=list(profile["preferred_law_ids"]) if ctype else [],
                        preferred_chapters=list(profile["preferred_chapters"]) if ctype else [],
                        keywords=kws,
                        source_span=cleaned[:120],
                    )
                )
            if not sub_queries:
                return None
            return AdaptedQuery(
                original_text=raw,
                mode="contract_clause",
                adapter_backend="llm",
                cleaned_text=cleaned,
                contract_type=ctype,
                detected_clause_types=list(dict.fromkeys(detected_types)),
                sub_queries=sub_queries,
            )
        except Exception:
            return None

    def _adapt_heuristic(
        self,
        raw: str,
        cleaned: str,
        contract_type: str | None,
        explicit_clause_type: str | None,
    ) -> AdaptedQuery:
        profile = CONTRACT_TYPE_PROFILES.get(contract_type or "general", CONTRACT_TYPE_PROFILES["general"])
        contract_label = profile["label"]
        sentences = split_sentences(cleaned) or [cleaned]

        scored_rules: list[tuple[int, ClauseIssueRule, list[str], list[str]]] = []
        special_pref_laws = {
            lid for lid in profile["preferred_law_ids"]
            if lid != "civil-code-contract-general-interpretation-2023"
        }
        for rule in CLAUSE_ISSUE_RULES:
            matched_kws = [kw for kw in rule.triggers if kw in cleaned]
            # Boost explicitly requested clause_type
            explicit_match = explicit_clause_type and (
                explicit_clause_type.lower() == rule.clause_type.lower()
                or explicit_clause_type in rule.intent_label
            )
            if not matched_kws and not explicit_match:
                continue
            matched_sents = [s for s in sentences if any(kw in s for kw in matched_kws)]
            domain_bonus = 2 if (special_pref_laws and set(rule.extra_law_ids) & special_pref_laws) else 0
            score = len(matched_kws) + domain_bonus + (5 if explicit_match else 0)
            scored_rules.append((score, rule, matched_kws, matched_sents))

        # Sort by match richness while keeping deterministic order
        scored_rules.sort(key=lambda x: -x[0])
        selected = scored_rules[: self.max_sub_queries]

        sub_queries: list[SubQuery] = []
        detected_types: list[str] = []

        for idx, (_, rule, matched_kws, matched_sents) in enumerate(selected, start=1):
            detected_types.append(rule.clause_type)
            base_q = rule.query_template.format(contract_label=contract_label)
            span = "；".join(matched_sents[:2]) if matched_sents else cleaned[:100]
            # Append concise matched keywords from the clause so BM25 & Rerank stay anchored to the clause facts
            kw_tail = "、".join(matched_kws[:5])
            full_q = f"{base_q}（涉及：{kw_tail}）" if kw_tail else base_q

            pref_laws = list(
                dict.fromkeys(
                    (list(profile["preferred_law_ids"]) if contract_type else [])
                    + list(rule.extra_law_ids)
                )
            )
            pref_chaps = list(
                dict.fromkeys(
                    (list(profile["preferred_chapters"]) if contract_type else [])
                    + list(rule.extra_chapters)
                )
            )
            sub_queries.append(
                SubQuery(
                    sub_query_id=f"sq_{idx}",
                    query_text=full_q,
                    intent_label=rule.intent_label,
                    clause_type=rule.clause_type,
                    risk_focus=rule.risk_focus,
                    preferred_law_ids=pref_laws,
                    preferred_chapters=pref_chaps,
                    keywords=matched_kws[:8],
                    source_span=span[:160],
                )
            )

        # Fallback if no predefined issue rule matched
        if not sub_queries:
            fallback_q = (
                f"{contract_label}条款合法性与违约效力审查：{cleaned[:120]}"
                if contract_type
                else cleaned[:140]
            )
            sub_queries.append(
                SubQuery(
                    sub_query_id="sq_1",
                    query_text=fallback_q,
                    intent_label=explicit_clause_type or "general_clause_review",
                    clause_type=explicit_clause_type or "general_clause_review",
                    risk_focus="核查合同条款合法性、效力边界及对应法定权利义务",
                    preferred_law_ids=list(profile["preferred_law_ids"]) if contract_type else [],
                    preferred_chapters=list(profile["preferred_chapters"]) if contract_type else [],
                    keywords=[],
                    source_span=cleaned[:160],
                )
            )
            if explicit_clause_type:
                detected_types.append(explicit_clause_type)

        return AdaptedQuery(
            original_text=raw,
            mode="contract_clause",
            adapter_backend="heuristic",
            cleaned_text=cleaned,
            contract_type=contract_type,
            detected_clause_types=list(dict.fromkeys(detected_types)),
            sub_queries=sub_queries,
        )
