# 合同问答 · Contract QA

> 面向中文合同纠纷场景的**法条检索 + Agentic RAG 法律问答**系统。
> 混合检索（BM25 + 稠密向量 + RRF）、引用图扩展、交叉编码器精排，配合纯 Python 的**零幻觉引用核验器**，让每一条法条引用都能被逐字回溯。

本仓库目前是**后端与命令行形态**（检索引擎 + 问答引擎 + 评测）。Web API 与前端界面尚在规划中，见[项目状态](#项目状态)。

![1796881806478](image/README/1796881806478.png)

---

## 一、这个项目解决什么问题

中文法律问答最容易出错的不是「答得不好」，而是**引错法条**：

- 引用了一条不存在的条文号；
- 引用对了条文，但「原文摘录」是模型自己编的；
- 新旧司法解释并存时，引用了已经失效的那一部；
- 只召回了主条文，漏掉与之配对的解释条文，导致结论片面。
- 模型回答时正文仅简要引用条号无法显示全文。

本项目的做法是：**先把法条找对，再让模型在封闭证据池里作答，最后用确定性代码逐条核验**。核验不通过会触发模型的重新查证与自动修正。同时通过前端将agent收集的法条进行高亮，允许点击正文引用的简要条号，右侧显示法条原文内容。

## 二、核心特性

**检索侧（`src/retrieval/`）**

| 阶段           | 内容                                            |
| :------------- | :---------------------------------------------- |
| Query Adapter  | 长条款/口语化问题拆分为多个子查询，挂载领域先验 |
| Stage 0 Router | 判断法律领域、优先法源与章节，输出软加权先验    |
| Stage 1 Hybrid | BM25 稀疏检索 + 稠密向量检索，RRF 融合          |
| Stage 2 Graph  | 交叉引用图双向 1-Hop 扩展 + 2-Hop 引用闭包      |
| Stage 3 Rerank | 交叉编码器精排 + 主辅条文配对保护 + 前后条保护  |

- **多子查询动态融合**：多个子查询的候选池按共识度合并，非简单拼接。
- **引用图扩展**：基于 `legal_cross_refs` 的 4 类边（显式引用 / 司法解释关联 / 前条引用 / 主题级关联）做双向扩展，把「民法典第 X 条 + 对应司法解释第 Y 条」成对召回。
- **新旧解释冲突警示**：同时命中新旧建设工程施工合同解释时显式提示以 2026 年《建工解释（二）》为准。

**问答侧（`src/qa/`）**

- **Agentic 工具调用**：DeepSeek 通过 function calling 自主决定检索什么、检索几轮，每轮结果进入动态证据池（`EvidencePool`）。
- **双轨输出**：证据池为空时走自然对话轨（问候、追问、超范围拒答）；有证据时走结构化法律问答轨（结论 / 分析 / 依据 / 风险提示四字段流式输出）。
- **零幻觉核验器**（`src/qa/verifier.py`，纯规则、无 LLM）：校验证据编号是否存在、引用条号是否与卡片一致、逐字摘录是否真的出现在法条原文中、正文内联的《法名》第 X 条是否都在本轮证据池内。
- **自动修正**：核验失败自动回炉重查，最多可配 N 次重试。
- **流式与可观测**：思考过程、工具调用、新增证据、核验报告全程流式输出，支持标准 SSE 帧。

**数据侧（`scripts/`）**

- `import_judicial_interpretations.py`：司法解释 Markdown → 结构化入库，含交叉引用字符偏移计算。
- `clean_dirty_articles.py`：清洗注释污染、Markdown 列表语法、章节标题泄漏，并同步重算全部字符偏移。
- `dedup_refs_and_fill_chapters.py`：交叉引用去重、补齐章节路径。
- 所有改库脚本均为 **dry-run 默认**，`--apply` 前自动做原子备份，并输出审计报告。

## 三、数据现状

内置 SQLite 数据库 `data/legal_sources_civil_code.sqlite`：

| 项         |                                                                   数量 |
| :--------- | ---------------------------------------------------------------------: |
| 法源文件   |                                    9 部（民法典 + 8 部最高法司法解释） |
| 法条版本   |                                                               1,579 条 |
| 交叉引用边 | 466 条（显式引用 77 / 司法解释关联 123 / 前条引用 9 / 主题级关联 257） |

司法解释原文（Markdown 源文件）保留在 `data/legal_sources/interpretations/`，可追溯每一条入库条文的出处。

## 四、目录结构

```
.
├── config/                       # 检索配置、术语词典、条文映射表
│   ├── retrieval_config.json     # 全流程开关、权重、Top-K
│   ├── legal_terms_dict.txt      # 法律领域分词补充词典
│   └── *.json                    # 司法解释与隐式关联映射
├── data/
│   ├── legal_sources_civil_code.sqlite   # 法条主库（随仓库分发）
│   └── legal_sources/interpretations/    # 司法解释 Markdown 源文件
├── docs/                         # 司法解释入库实施规划
├── eval/
│   ├── legal_retrieval_eval.jsonl        # 25 题四类评测集
│   └── reports/                          # 消融实验报告（Markdown + JSON）
├── scripts/
│   ├── qa_mvp_cli.py             # ★ 法律问答 CLI（流式 / SSE / JSON）
│   ├── query_cli.py              # ★ 纯检索 CLI（问答 & 合同条款两种模式）
│   ├── run_ablation_eval.py      # 5 组消融评测
│   ├── build_retrieval_indexes.py# 构建离线检索索引
│   └── import_*.py, clean_*.py   # 数据入库与清洗
├── src/
│   ├── retrieval/                # 检索引擎（router/hybrid/graph/rerank）
│   └── qa/                       # 问答引擎（generator/tools/verifier/history）
├── tests/                        # 45 个用例，全部离线可跑
└── requirements.txt
```

## 五、快速开始

### 1. 环境

Python 3.10+。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置密钥

```bash
cp .env.example .env
```

```ini
DASHSCOPE_API_KEY=sk-...   # 阿里云百炼：文本嵌入 + 重排
DEEPSEEK_API_KEY=sk-...    # DeepSeek：问答生成
```

`.env` 已被 `.gitignore` 忽略，不会进入版本库。

### 3. 构建检索索引（可选但推荐）

仓库**不包含**预构建的索引（`data/indexes/`），需要本地生成一次：

```bash
# 先验证两个 API 是否连通（各发 1 次极小请求）
python scripts/build_retrieval_indexes.py --check-api

# 首次全量构建：为 1,579 条法条生成 1024 维向量
python scripts/build_retrieval_indexes.py

# 法条有增改时，只重算变动部分
python scripts/build_retrieval_indexes.py --incremental
```

> 不构建索引也能跑：`LegalRetrievalPipeline` 检测到 `data/indexes/articles_meta.json` 缺失时，会退化为在内存中直接从 SQLite 建索引，只是启动更慢、且需要对全部法条调用一次嵌入接口。

### 4. 运行

```bash
# 法律问答（流式输出思考过程、查证轨迹、核验报告）
python scripts/qa_mvp_cli.py --query "民法典第585条违约金过高的认定标准是什么？"

# 交互模式
python scripts/qa_mvp_cli.py -i

# 查看最近 5 条历史问答
python scripts/qa_mvp_cli.py --recent 5

# 标准 SSE 事件流（便于对接前端）
python scripts/qa_mvp_cli.py --sse --query "..."
```

```bash
# 只做检索，并打印完整阶段 trace
python scripts/query_cli.py --query "租房押金不退怎么办" --trace

# 合同条款合法性检查
python scripts/query_cli.py --mode contract_clause --clause-file clause.txt
```

### 5. 无 API Key 的离线冒烟测试

配置 `DASHSCOPE_API_KEY`/`DEEPSEEK_API_KEY` 之前，可以先用离线模式验证链路是否通：
离线模式用确定性哈希向量替代真实嵌入，用模板生成器替代真实模型，**不代表真实检索与回答质量**。

```bash
python scripts/qa_mvp_cli.py --offline --query "试运行"
python scripts/query_cli.py --offline --query "试运行" --trace
```

## 六、评测结果

评测集：`eval/legal_retrieval_eval.jsonl`，共 25 题，分四类——A 精确条号与术语（3）/ B 口语化实务场景（5）/ C 跨条文·司法解释联动（7）/ D 六大有名合同痛点（10）。生产截断 Top-8。

| 实验组                          |  Pool-Recall  |    Recall@8    |    Primary@8    |      NDCG@8      |   Pair-Hit@8   | 平均耗时 |
| :------------------------------ | :------------: | :-------------: | :-------------: | :--------------: | :------------: | -------: |
| Exp 0 BM25-Only                 |     69.9%     |      66.9%      |      52.0%      |      0.4677      |     48.0%     |   3.5 ms |
| Exp 1 Baseline-Dense            |     93.1%     |      92.1%      |      86.0%      |      0.6755      |     88.0%     |  1189 ms |
| Exp 2 Hybrid-RRF                |     93.9%     |      82.9%      |      72.0%      |      0.6063      |     68.0%     |  1193 ms |
| Exp 3 +Graph                    | **100%** |      82.9%      |      72.0%      |      0.6063      |     68.0%     |  1194 ms |
| **Exp 4 +Rerank+Pairing** | **100%** | **99.2%** | **98.0%** | **0.7712** | **100%** |  2479 ms |

最终版相对纯向量基线：Pool-Recall **+6.9 pp**、Recall@8 **+7.1 pp**、Pair-Hit@8 **+12.0 pp**、NDCG@8 **+0.0957**。

两点值得注意的发现：

- **RRF 单用会掉点**（Exp 2 的 Recall@8 低于纯稠密 Exp 1），说明加权融合不能替代精排；图扩展把候选池召回补到 100%，但排序质量要等 Exp 4 的精排才兑现。
- **Pair-Hit@8 从 68% 拉到 100%**，主要归功于主辅条文配对保护和前后条保护——这正是「民法典条文 + 司法解释条文」必须成对出现的场景。

完整报告见 `eval/reports/ablation_report_latest.md`。

```bash
python scripts/run_ablation_eval.py            # 复现（需要 API Key）
python scripts/run_ablation_eval.py --offline  # 离线冒烟
```

## 七、测试

45 个用例，全部离线运行，不触发任何网络请求：

```bash
python -m unittest discover -s tests -v
```

覆盖：上下文构建与排序、引用抽取、核验器的误对齐识别、旧新解释冲突警示、离线 CLI 全流程、历史记录读写、检索核心（路由、RRF、图扩展、配对保护）。

## 八、项目状态

- [X] 法条库建设与数据清洗流水线
- [X] 四阶段检索引擎 + 消融评测
- [X] Agentic RAG 问答 + 零幻觉引用核验
- [X] 命令行问答 / 检索 / SSE 事件流
- [ ] Web API 接口层（`src/api/`）
- [ ] 前端界面（`frontend/`，React + Vite）

历史问答记录写入 `logs/qa_history.jsonl`（本地，不入库）。

## 九、免责声明

本项目仅用于技术研究与工程实践，输出的法律分析**不构成法律意见**，不能替代执业律师的个案判断。法条数据以官方发布文本为准，使用前请自行核对时效性。

## 十、致谢

- 法条与司法解释文本来自公开渠道，版权归原发布机关。
- 嵌入与重排使用阿里云百炼 `qwen3.7-text-embedding` / `qwen3.7-text-rerank`；问答生成使用 DeepSeek。
