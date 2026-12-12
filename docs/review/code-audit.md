# Bale Knowledge 技术审查报告

本报告记录一次针对当前代码的静态审查：实现阶段评估、按严重度排序的缺陷清单、技术栈盘点、与上游 Agent 框架的集成契约，以及主流知识库设计的对照参考。所有结论基于源码与测试，不依赖运行中的外部服务。

> 后续的专项审查见 [drift-audit-2026-11-30.md](drift-audit-2026-11-30.md)：分层依赖、策略落地缺口与文档一致性。

> 状态更新（2026-12-02）：文中「可选 DashScope」「`EMBEDDING_PROVIDER` 二选一」等均为审查时状态；该外部 Embedding 分支及其 SDK 依赖已删除，生成端改为厂商无关的 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` 三项配置且默认留空。历史结论保留不改，当前口径见漂移报告修复记录 ⑩。

## 1. 审查范围与方法

- 审查对象：`backend/` 全部模块、`frontend/src/`、`tests/`、`docs/`、依赖与配置。
- 方法：逐文件静态阅读 + 契约交叉核对 + pytest 实测 + 语法编译检查。
- 测试基线（conda `multi-turn-task-agent`，Python 3.11.18）：
  ```
  conda run -n multi-turn-task-agent python -m pytest -q
  # 本次审查时 249 passed, 1 skipped（1 条 langchain-community 停用警告）
  ```
  `1 skipped` 是需真实 Milvus 的 smoke test，须显式开启。
  > 状态更新（2026-12-13）：后续删除旧门面与 manager 零调用职责（本报告修复记录 ⑧ 对应的测试迁移）后，全量测试当前为 **243 passed, 1 skipped**（-6 条门面/死方法专属用例，无覆盖损失，等价路径由服务层测试承接）。本文的 249 为审查当时快照，保留不改。
- 范围约定：本项目定位为功能闭环、可展示的原型；认证、多租户、ACL、异步 Worker、对象存储、容器化与 CI 等生产化能力暂缓，因此 P2-1 / P2-5 / P2-8 不做。

## 1.1 修复状态（本次审查后）

| 编号 | 状态 | 说明 |
|---|---|---|
| P0-2 | 已修复 | 按集合名隔离 store 缓存 + 锁，新增 2 项并发回归测试；该缓存现位于 `adapters/milvus.py` 的 `MilvusGateway`（2026-12-01 拆分后） |
| P1-1 | 已修复 | `filters` 翻译为带白名单/转义的 Milvus 表达式；共享契约测试补齐 filters 场景 |
| P1-3 | 已修复 | 入库注入稳定 `document_id`/`chunk_id`，HTTP 响应显式暴露定位字段 |
| P0-3 | 已消解 | 移除 HuggingFace 静默回退，`_init_embeddings` 改为失败直接抛错；默认本地 ollama（1024 维）、可选 DashScope，维度不匹配风险随回退路径删除而消解 |
| P1-2 | 已修复 | 生成/检索失败改为领域异常显式传播；五个 HTTP 端点统一返回 `success: false` + 500 + `error` 码 + 固定安全文案，未预期异常不回显 `str(exc)`；`database_info.error` 也改为固定文案；新增全端点失败契约测试 |
| P2-2 | 已修复 | `k` 在 HTTP 与 MCP 入口统一校验为 `1`–`20` 的整数，非整数或越界返回 400 |
| P2-3 | 已修复 | `max_results` 在 `RetrievalService.search_sync` 中真正截断；默认 20 与 `MAX_TOP_K` 一致，默认配置下为恒等操作，只有显式调小或评测侧放开候选数时才生效 |
| P2-4 | 已修复 | `classify_question()` 改为措辞启发式标签，只作展示，不参与检索决策 |
| P2-6 | 已修复 | 加载/切分/Embedding/写入失败抛 `IngestionError`：`IngestionService.ingest_file` 包装 `store.add` 的底层 SDK 异常（`KnowledgeError` 原样透传），不再吞异常返回空结果或原文；HTTP 层统一返回 `error: ingestion_failed` |
| P2-7 | 已修复 | 阈值可通过 `SIMILARITY_THRESHOLD` 配置（默认 0.5），非法值回退默认 |
| P2-9 | 已修复（提示词层） | 生成端改为只依据参考资料作答、资料不足时明确拒答；检索层仍无独立低分拒答策略 |
| P2-1 / P2-5 / P2-8 | 暂缓 | 集合名校验、client 复用与 timeout、前端 API 地址配置属生产化/运维项，当前阶段不做 |

## 2. 实现阶段评估

| 维度 | 完成度 | 依据 |
|---|---|---|
| 工程结构 | 约 70% | 领域/服务/适配器/存储分层、`Protocol` 端口、组合根注入、契约测试、Fake、兼容门面、技术文档 |
| RAG 能力 | 约 50% | 单路向量检索 + 可配置阈值（默认 0.5）+ 可选低分拒答（默认关闭，实验证明无收益）；评测侧完成混合召回、拒答策略、交叉编码器重排、查询改写四组对照实验，均未上生产；生成端严格依据资料作答；生产侧无 rerank / 查询改写 / 忠实度评测 |
| 集成能力 | 内置工具 + MCP 双路径已打通 | `Retriever` 契约同时被 harness 内置只读 HTTP 工具与只读 MCP server 消费；两者端到端验证通过 |

**定性**：架构完善的朴素 RAG 原型。功能闭环（上传→切分→Embedding→Milvus→检索→带来源回答）可用，算法仍处于入门阶段，生产化能力（认证、幂等、版本、异步 worker）基本空白。

## 3. 代码审查发现

带 `📄` 的是文档已声明的边界，此处仅作索引。其余为本次新发现。

### P0 — 影响正确性与集成

**P0-2 · 多集合并发竞态（并发正确性）**
- `vector_db_manager.py`（已删除，现为 `adapters/milvus.py`）用单个 `self.vectorstore` + `self.collection_name` 表示"当前集合"。
- `add_documents_to_db` 与 `search` 在目标集合与当前集合不同时会重新加载并覆写这两个实例字段。
- Flask 默认多线程，两个并发请求操作不同 `collection_name` 会互相踩踏，可能把数据写入错误集合或从错误集合返回结果，且无日志。
- 已修复：按集合名缓存 store（`_stores` + 锁），默认集合名不再被写入操作改写，`vectorstore` 保留为兼容属性。

**P0-3 · Embedding 回退维度灾难（运行时崩溃风险）· 已消解**
- `_init_embeddings` 在 DashScope 失败时静默切到 `all-MiniLM-L6-v2`（384 维），默认 `text-embedding-v1` 为 1024 维。
- 集合已按 1024 维建立时，回退后写入/检索会因维度不匹配失败；启动阶段"回退成功"掩盖故障，延迟到首次读写才暴露。
- 修复方向：回退时拒绝启动，或写入/检索前校验维度并快速失败。
- **实际状态**：已移除 HuggingFace 静默回退；`_init_embeddings` 改为按 `EMBEDDING_PROVIDER` 初始化（默认本地 ollama `qwen3-embedding:0.6b`，1024 维；可选 dashscope），任一失败直接抛错而非降级到外网模型，维度不匹配风险随回退路径删除而消解。

### P1 — 契约与测试一致性

**P1-1 · `filters` 契约分歧被测试盲区掩盖**
- 领域协议 `Retriever.search(filters=...)` 与 `FakeRetriever` 支持 metadata 等值过滤。
- 真实 `RetrievalService.search_sync` 遇非空 `filters` 直接抛 `NotImplementedError`；可用的是另一个参数 `filter_expression`。
- 共享契约测试只覆盖 namespace / top_k / order / 空结果，未覆盖 filters。
- 已修复：`filters` 等值条件翻译为 Milvus 表达式（字段白名单 + 值转义），与 Fake 语义对齐；契约测试补齐该场景。

**P1-2 · 生成错误被包装成成功响应**
- `GenerationService.answer` 捕获所有异常，返回 `question_type="错误"` 的 `Answer`；API 一律返回 HTTP 200 + `success: true`。
- `OpenAICompatibleGenerator.generate` 又把生成异常吞成友好文案，GenerationService 看不到失败。
- 后果：调用方只看 `success` 会把错误当答案。
- 已修复：新增 `domain/errors.py`（`KnowledgeError` / `RetrievalError` / `GenerationError`，带 `code` 与安全 `message`，原始异常存 `cause` 只进日志）；生成器与生成服务不再吞异常，成功才返回 `Answer`；`/query` 把领域异常映射为 `success: false` + `error` 类别码 + HTTP 500，未预期异常归一化为 `internal_error` 且不回显 `str(exc)`；错误响应不含 `answer` / `sources`；前端 catch 分支展示后端 `message`。契约测试覆盖成功、三类失败、参数与非 JSON 请求。
- 后续收敛（漂移审查后）：`/search`、`/collection_info`、`/clear_collection` 原先仍回显 `f'...失败: {str(e)}'` 且用非 silent `get_json()`；现由 `api_integration.failure_response()` 统一五个端点口径，`get_json(silent=True)` + JSON 对象校验覆盖所有 POST 端点；`get_database_info()` 统计失败时写入 200 响应的 `database_info.error = str(e)` 也改为固定文案。新增 `tests/test_api_errors.py` 覆盖全端点异常归一化、领域异常类别码、非法请求体与统计文案去敏。

**P1-3 · 引用只有文件名，没有可定位坐标**
- `SearchHit` 定义了 `chunk_id` / `document_id`，`MilvusVectorStore._to_hit` 从 metadata 读取。
- 入库时 `Chunk.metadata` 来自 `LegacyDocumentProcessor`，直接透传 loader 的 metadata（通常只有 `source` / `page`），从未注入 `chunk_id`。
- 已修复：`LegacyDocumentProcessor` 在切分后注入稳定 `document_id` / `chunk_id`，HTTP 响应顶层显式暴露 `source` / `chunk_id` / `document_id` / `page`。

### P2 — 健壮性与工程细节

| 编号 | 发现 | 状态 | 位置 |
|---|---|---|---|
| P2-1 | `collection_name` 未校验直接作为 Milvus 集合名，叠加无认证的 `clear_collection` | 暂缓（生产化） | `api_integration.py` |
| P2-2 | `k` 来自 JSON 无范围校验，负值/超大值透传 Milvus | 已修复 | `api_integration.py` |
| P2-3 | `max_results=10` 定义后从未用于结果截断 | 已修复；默认 20 与 `MAX_TOP_K` 对齐，默认配置下为恒等操作，显式调小才截断 | `services/retrieval.py` |
| P2-4 | `classify_question()` 恒返回"通用查询"，是占位 stub | 已修复 | `services/generation.py` |
| P2-5 | 每次生成都新建 OpenAI client，无 timeout / max_tokens，`temperature=0.7` 偏高 | 暂缓（生产化） | `adapters/openai_generator.py` |
| P2-6 | `load_document` / `get_embedding` 吞异常返回空列表，`split_documents` 吞异常返回原文 | 已修复；`get_embedding` 因零调用方已于 2026-12-01 删除；加载/切分现位于 `adapters/documents.py` | `adapters/documents.py` |
| P2-7 | 相似度 0.5 为硬编码硬过滤阈值，未按 embedding 模型校准 📄 | 已修复（可配置，默认不变） | `services/retrieval.py` |
| P2-8 | 前端 API Base 硬编码 `localhost:5000` 📄 | 暂缓（生产化） | `RagChat.vue` |
| P2-9 | 系统提示允许"资料不足时用通用知识回答"，非严格知识库限定模式 📄 | 已修复（提示词层） | `openai_generator.py` |

## 4. 技术栈盘点

**已实现**：Flask Blueprint + Vue 3/Vite；Milvus + pymilvus 向量检索与多集合管理；DashScope / OpenAI 兼容客户端 + Embedding；PDF/DOCX/XLSX 解析 + LangChain 切分；等值 metadata 过滤；块/文档级引用定位；DDD 分层 + Protocol 端口 + 组合根依赖注入；只读 MCP server（`FastMCP`，单一 `search_knowledge` 工具）；pytest 契约测试 + Fake 适配器 + 兼容门面。

**评测基础设施**：已有 golden set 评测框架（`eval/`），含 **49 块合成语料、42 条五类标注问题**（factual 12 / identifier 7 / comparison 7 / paraphrase 8 / unanswerable 8），支持 Recall@k/MRR/nDCG/拒答准确率与阈值扫描，并提供拒答策略对比（`eval/policies.py`）。三个后端各有一份基线：离线词法（@0.0 Recall 0.941 / 拒答 0.810）、milvus-lite + 本地 ollama 真实向量（@0.5 Recall 0.882 / 拒答 **0.952**）、词法 + 向量 RRF（@0.50–0.90 Recall **0.956** / 拒答 0.857）；三者各有一份叠加 `Qwen3-Reranker-0.6B` 重排的对照报告，另有四组查询改写对照（`eval/query_rewrite.py`，汇总与复现命令见 `eval/reports/query-rewrite.md`）。

四组对照实验的结论：

1. **混合召回**：语料扩容到 49 块后天花板消失，融合出现可测召回提升（+0.074）且阈值区间更宽，但拒答准确率下降 0.095 —— 融合放大了「超纲问题也能凑出高分命中」。按「验证有效才上生产」的约定未上移（`eval/reports/hybrid-comparison.md`）。
2. **低分拒答**：固定阈值 0.50，比较「不拒答 / 仅阈值 / 阈值+top1 底线」。加底线只降低有效召回、不改善拒答：漏出去的 2 条超纲问题 top1 为 0.635/0.659，而漏召的可回答问题 top1 高达 0.698，**分数区间重叠**，说明 COSINE 衡量的是「像不像」而非「能不能答」。因此 `ABSTAIN_MIN_SCORE` 能力保留、默认关闭（`eval/reports/abstain-policy.md`）。
3. **交叉编码器重排**：`Qwen3-Reranker-0.6B` 对 20 条候选做 query-document 联合打分。同为不过滤时 MRR 0.819→0.887、nDCG 0.837→0.891，排序收益确定；同拒答准确率（0.952）下超纲拒答 0.750→0.875、有效召回 0.882→0.899，属边际改善。20 候选单次 265 ms（4060 bf16）、模型 1.2 GB，且重排后 hybrid 与单路结果重合（RRF 的多样性收益被吸收），因此同样只保留在评测侧（`eval/reports/rerank-comparison.md`）。

4. **查询改写**：四条可回答漏召里 2 条是典型口语化 paraphrase。用本地 `qwen2.5:7b` 对比零样本改写、术语感知改写、HyDE、语料派生术语扩展四种探测，前三者无法补出语料专有表述、第四种会同步抬高超纲问题分数；最终只保留「语料片段接地的在线改写」与「逐要点 doc2query 伪问题扩索引」两条接地路线。四组配置（`baseline` / `llm` / `doc2query` / `both`）实测：叠加后 4 条漏召全中、Recall 0.985，但所有改写都把 COSINE 分数整体上移，阈值 0.50 失效；LLM 改写救回 `p002`/`p008` 两条口语化问法，拒答准确率天花板却只有 0.857（基线 0.952）；doc2query MRR +0.059、nDCG +0.044，阈值重扫到 0.60 后拒答 0.929，是唯一净收益为正的方案。按「验证有效才上生产」约定全部只留评测侧（`eval/reports/query-rewrite.md`）。

**未实现（生产侧）**：BM25 + 向量 + RRF 多路召回（评测侧已有对照实验）；Cross-Encoder 级联重排（评测侧已验证排序收益与成本，尚未接生产）；查询改写（评测侧已有对照实验，doc2query 为候选上移方案，需同步重扫阈值）；忠实度评测。检索层低分拒答已实现但默认关闭。生成端提示词已要求严格依据参考资料作答。

## 5. 与上游 Agent 的集成契约

检索能力通过 `domain/retriever.py` 的 `Retriever` 协议暴露，并由上游 harness 以内置工具方式消费，已端到端验证。

**已实现：内置 Tool**。harness 侧 `SearchKnowledgeTool`（`agent/tools/knowledge_search.py`）以只读 HTTP 调本项目的 `/api/vector/search`，把 `SearchHit` 的 `source#chunk_id`、`score` 和文本格式化为带坐标的上下文，注册进 ToolRegistry。工具为 `side_effect="read"`、`concurrency_safe=True`。通过 `BALE_KNOWLEDGE_URL` 配置服务地址，`BALE_KNOWLEDGE_COLLECTION` 配置默认集合；CLI 的 `run`/`chat` 与 HTTP 入口均已接线。端到端链路已用真实 ollama embedding + milvus-lite 验证：工具发出检索请求并返回带定位坐标的证据。

**已实现：只读 MCP server**。`backend/mcp_server.py` 用 `FastMCP` 只注册 `search_knowledge` 一个工具，注入同一份 `ServiceContainer.retrieval`，输出带 `source#chunk_id` / `score` 的证据文本。工具标注 `readOnlyHint=True`、`destructiveHint=False`、`idempotentHint=True`；参数校验与后端错误归一化为 MCP `isError`。支持 stdio（默认）/ streamable-http / sse，stdio 下所有日志写 stderr 并在初始化阶段重定向第三方 `print`，避免污染 JSON-RPC 通道。上游 harness 用现成 MCP 客户端零改动接入，配置 `read_only: true` 即获得 `side_effect="read"` 与免审批；**不**暴露 `query` / `upload` / `clear_collection`（避免双重生成与不可逆删库）。契约、启动与接线见 [`docs/mcp.md`](../mcp.md)。

端到端验证覆盖两条路径：harness MCP 客户端经 stdio 注册 `mcp_knowledge_search_knowledge` 并返回带坐标证据；ollama embedding + milvus-lite 的真实向量链路经 MCP 会话返回 `score=0.822` 的正确命中。MCP SDK 为可选依赖（`requirements-mcp.txt`），Flask 主应用不依赖它。

**集成红线**：生成交回 Agent Loop，知识库只做检索；检索结果按不可信输入的信任门禁处理；多集合状态必须先无状态化（P0-2）。

**双源上下文**：`repo_index` 索引当前 workspace 的代码与文本，回答"代码现在长什么样"；外部知识检索覆盖 ADR/PRD、外部 API 手册、runbook/postmortem、跨仓库规范、结构化数据等文档态知识。两者互补而非替代。

## 6. 主流知识库设计参考

2026 年同类系统的代表性定位：Dify（可视化编排平台）、RAGFlow（DeepDoc 深度文档解析）、FastGPT（企业多租户/QA 拆分）、AnythingLLM（本地优先/隐私）、WeKnora（BM25+向量+图谱三路 + 自维护 Wiki）。

共同演进方向：

1. **检索**：单路向量 → 双路混合（BM25+向量+RRF）→ 三路（+图谱）→ Cross-Encoder 精排。
2. **决策**：Retrieval Pipeline → Retrieval Decision System，先按问题类型路由（简单事实/精确编号/跨文档综合/实时信息/数据计算），再选 Traditional RAG / Keyword+Metadata / Agentic RAG / Tool。
3. **信任**：引用追溯到页码段落、Metadata 升为一等公民（部门/版本/生效时间/密级）、低分拒答。

本项目生产链路仍处于第 1 阶段（单路向量 + 可配置阈值），工程结构优于算法能力。评测侧已完成一次第 2 阶段对照实验：混合召回在宽阈值区间更稳健，但拒答准确率下降且受小样本天花板限制，按「验证有效才上生产」的约定暂不上移。

## 7. 复现与验证

```bash
conda run -n multi-turn-task-agent python -m pytest -q
conda run -n multi-turn-task-agent python -m pip check
```

真实 Milvus 集成：
```bash
MILVUS_INTEGRATION=1 conda run -n multi-turn-task-agent python -m pytest -q tests/test_milvus_smoke.py
```
