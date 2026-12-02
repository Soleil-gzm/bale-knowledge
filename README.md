# Bale Knowledge

Bale Knowledge 是一个基于 Flask、Vue、LangChain 和 Milvus 的文档检索问答项目。它支持文档上传、文本切分、向量化、相似度检索、带参考来源的生成回答，并提供可脱离 Web 框架使用的检索契约和应用服务。

当前版本已完成地基修复（多集合并发隔离、块/文档级引用坐标、结构化 `filters` 等值过滤）、golden set 评测框架与本地 ollama 真实向量基线、默认本地推理服务 Embedding（模型名可换）、厂商无关的生成端点配置、生成失败的显式错误契约，以及与上游 Agent harness 的内置只读工具 + 只读 MCP server 双路径集成。近期补齐了一组健壮性细节：`top_k` 边界校验（默认值统一由 `backend/domain/constants.py` 提供）、`max_results` 截断口径明确（默认等于 `MAX_TOP_K`，默认配置下不额外截断，显式调小才生效）、入库失败显式化、阈值可配置、问题标签启发式分类、严格依据参考资料作答的提示词，以及五个 HTTP 端点统一的错误响应去敏（不回显上游异常细节）。评测集已从 14 块/20 条扩到 49 块/42 条，并完成四组对照实验：词法 + 向量 RRF 融合（扩容后可测 +0.074 召回，但拒答准确率下降，暂不上移生产）、检索层低分拒答策略（分数区间重叠导致无收益，默认关闭）、Qwen3-Reranker 交叉编码器重排（MRR/nDCG 各 +0.06，拒答只算边际改善，同样未上移生产）、查询改写（LLM 在线改写救回 2 条口语化漏召但抬高整体分数、拒答失效；doc2query 索引扩展 MRR +0.059 且拒答仅 -0.023，为唯一净收益为正的方案；四组配置均未上移生产）。项目仍采用同步文档入库和单路向量检索，适合本地开发、协议集成和小规模知识库实验。

## 文档

- [文档索引](docs/README.md)：按目标选择阅读路径。
- [快速启动](docs/quickstart.md)：安装、环境变量、Milvus 检查与上传/检索/问答示例。
- [配置参考](docs/configuration.md)：配置优先级、环境变量、模型与集合约束。
- [API 参考](docs/api.md)：HTTP 路由、请求/响应字段、错误语义与 Python 接口。
- [只读 MCP server](docs/mcp.md)：工具契约、启动、harness 接线与信任边界。
- [架构设计](docs/architecture.md)：分层、领域契约、数据流与扩展点。
- [开发与测试](docs/development.md)：分层规则、测试矩阵与扩展方式。

## 核心特性

- **文档入库**：通过 multipart 上传文件，完成加载、递归切分、Embedding 和 Milvus 写入。
- **多格式加载**：TXT、MD、PDF、CSV 直接解析；DOCX/XLSX 由 `docx2txt` 与 `openpyxl` 抽取正文（默认依赖已包含）；旧版二进制 DOC/XLS 需另存为 OOXML 后上传。
- **向量检索**：Milvus 使用 COSINE 度量和 HNSW 索引，返回真实相似度分数，并按阈值过滤。
- **结构化过滤**：`RetrievalService` 支持等值 `filters`，翻译为带字段白名单与值转义的 Milvus 表达式（HTTP 接口暂未暴露，仅 Python 服务调用方可直接使用）。
- **生成问答**：通过 OpenAI-compatible API 生成回答，同时返回检索内容、元数据和分数。
- **独立检索契约**：`Retriever.search()` 和 `SearchHit` 不依赖 Flask、Milvus 或 LangChain，可供其他 Python 调用方使用。
- **只读 MCP server**：`python -m backend.mcp_server` 暴露单一 `search_knowledge` 工具，同一份检索服务可被任意 MCP 客户端复用；不暴露生成、上传与删除集合。
- **服务化分层**：Ingestion、Retrieval、Generation 和 Collection Service 与外部 SDK 适配器分离。
- **可测试性**：提供 `FakeRetriever`、共享异步契约测试、Service 测试和 Flask API 回归测试。
- **Vue 界面**：提供文档上传、集合选择、问答和参考来源展示。

## 当前功能边界

以下能力尚未实现，不应按现有功能依赖：

- SQL 元数据数据库、原始文件对象存储和文档版本管理。
- 异步 Ingest Worker、幂等键、任务租约和失败恢复。
- BM25、RRF、Neural Rerank 与查询改写的生产实现（评测侧已有 Milvus 原生 BM25 + 引擎内 RRF、Qwen3-Reranker 交叉编码器重排、LLM 在线改写 / doc2query 索引扩展四组对照实验，生产链路仍是单路向量）。
- 基于 ACL、密级或租户维度的授权级 Metadata Filter（等值 `filters` 已支持，见核心特性）。
- 标准化 Citation、TokenBudget、忠实度评测，以及基于交叉编码器 rerank 的拒答判据（低分阈值已被实验证明无效）。
- 用户认证、权限审批、多租户隔离和生产级 API 安全策略。
- FastAPI、Dockerfile、Docker Compose 和自动化前端测试。

生成端提示词已要求只依据【参考资料】回答、资料不足时明确拒答；但这是提示词层约束，不是检索层的硬保证，检索质量差时仍可能出现推测性表述。

## 技术栈

| 层 | 当前实现 |
|---|---|
| 语言 | Python，推荐 3.11 |
| 后端 | Flask 3.1.3、Flask-Cors 6.0.5 |
| 领域契约 | Python `dataclass`、`Protocol`、`asyncio` |
| 文档与切分 | LangChain Community/Core、RecursiveCharacterTextSplitter |
| 向量数据库 | Milvus，通过 `pymilvus==3.0.3` 和 `langchain-milvus==0.4.0` 访问 |
| Embedding | 默认本地推理服务（`qwen3-embedding:0.6b`，1024 维）；模型名可换，无外部 API 依赖 |
| 生成模型 | OpenAI SDK 3.58.0，兼容任意 OpenAI-style Base URL；端点/模型/凭据全由配置注入，不绑定厂商 |
| 协议集成 | MCP SDK 1.30.0（可选，`FastMCP`，stdio / streamable-http / sse） |
| 前端 | Vue 3、Vite 7、Element Plus、Axios、Markdown-it |
| Node | `^20.19.0 || >=22.12.0` |
| 测试 | pytest、pytest 集成 smoke、ReportLab PDF 测试工具 |

具体版本以 `requirements.txt`、`requirements-dev.txt`、`requirements-mcp.txt` 和 `frontend/package.json` 为准。MCP SDK 为可选依赖，Flask 主应用不依赖它。

## 项目结构

```text
bale-knowledge/
├── backend/
│   ├── adapters/
│   │   ├── documents.py          # 文档加载/切分，产出 Chunk（纯本地）
│   │   ├── embeddings.py         # Embedding 选型与启动校验
│   │   ├── milvus.py             # Milvus 连接、集合缓存与读写网关
│   │   ├── office_documents.py   # DOCX/XLSX 轻量解析
│   │   ├── ollama_embeddings.py  # 本地 ollama Embedding
│   │   ├── openai_generator.py   # OpenAI-compatible 生成适配器
│   │   └── qwen_reranker.py      # 评测侧 reranker（可选依赖）
│   ├── domain/
│   │   ├── models.py             # Chunk、SearchHit、Answer
│   │   ├── ports.py              # 文档、向量存储和生成端口
│   │   ├── retriever.py          # 异步 Retriever 契约
│   │   └── testing.py            # FakeRetriever
│   ├── services/
│   │   ├── ingestion.py          # 入库编排
│   │   ├── retrieval.py          # 同步/异步检索与阈值过滤
│   │   ├── generation.py         # 检索上下文和答案编排
│   │   └── collections.py        # 集合信息与清空
│   ├── stores/
│   │   └── vector.py             # Milvus VectorStore 适配器
│   ├── api_integration.py        # Flask HTTP Adapter
│   ├── config.py                 # MilvusSettings：集中读取环境变量
│   ├── mcp_server.py             # 只读 MCP server（单一 search_knowledge 工具）
│   ├── composition.py            # 具体依赖组合根
│   └── server.py                 # Flask 开发服务器入口
├── frontend/
│   ├── src/components/RagChat.vue
│   ├── package.json
│   └── vite.config.js
├── tests/                        # 单元、契约、API 与 Milvus smoke
├── docs/
│   ├── README.md                 # 文档索引与阅读路径
│   ├── quickstart.md             # 安装、运行与示例
│   ├── configuration.md          # 配置、模型与集合约束
│   ├── api.md                    # HTTP 与 Python 接口参考
│   ├── mcp.md                    # 只读 MCP server 与客户端接线
│   ├── architecture.md           # 分层、契约与数据流
│   ├── development.md            # 开发、测试与扩展
│   └── review/                   # 技术审查文档
├── eval/                         # Golden set 评测框架与基线
├── .env.example
├── requirements.txt
├── requirements-dev.txt
├── requirements-mcp.txt          # MCP server 可选依赖
└── README.md
```

## 快速启动

后端最小安装流程：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example backend/.env
```

编辑 `backend/.env`，配置 Milvus、Embedding 和生成模型，然后启动：

```bash
python -m backend.server
```

正常启动需要可连接的 Milvus 和可用的 Embedding Provider。Milvus 安装、完整环境变量、上传/检索示例、前端启动和故障排查见[快速启动指南](docs/quickstart.md)。

## API 概览

所有向量接口使用 `/api/vector` 前缀。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/upload_file` | multipart 上传并同步入库 |
| POST | `/search` | 返回相似度检索结果 |
| POST | `/query` | 检索并生成带参考来源的回答 |
| GET | `/collection_info` | 查询指定集合信息 |
| POST | `/clear_collection` | 显式清空指定集合 |
| GET | `/` | Flask 根路径状态文本 |

上传限制为 20 MiB；允许的扩展名为 `.txt`、`.md`、`.pdf`、`.csv`、`.docx`、`.xlsx`。旧版 `.doc`/`.xls` 会返回 400 并提示另存为 OOXML。集合清空接口没有认证保护，不应直接暴露在不受信网络中。

## MCP 接入（只读）

```bash
python -m pip install -r requirements-mcp.txt
python -m backend.mcp_server
```

默认以 stdio 启动，暴露单一 `search_knowledge(query, collection?, top_k?)` 工具。MCP 客户端（含上游 harness）配置 `read_only: true` 即可零改动接入，工具名会带客户端前缀。完整契约与配置示例见[只读 MCP server](docs/mcp.md)。

## Python 检索接口

```python
import asyncio

from backend.composition import create_services

services = create_services()
hits = asyncio.run(
    services.retrieval.search(
        "如何配置向量数据库？",
        namespace="agent_rag",
        top_k=5,
    )
)

for hit in hits:
    print(hit.score, hit.content, hit.metadata)
```

`namespace` 在当前 Milvus 适配器中映射为集合名称。异步接口通过线程执行同步向量调用；独立脚本可以使用 `asyncio.run()`，Flask 请求路径使用同步 `search_sync()`，不得在请求处理函数中嵌套启动事件循环。

## 测试与验证

```bash
python -m pytest -q
python -m pip check
```

默认测试不依赖真实 Milvus，集成 smoke 会跳过。启动 Milvus 后可显式执行：

```bash
MILVUS_INTEGRATION=1 python -m pytest -q tests/test_milvus_smoke.py
```

前端依赖安装与构建：

```bash
cd frontend
npm ci
npm run build
```

## 开发与贡献

1. 通过 Issue 描述问题、复现步骤、环境版本和预期行为；外部服务问题请附上去敏后的错误信息。
2. 创建主题分支，保持修改聚焦，并遵循现有 Python/ Vue 代码风格。
3. 领域层和 Service 不得新增 Flask、Milvus、LangChain 或 OpenAI SDK 依赖；外部实现应放在 Adapter 中。
4. 修改公开契约时，同步更新 `FakeRetriever`、共享契约测试和调用方说明。
5. 修改 API 时必须保留或明确变更请求/响应结构，并补充 Flask 回归测试。
6. 提交前运行后端测试、`pip check`；涉及前端时运行 `npm run build`。
7. 不提交 `backend/.env`、密钥、运行时集合数据、缓存、`node_modules/` 或构建产物。
8. Pull Request 中说明设计动机、验证结果、兼容性和尚未覆盖的限制。

## 许可证

当前仓库尚未指定开源许可证，也未包含 `LICENSE` 文件。在维护者明确选择许可证之前，本仓库不授予额外的复制、修改或再分发许可。添加许可证后，以根目录 `LICENSE` 文件为准。
