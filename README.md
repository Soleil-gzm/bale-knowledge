# Bale Knowledge

面向本地知识团队的**检索增强生成（RAG）知识库服务**。支持文档异步入库、多命名空间隔离检索、带证据引用的问答，以及只读 MCP 检索接口，让 LLM Agent 可以把你的文档库当作外部事实来源。

- **后端**：Flask + Milvus（向量库）+ Ollama（本地 Embedding）+ OpenAI 兼容生成接口
- **前端**：Vue 3 + Element Plus + Vite 聊天式问答界面
- **测试**：30+ 单元测试，含架构分层契约测试与真实 Milvus Lite 冒烟测试
- **评测**：`eval/` 目录内置可回归的 Golden Set 检索评测框架（Recall@k / MRR / nDCG），实验驱动的阈值与拒答策略决策

## 目录结构

```
bale-knowledge/
├── backend/            # Python 后端（领域层 / 应用服务 / 适配器 / 组装根）
│   ├── domain/         # 领域模型、端口接口、错误码
│   ├── services/       # 入库、检索、生成、集合管理
│   ├── adapters/       # Milvus、Ollama、OpenAI、认证等外部依赖适配
│   ├── stores/         # 向量存储与文档元数据存储
│   ├── composition.py # 依赖组装唯一入口
│   ├── server.py      # Flask 进程入口
│   └── mcp_server.py  # 只读 MCP Server 入口
├── frontend/           # Vue 3 聊天前端
├── eval/               # Golden Set 检索评测框架与报告
├── tests/              # pytest 测试套件
└── docs/               # 配套文档（架构、API、配置、部署）
```

## 功能特性

- **多格式文档入库**：`.txt` / `.md` / `.pdf` / `.csv` / `.docx` / `.xlsx`，单文件上限 20 MiB；旧版 `.doc` / `.xls` 拒绝并提示另存
- **异步入库任务**：上传立即返回 `task_id`，后台 Worker 串行处理，客户端轮询 `/task/<id>` 追踪状态
- **命名空间（集合）隔离**：不同知识域使用独立 `collection_name`，互不污染
- **语义检索 + 相似度过滤**：默认阈值 `0.5`，可配置；`top_k` 限制在 1–20
- **带证据的问答**：`/query` 检索后由 LLM 生成答案，并回传每条引用的来源文件、块 ID、页码与相似度分数
- **拒答（Abstention）**：超纲问题不硬编答案——检索结果为空时返回固定拒答文案；可配置 `ABSTAIN_MIN_SCORE` 低分底线
- **可选 doc2query**：入库时为每个文档块预生成伪问题写入索引，零在线延迟提升口语化问法的召回（默认关闭）
- **只读 MCP Server**：把 `search_knowledge` 暴露给任意 MCP 客户端（Agent、IDE），只检索不生成、不写入
- **写操作认证**：配置 `API_KEY` 后，上传 / 删除 / 清空接口校验 `X-API-Key` 请求头；读操作不拦
- **优雅启动**：依赖（Ollama / Milvus）不可用时直接以非零码退出，绝不启动「所有接口都报错」的假服务

## 技术栈

| 层 | 技术 |
|---|---|
| Web 框架 | Flask 3 + flask-cors |
| 向量数据库 | Milvus（pymilvus / langchain-milvus），可选 Milvus Lite 本地文件库 |
| Embedding | Ollama 本地推理（默认 `qwen3-embedding:0.6b`，1024 维） |
| 生成模型 | 任意 OpenAI 兼容端点（`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`） |
| 前端 | Vue 3.5、Element Plus、axios、markdown-it、Vite 7 |
| 测试 | pytest 9 + milvus-lite（评测用） |

## 快速开始

### 前置依赖

1. **Python** ≥ 3.10
2. **Node.js** ≥ 20.19（仅前端需要）
3. **Ollama** 运行在 `http://127.0.0.1:11434`，并已拉取 embedding 模型：

   ```bash
   ollama pull qwen3-embedding:0.6b
   ```

4. **Milvus**（二选一）：
   - 网络版 Milvus：监听 `127.0.0.1:19530`（Docker 部署）；或
   - 本地文件库：设置 `MILVUS_DB_PATH=eval/.milvus-db/local.db`（Milvus Lite，无需起服务）。

5. **生成模型**（可选，仅 `/query` 需要）：任意 OpenAI 兼容的推理端点。`/search` 纯检索不依赖它。

### 安装

```bash
# 克隆
git clone https://github.com/<your-org>/bale-knowledge.git
cd bale-knowledge

# 后端依赖
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 前端依赖（另开终端）
cd frontend
npm install
```

### 配置

复制环境变量模板并按实际推理服务填写：

```bash
copy backend\.env.example backend\.env
```

关键项：`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`（生成问答）；向量库连接与阈值全部有默认值，可不动。完整变量表见 [docs/configuration.md](docs/configuration.md)。

### 启动

```bash
# 后端（默认 http://localhost:5000）
python -m backend.server

# 前端开发服务器（默认 http://localhost:5173）
cd frontend
npm run dev
```

打开 http://localhost:5173 即可在聊天界面上传文档并提问。

## 使用示例

### 1. 上传文档（异步入库）

```bash
curl -X POST http://localhost:5000/api/vector/upload_file ^
  -F "file=@docs/runbook.pdf" ^
  -F "collection_name=agent_rag"
```

响应：

```json
{ "success": true, "task_id": "…", "status": "pending" }
```

轮询任务状态：

```bash
curl http://localhost:5000/api/vector/task/<task_id>
```

### 2. 纯检索（不需要生成模型）

```bash
curl -X POST http://localhost:5000/api/vector/search ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"如何重置集群\",\"collection_name\":\"agent_rag\",\"k\":5}"
```

返回带 `source`、`chunk_id`、`page`、`score` 的命中列表。

### 3. 带证据的问答

```bash
curl -X POST http://localhost:5000/api/vector/query ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"如何重置集群？\",\"collection_name\":\"agent_rag\",\"k\":5}"
```

返回 `answer` 与 `sources`（每条引用可定位到文件与块）。知识库没有答案时返回固定拒答文案 `知识库中没有足够的相关资料，无法回答该问题。`。

### 4. 通过 MCP 接入 Agent

```bash
pip install -r requirements-mcp.txt
python -m backend.mcp_server            # stdio 传输（默认）
python -m backend.mcp_server streamable-http   # 或 HTTP，端口 8000
```

客户端即可调用只读工具 `search_knowledge(query, collection?, top_k?)`。详见 [docs/deployment.md](docs/deployment.md)。

## 测试与评测

```bash
pip install -r requirements-dev.txt
pytest                                  # 全量单元测试
```

检索质量评测（Golden Set）：

```bash
python -m eval.runner --backend ollama --db-path eval/.milvus-db/eval.db ^
  --thresholds 0.3,0.4,0.5,0.6 --out eval/reports/local-baseline.md
```

评测框架、指标口径与既有基线结论见 [eval/README.md](eval/README.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 分层架构、依赖方向、核心链路 |
| [docs/api.md](docs/api.md) | 全部 HTTP 接口参考与错误格式 |
| [docs/configuration.md](docs/configuration.md) | 环境变量完整参考 |
| [docs/deployment.md](docs/deployment.md) | 生产部署、MCP 客户端接入 |
| [docs/contributing.md](docs/contributing.md) | 开发规范与提交流程 |
| [eval/README.md](eval/README.md) | 检索评测框架与实验基线 |

## 贡献指南

欢迎 Issue 与 Pull Request。提交前请：

1. 安装开发依赖：`pip install -r requirements-dev.txt`；
2. 全量测试通过：`pytest`；
3. 遵循既有分层约束（见 [docs/contributing.md](docs/contributing.md)）：`domain` 不依赖外层、适配器不互相依赖，业务规则只允许出现在 `services`；
4. commit message 使用英文，小步提交。

详见 [docs/contributing.md](docs/contributing.md)。

## 许可证

本项目采用 [MIT License](LICENSE)。
