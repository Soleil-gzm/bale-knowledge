# 配置参考

本页说明 Bale Knowledge 的配置读取方式、全部环境变量、Embedding/生成模型约束，以及前端与测试相关配置。安装和可复制命令见[快速启动](quickstart.md)。

## 1. 配置来源与优先级

应用通过 `python-dotenv` 读取 **`backend/.env`**，不是项目根目录的 `.env`：

- [`backend/server.py`](../backend/server.py)、[`backend/api_integration.py`](../backend/api_integration.py)、[`backend/config.py`](../backend/config.py) 和 [`backend/mcp_server.py`](../backend/mcp_server.py) 都按包内路径加载该文件；其中 `config.py` 的 `MilvusSettings.from_env()` 是环境变量的唯一读取点。
- `load_dotenv()` 默认不覆盖已存在的进程环境变量，因此优先级为：

```text
进程环境变量 > backend/.env > 代码默认值
```

- `create_services()` 的显式参数（`milvus_host`、`milvus_port`、`milvus_uri`）优先于上述两者，适合测试或嵌入式调用；Embedding 模型与生成端点一律由环境变量配置，代码里不预设任何厂商或模型名。
- `.gitignore` 已忽略 `.env` 与 `.env.*`（仅保留 `.env.example`）；不要提交真实密钥。
- 修改配置后需要重启 Flask 进程；当前没有热加载。

从样例创建配置：

```bash
cp .env.example backend/.env
```

## 2. 环境变量总表

| 变量 | 默认值 | 作用 |
|---|---|---|
| `MILVUS_HOST` | `127.0.0.1` | Milvus 主机 |
| `MILVUS_PORT` | `19530` | Milvus gRPC 端口 |
| `MILVUS_DB_PATH` | 空 | 设置后改为 URI 连接并忽略 `MILVUS_HOST`/`MILVUS_PORT`；填本地文件路径即使用 milvus-lite（如 `./data/milvus-lite.db`） |
| `COLLECTION_NAME` | `agent_rag` | `MilvusSettings.collection_name`，Gateway 的默认集合名 |
| `EMBEDDING_PROVIDER` | `ollama` | Embedding 提供方；当前仅本地推理服务（`ollama`），其他值启动即报错 |
| `OLLAMA_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | 本地推理服务中已拉取的 Embedding 模型名，可换成任意模型（换维度须重建集合） |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | 本地推理服务地址 |
| `LLM_BASE_URL` | 空 | 任意 OpenAI-compatible 推理服务的 Base URL；`/query` 必填 |
| `LLM_MODEL` | 空 | 生成模型名；`/query` 必填，按所接服务填写 |
| `LLM_API_KEY` | 空 | 生成端凭据；本地不校验 Key 的服务可留空 |
| `SIMILARITY_THRESHOLD` | `0.5` | 检索相似度阈值（`0`–`1`）；非法值记警告并回退默认，不阻断启动 |
| `ABSTAIN_MIN_SCORE` | 空（关闭） | 检索层低分拒答的 top1 分数底线；留空表示不启用，无命中或 top1 低于底线时直接拒答、不调用生成模型 |
| `FLASK_HOST` | 代码默认 `0.0.0.0`；`.env.example` 为 `127.0.0.1` | Flask 监听地址 |
| `FLASK_PORT` | `5000` | Flask 端口 |
| `FLASK_DEBUG` | `False` | 是否启用 Flask Debug |
| `MCP_TRANSPORT` | `stdio` | MCP server 传输：`stdio` / `streamable-http` / `sse` |
| `MCP_HOST` | `127.0.0.1` | MCP http/sse 监听地址 |
| `MCP_PORT` | `8000` | MCP http/sse 监听端口 |
| `LOG_LEVEL` | `INFO` | Flask / MCP 进程日志级别；由入口加载 `backend/.env` 后读取，MCP 全部写 stderr |

日志由进程入口统一配置：`python -m backend.server` 与 `python -m backend.mcp_server` 都在 `load_dotenv()` **之后**才读取 `LOG_LEVEL` 调用 `logging.basicConfig()`，因此写在 `backend/.env` 里的级别与 shell 里 export 的级别都生效（后者优先）；`backend/` 下其余模块只取 `logger`，不会覆盖宿主日志级别。

MCP 相关变量（除 `LOG_LEVEL`）只影响 `python -m backend.mcp_server`，不影响 Flask 应用；完整用法见[只读 MCP server](mcp.md)。`MCP_*` 依赖是可选的，安装方式见 [requirements-mcp.txt](../requirements-mcp.txt)。

注意两处容易误判的行为：

- **上传接口的默认集合是字面量 `agent_rag`**，不是 `COLLECTION_NAME`。若修改了 `COLLECTION_NAME`，上传时仍应显式传 `collection_name`，否则内容会写入 `agent_rag`。注意：`COLLECTION_NAME` 的代码默认值恰好也是 `agent_rag`，所以这个坑只在你**主动改了** `COLLECTION_NAME` 之后才暴露——不改时两者行为一致，改了之后上传默认值不会跟着变。
- **`FLASK_HOST` 未设置时回退到 `0.0.0.0`**（监听所有网卡）。本地开发建议在 `backend/.env` 中显式写 `127.0.0.1`。

## 3. Embedding 与生成模型

### 3.1 默认：本地 ollama

项目原始地基依赖外部 Embedding API，失败时回退到在线模型下载；在国内网络下两条路径都不可靠。**当前默认使用本地推理服务**，不需要外网、API Key 或 torch：

```dotenv
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
OLLAMA_BASE_URL=http://127.0.0.1:11434
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
COLLECTION_NAME=agent_rag
# 生成端按实际接入的推理服务填写；留空则 /query 不可用
LLM_BASE_URL=
LLM_MODEL=
LLM_API_KEY=
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=False
```

前提：ollama 服务已启动，且 `qwen3-embedding:0.6b` 已拉取（`ollama list` 可查）。应用启动时会执行一次 Embedding 验证；服务未启动或模型不存在会**明确报错并终止启动**（进程以非零码退出，stderr 打印「启动失败」与逐项排查提示），不再静默回退到外网模型，也不会以「服务已启动但接口全部 400」的假成功状态运行。

### 3.2 生成端点（通用 OpenAI-compatible）

生成适配器不绑定任何厂商：端点、模型名、凭据分别由 `LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY` 注入。凡是接受 Chat Completions 请求格式的服务（本地推理服务、自建网关、各类云端 API）都可以直接接入；换模型只改配置，不改代码。

```dotenv
# 通用写法：按你实际接入的服务填写
LLM_BASE_URL=http://<host>:<port>/v1
LLM_MODEL=<model-name>
LLM_API_KEY=<key-or-placeholder>

# 本地推理服务示例（不校验 Key 的服务可留空）
# LLM_BASE_URL=http://127.0.0.1:11434/v1
# LLM_MODEL=your-model-tag
# LLM_API_KEY=
```

**三项留空的后果**：`LLM_BASE_URL` 或 `LLM_MODEL` 为空时，`/query` 返回 `generation_failed`，服务端日志写明「请设置 LLM_BASE_URL 与 LLM_MODEL」，启动阶段也会打印一条 warning；`/search` 纯检索不依赖生成端，仍可正常使用。也就是说「只跑检索」与「跑完整问答」是两种明确的配置状态，不存在悄悄连到某个预设服务的中间态。

Embedding 与生成是两个独立选择：`OLLAMA_EMBEDDING_MODEL` 只管向量化，`LLM_*` 只管答案生成，可自由组合。

### 3.3 维度约束

- 向量维度由 `OLLAMA_EMBEDDING_MODEL` 对应的模型决定（默认 `qwen3-embedding:0.6b` 为 1024 维）；换成别的模型前先确认其维度。
- 换用不同 Embedding 模型/提供方后，维度会变化，**必须写入新集合或清空旧集合重建**，否则读写会因维度不匹配失败。
- 项目不再有 HuggingFace 静默回退：其维度与主路径不同且依赖外网下载，已被本地 ollama 取代。

### 3.4 集合与向量维度

- 新集合使用 COSINE 度量与 HNSW 索引（`M=16`、`efConstruction=200`）。
- 集合维度由首次写入时的 Embedding 模型决定。更换 `OLLAMA_EMBEDDING_MODEL` 后，必须写入新集合，或显式清空旧集合后重建。
- `namespace` 在 Milvus 适配器中直接映射为集合名；集合不存在时检索返回空结果，而不是自动创建。
- 同一集合重复上传没有去重或版本控制，同一文件多次上传会产生重复块。

## 4. 入库与检索参数

以下参数不是环境变量，而是构造参数或固定实现：

| 参数 | 当前值 | 位置 | 说明 |
|---|---|---|---|
| `chunk_size` | `500` | `LangChainDocumentProcessor` 构造参数 | 递归切分块大小 |
| `chunk_overlap` | `50` | `LangChainDocumentProcessor` 构造参数 | 切分重叠 |
| `similarity_threshold` | `0.5` | `RetrievalService` 构造参数 | 低于阈值的结果被过滤；生产入口读 `SIMILARITY_THRESHOLD`，评测直接注入 |
| `abstain_min_score` | `None` | `GenerationService` 构造参数 | 低分拒答底线；生产入口读 `ABSTAIN_MIN_SCORE`，评测用同一 `should_abstain()` |
| `top_k` | 请求参数，默认 `5` | HTTP/Service | 校验 `1`–`20` 的整数，非整数或越界返回 400；MCP 复用同一组常量 |
| `filters` | 已实现（Service 层） | `RetrievalService.search_sync` | 等值条件翻译为 Milvus 表达式（字段白名单 + 值转义，非法字段/类型拒绝）；HTTP 尚未暴露 |
| `filter_expression` | 旧兼容路径 | HTTP 请求体 | 原样传给 Milvus 表达式，不是通用过滤语言 |

如需调整切分参数，应在组合根或测试中显式构造 Manager；当前没有对应的环境变量入口。

## 5. HTTP 与前端配置

后端：

```dotenv
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=False
```

前端当前把 API 地址写死在 [`frontend/src/components/RagChat.vue`](../frontend/src/components/RagChat.vue) 的 `API_BASE`（`http://localhost:5000/api/vector`）。修改后端地址或端口时，需要同步修改该常量并重新构建：

```bash
cd frontend
npm ci
npm run build
```

前端只调用上传与问答接口；检索、集合信息与清空接口需要通过 curl 或 Python 调用。

HTTP 当前没有认证、限流或集合级 ACL，且 CORS 对所有来源开放。只应在本机或可信内网运行；删除集合接口（`clear_collection`）没有审批保护。

## 6. 测试配置

| 变量 | 作用 |
|---|---|
| `MILVUS_INTEGRATION=1` | 启用真实 Milvus smoke 测试；未设置时跳过 |
| `MILVUS_HOST` / `MILVUS_PORT` | smoke 测试连接地址，默认 `127.0.0.1:19530` |

smoke 测试使用固定 16 维测试 Embedding 和随机临时集合，不调用真实 Embedding API：

```bash
MILVUS_INTEGRATION=1 python -m pytest -q tests/test_milvus_smoke.py
```

## 7. 启动失败与排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `Connecting to Milvus` 后抛错 | 地址、端口、服务未启动或版本不兼容 | 用快速启动 §4 的连接脚本验证 |
| `本地 ollama Embedding 不可用` | ollama 服务未启动或模型未拉取 | 确认 `ollama list` 含 `qwen3-embedding:0.6b`，或设置 `OLLAMA_EMBEDDING_MODEL` |
| `不支持的 EMBEDDING_PROVIDER` | 环境变量值拼写错误或填了外部服务名 | 当前只接受 `ollama`（本地推理服务） |
| `/query` 返回 `generation_failed` | `LLM_BASE_URL` / `LLM_MODEL` 未配置，或推理服务不可达 | 按所接服务填好三项配置；纯检索可先用 `/search` |
| 启动即退出并打印「启动失败」 | Embedding、Milvus 或 Provider 配置不可用，启动自检失败 | 按 stderr 的三条排查项逐项检查；这是设计行为，不提供「半可用」降级 |
| 上传返回 400 且提示旧版格式 | `.doc` / `.xls` 不在白名单 | 另存为 `.docx` / `.xlsx` 后重新上传 |
| 上传返回 500 | 文件损坏/加密/结构异常，或集合维度冲突 | 查看后端 stderr；DOCX/XLSX 解析依赖已随 `requirements.txt` 安装 |
| 检索分数异常低或为空 | 查询与文档无词义/向量相似性，或阈值过滤（默认 `0.5`，可由 `SIMILARITY_THRESHOLD` 调整） | 检查原始分数、集合与阈值配置是否一致 |
| 前端请求被 CORS 或网络拦截 | API 地址写死为 `localhost:5000` | 修改 `API_BASE` 并重启 Vite |

完整排错清单见[快速启动 §12](quickstart.md#12-常见问题排查)。

修改环境变量、端口或模型后，应同步更新本页、[快速启动](quickstart.md)、[README](../README.md)与[架构设计](architecture.md)。
