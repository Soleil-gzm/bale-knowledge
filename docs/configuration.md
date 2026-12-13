# 配置参考

所有配置来自环境变量（或 `backend/.env`，由 `python-dotenv` 在启动时加载）。优先级：**显式传参 > 环境变量 > 默认值**。模块内不硬编码任何厂商名或模型名。

模板见 [backend/.env.example](../backend/.env.example)。

## 向量库（Milvus）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MILVUS_HOST` | `127.0.0.1` | 网络版 Milvus 地址 |
| `MILVUS_PORT` | `19530` | 网络版 Milvus 端口 |
| `MILVUS_DB_PATH` | _空_ | 本地文件库路径（Milvus Lite）。**设置后忽略 host/port**；不要把 HTTP URL 塞给它 |
| `COLLECTION_NAME` | `agent_rag` | 默认命名空间（集合名） |

> 网络版与本地库二选一：未设 `MILVUS_DB_PATH` 时连接 `host:port`，否则使用本地 `.db` 文件。

## Embedding

| 变量 | 默认 | 说明 |
|---|---|---|
| `EMBEDDING_PROVIDER` | `ollama` | 目前生产链路仅实现 Ollama 适配器 |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 服务地址 |
| `OLLAMA_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | 已拉取的模型 tag |

## 生成模型（OpenAI 兼容端点）

| 变量 | 默认 | 说明 |
|---|---|---|
| `LLM_BASE_URL` | _空_ | 任意 OpenAI 兼容端点；未配置时 `/query` 返回 `generation_failed`，`/search` 仍可用 |
| `LLM_MODEL` | _空_ | 模型名 |
| `LLM_API_KEY` | _空_ | 按服务商要求填写 |

## 检索行为

| 变量 | 默认 | 说明 |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.5` | 相似度过滤阈值，`[0,1]`；非法值回退默认。0.5 是评测得出的拒答准确率最优点（0.952），不建议随意调整 |
| `ABSTAIN_MIN_SCORE` | _空（关闭）_ | top1 分数低于该值直接拒答。评测显示默认语料上无收益，能力保留供换语料 / 换模型后复验 |
| `top_k`（请求体） | 5 | 钳制范围 1–20（`MIN_TOP_K` / `MAX_TOP_K`） |
| `chunk_size` / `chunk_overlap` | 500 / 50 | 切分参数，当前只接受代码显式传参，不读环境变量 |

## doc2query（可选索引扩展）

| 变量 | 默认 | 说明 |
|---|---|---|
| `DOC2QUERY_ENABLED` | `false` | 开启后入库为每个块生成伪问题写入索引 |
| `DOC2QUERY_MODEL` | _空_ | 生成伪问题的模型名（开启时必填） |
| `DOC2QUERY_BASE_URL` | _回退 `OLLAMA_BASE_URL`_ | 推理端点 |
| `DOC2QUERY_API_KEY` | _空_ | 按端点要求填写 |
| `DOC2QUERY_PER_CHUNK` | `4` | 每个块最多生成的伪问题条数 |
| `DOC2QUERY_TIMEOUT` | `90.0` | 单次生成超时（秒） |

> 启用后 COSINE 分数整体抬高，**阈值需同步重扫，建议 0.60**。详见 [eval/README.md](../eval/README.md) 查询改写实验。

## 服务

| 变量 | 默认 | 说明 |
|---|---|---|
| `FLASK_HOST` | `0.0.0.0` | Flask 监听地址 |
| `FLASK_PORT` | `5000` | Flask 端口 |
| `FLASK_DEBUG` | `false` | 调试模式 |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `API_KEY` | _空（关闭）_ | 写操作共享密钥；配置后写接口校验 `X-API-Key` 请求头，读接口不拦 |

## MCP Server

| 变量 | 默认 | 说明 |
|---|---|---|
| `MCP_TRANSPORT` | `stdio` | `stdio` / `streamable-http` / `sse`；也可作为命令行参数传入：`python -m backend.mcp_server streamable-http` |
| `MCP_HOST` | `127.0.0.1` | HTTP / SSE 传输监听地址 |
| `MCP_PORT` | `8000` | HTTP / SSE 传输端口 |

## 安全注意

- `backend/.env` 已在 `.gitignore` 中，**不要把含 Key 的 .env 提交进仓库**；
- 本地开发可保持 `API_KEY` 空着（写接口不校验）；暴露到局域网前务必设置；
- 日志只在进程入口配置一次，适配器 / 服务层不改宿主日志行为。
