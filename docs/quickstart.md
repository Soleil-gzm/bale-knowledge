# Bale Knowledge 快速启动指南

本指南覆盖后端、Milvus、可选 Vue 前端和基础 API 的本地运行流程。当前上传与索引在请求内同步执行，请先准备可连接的 Milvus 和可用的 Embedding Provider，再启动后端。

## 1. 环境要求

| 依赖 | 要求 | 是否必需 |
|---|---|---|
| Python | 推荐 3.11 | 必需 |
| pip | 当前稳定版本 | 必需 |
| Milvus Standalone | 与 `pymilvus==3.0.3` 兼容，可访问 19530 端口 | 二选一：Standalone 或 milvus-lite |
| Embedding Provider | 本地 ollama 服务与 `qwen3-embedding:0.6b` 模型（默认）；或 DashScope API Key | 正常入库/检索必需 |
| OpenAI-compatible LLM | Base URL、模型和 API Key | 问答必需，纯检索可不调用 |
| Node.js / npm | `^20.19.0 || >=22.12.0` | 仅前端需要 |
| Docker | 可用于安装 Milvus | 可选，本项目未提供 Compose 文件 |

默认使用本地 ollama embedding（`qwen3-embedding:0.6b`，1024 维），无需外网、API Key 或 torch；要求 ollama 服务已启动且模型已拉取。可选切换为 DashScope（需 API Key）。不再有 HuggingFace 模型下载回退路径。

## 2. 安装后端依赖

进入项目根目录：

```bash
cd bale-knowledge
```

使用 `venv`：

```bash
python -m venv .venv
source .venv/bin/activate
```

或使用 Conda：

```bash
conda create -n bale-knowledge python=3.11 -y
conda activate bale-knowledge
```

安装运行和测试依赖：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip check
```

`requirements-dev.txt` 包含运行依赖、pytest 和 PDF 测试工具。只部署运行环境时可使用 `requirements.txt`。

## 3. 配置环境变量

复制示例配置：

```bash
cp .env.example backend/.env
```

注意：应用读取的是 `backend/.env`，不是项目根目录的 `.env`。

| 变量 | 示例/默认值 | 说明 |
|---|---|---|
| `MILVUS_HOST` | `127.0.0.1` | Milvus 主机 |
| `MILVUS_PORT` | `19530` | Milvus gRPC 端口 |
| `COLLECTION_NAME` | `agent_rag` | 默认集合名称 |
| `EMBEDDING_PROVIDER` | `ollama` | Embedding 提供方：`ollama` / `dashscope` |
| `OLLAMA_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | 本地 Embedding 模型（1024 维） |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | 本地 ollama 服务地址 |
| `EMBEDDING_MODEL` | `text-embedding-v1` | DashScope 模型（仅 provider=dashscope 时生效） |
| `DASHSCOPE_API_KEY` | 无默认值 | DashScope Embedding 认证；同时用于 LLM 客户端认证 |
| `LLM_BASE_URL` | DashScope compatible-mode URL | OpenAI-compatible Base URL |
| `LLM_MODEL` | `qwen-plus` | 生成模型名称 |
| `FLASK_HOST` | `0.0.0.0`（代码默认；`.env.example` 给的是 `127.0.0.1`） | Flask 监听地址 |
| `FLASK_PORT` | `5000` | Flask 端口 |
| `FLASK_DEBUG` | `False` | 是否启用 Flask Debug |

不要将真实 `backend/.env` 或 API Key 提交到 Git。更换 Base URL 时，应确认该服务接受当前认证方式和 OpenAI-compatible Chat Completions 请求。

**本地快速验证生成端**：生成适配器是 OpenAI-compatible 的，可直接切到本机 ollama，无需外网和真实 Key（本机已验证 `qwen2.5:7b`）：

```dotenv
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen2.5:7b
DASHSCOPE_API_KEY=ollama   # 占位，ollama 不校验；OpenAI 客户端要求非空
```

前提：ollama 服务已启动且模型已拉取。Embedding（`EMBEDDING_PROVIDER`）与生成（`LLM_*`）是独立配置，可分别切换。

配置读取顺序、Embedding 备用路径、集合维度约束和前端地址修改见[配置参考](configuration.md)。

## 4. 准备并检查 Milvus

本仓库目前不包含 Docker Compose、Milvus 配置文件或自动安装脚本。请按照 [Milvus 官方 Standalone 安装文档](https://milvus.io/docs/install_standalone-docker-compose.md)启动兼容版本，或由现有基础设施提供 Milvus 地址。

Milvus 的 MinIO 等内部依赖由所选部署方案管理，应用只连接 `MILVUS_HOST:MILVUS_PORT`。

安装完成后，在项目根目录执行：

```bash
python - <<'PY'
import os

from dotenv import load_dotenv
from pymilvus import connections, utility

load_dotenv("backend/.env")
connections.connect(
    "default",
    host=os.getenv("MILVUS_HOST", "127.0.0.1"),
    port=os.getenv("MILVUS_PORT", "19530"),
)
print("Milvus connection OK")
print("collections:", utility.list_collections())
PY
```

如果连接失败，先解决地址、端口、服务健康状态或兼容性问题，不要通过删除已有集合绕过。

### 无需 Docker：使用 milvus-lite 本地库

只想本地跑通与演示时，可以不启动 Milvus 服务，改用 `milvus-lite`（已随 `milvus-lite` 依赖安装，`pymilvus` 直接读取本地文件）。在 `backend/.env` 中写入：

```dotenv
MILVUS_DB_PATH=./data/milvus-lite.db
```

设置 `MILVUS_DB_PATH` 后会忽略 `MILVUS_HOST` / `MILVUS_PORT`，数据库就是该路径下的本地文件（首次运行自动创建）。适用边界：

- 同一时间只能有一个进程打开该文件，Flask 与评测进程不要共用同一个库文件。
- 适合单机开发、演示和小数据集；多副本、并发写入和运维能力仍需 Milvus Standalone。
- 该文件属于运行时数据，`*.db` 已被 `.gitignore` 忽略，不要提交。

## 5. 启动 Flask 后端

```bash
python -m backend.server
```

初始化过程会创建 Embedding Provider、执行一次 Embedding 验证并连接 Milvus。正常启动后检查根路径：

```bash
curl http://127.0.0.1:5000/
```

预期返回：

```text
RAG Backend Service is Running!
```

该命令使用 Flask 自带开发服务器，仅用于本地开发。`FLASK_DEBUG=True` 会启用调试行为，不应暴露到不受信网络。

## 6. 上传并检索示例文档

创建临时示例文件：

```bash
cat > /tmp/bale-knowledge-sample.txt <<'EOF'
Bale Knowledge 使用 Milvus 保存文档向量。
检索接口返回 SearchHit，其中包含内容、元数据和相似度分数。
生成问答与独立检索由不同的应用服务负责。
EOF
```

上传并同步入库：

```bash
curl -X POST http://127.0.0.1:5000/api/vector/upload_file \
  -F "collection_name=agent_rag" \
  -F "file=@/tmp/bale-knowledge-sample.txt"
```

成功响应包含 `success`、`message` 和 `database_info`。上传接口限制为 20 MiB，支持 TXT、MD、PDF、CSV、DOCX、XLSX；旧版 DOC/XLS 会提示另存为 OOXML 后上传。

执行纯检索，不调用生成模型：

```bash
curl -X POST http://127.0.0.1:5000/api/vector/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "SearchHit 包含什么？",
    "collection_name": "agent_rag",
    "k": 3
  }'
```

返回的 `results` 包含：

- `content`：检索到的文本块；
- `metadata`：来源等元数据；
- `score`：COSINE 相似度分数。

默认相似度阈值为 0.5，低于阈值的结果会被过滤；生产部署可用 `SIMILARITY_THRESHOLD` 覆盖。

## 7. 执行生成问答

```bash
curl -X POST http://127.0.0.1:5000/api/vector/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "独立检索接口返回什么？",
    "collection_name": "agent_rag",
    "k": 3
  }'
```

成功响应包含 `answer`、`question_type` 和 `sources`。`sources` 是生成时使用的检索证据，不包含额外的答案置信度。

检索或生成失败时返回 HTTP 500、`success: false`、`error` 类别码（`retrieval_failed` / `generation_failed` / `internal_error`）与安全的 `message`，不会把错误文本当作答案返回。错误字段与含义见 [API 参考 §5](api.md#5-生成问答)。

当前提示词要求模型**只依据检索到的参考资料回答**，资料不足时明确回复无法回答，不再主动使用通用知识补充。需要说明的是，这是提示词层面的约束：检索为空或检索质量差时，模型仍可能给出推测性表述，因此不能把每次回答都当作可验证的知识库结论。

## 8. 查询或删除集合

查询集合：

```bash
curl "http://127.0.0.1:5000/api/vector/collection_info?collection_name=agent_rag"
```

显式删除集合：

```bash
curl -X POST http://127.0.0.1:5000/api/vector/clear_collection \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "agent_rag"}'
```

**该操作会删除集合及其数据与索引配置（不是清空数据后保留集合），下次上传会按当前 schema 重建；当前接口没有认证或审批保护。仅在确认集合名称和数据不再需要时执行。**

## 9. 使用独立 Python Retriever

以下示例只检索，不调用生成模型：

```bash
python - <<'PY'
import asyncio

from backend.composition import create_services

services = create_services()
hits = asyncio.run(
    services.retrieval.search(
        "SearchHit 包含什么？",
        namespace="agent_rag",
        top_k=3,
    )
)

for hit in hits:
    print({"content": hit.content, "score": hit.score, "metadata": hit.metadata})
PY
```

`namespace` 在当前实现中映射为 Milvus 集合名。真实 `RetrievalService` 已支持结构化 `filters` 的等值匹配，会翻译为带白名单与转义的 Milvus 表达式；HTTP 接口尚未暴露 `filters`，旧 `filter_expression` 仅作兼容入口，不应假设结构化过滤已在 HTTP 生效。

## 10. 启动 Vue 前端（可选）

确认 Node.js 满足 `frontend/package.json` 的 engines 要求，然后执行：

```bash
cd frontend
npm ci
npm run dev
```

`node_modules` 不能跨平台复用：若依赖是在 Linux/macOS（或 WSL）中安装的，换到 Windows 后需重新执行 `npm ci`，详见[常见问题排查](#前端构建报错找不到-vite或缺少-rollup--esbuild-原生包)。

Vite 默认地址通常为 `http://localhost:5173`。前端当前将 API 地址固定为 `http://localhost:5000/api/vector`，并通过 Flask-Cors 跨域访问，不依赖 Vite 代理。

如果修改了后端地址或端口，需要同步调整 `frontend/src/components/RagChat.vue` 中的 `API_BASE`。

生产模式构建与预览：

```bash
npm run build
npm run preview
```

## 11. 运行测试

后端默认测试：

```bash
python -m pytest -q
python -m pip check
```

默认情况下真实 Milvus smoke 会跳过。启动 Milvus 后显式运行：

```bash
MILVUS_INTEGRATION=1 python -m pytest -q tests/test_milvus_smoke.py
```

该 smoke 使用固定维度的测试 Embedding，创建随机临时集合并验证写入、检索和清空，不需要调用真实 Embedding API。

前端修改后至少运行：

```bash
cd frontend
npm run build
```

## 12. 常见问题排查

### 启动时无法连接 Milvus

- 用第 4 节脚本分别验证主机和端口。
- 检查 Milvus 是否健康、19530 是否映射到本机，以及防火墙/容器网络是否可达。
- 确认 `backend/.env` 被修改，而不是只修改了 `.env.example`。

### 本地 ollama Embedding 不可用

- 确认 ollama 服务已启动（`ollama list` 能返回模型列表）。
- 确认 `OLLAMA_EMBEDDING_MODEL` 对应的模型已拉取；默认 `qwen3-embedding:0.6b`。
- 启动时会明确报错并终止，不再静默回退到外网模型；修复配置后重启即可。

### DashScope 认证或 Embedding 调用失败

- 仅在 `EMBEDDING_PROVIDER=dashscope` 时适用：检查 `DASHSCOPE_API_KEY`、模型名称、账户额度和网络访问；或改回默认 ollama。
- 不要对同一个已有集合混用不同维度或不同模型的向量。

### 检索有结果但回答生成失败

检查 `LLM_BASE_URL`、`LLM_MODEL` 和 API Key。常见情形：默认 DashScope 但本机未配置 `DASHSCOPE_API_KEY`，生成会失败。快速本地验证可切到 ollama（`LLM_BASE_URL=http://127.0.0.1:11434/v1`、`LLM_MODEL=qwen2.5:7b`、`DASHSCOPE_API_KEY=ollama` 占位），无需外网和真实 Key。纯 `/search` 不依赖生成模型，可用来区分检索问题与生成问题。

### 上传返回 400 或 413

- 400：检查 multipart 字段名必须为 `file`，以及扩展名是否在白名单中。旧版 `.doc`/`.xls` 会单独提示「请另存为 `.docx`/`.xlsx` 后上传」。
- 413：请求超过 20 MiB，请压缩或拆分输入。
- 500：文件解析失败（损坏、加密或结构异常）或集合维度冲突，查看后端 stderr；DOCX/XLSX 的解析依赖已包含在 `requirements.txt`，无需额外安装。

### 上传成功后检索不到内容

- 确认请求中的 `collection_name` 与上传时一致。
- 检查文档是否实际产生非空文本块。
- 相似度阈值默认是 0.5（可用 `SIMILARITY_THRESHOLD` 调整），可检查原始分数和查询表达，不要直接把零结果当作集合为空。

### 前端无法连接后端

- 确认 Flask 正在 `localhost:5000` 监听。
- 检查浏览器控制台中的 CORS 或网络错误。
- 若使用其他地址，修改前端 `API_BASE`，不要只调整 Vite 端口。

### 前端构建报错：找不到 vite，或缺少 rollup / esbuild 原生包

- 症状：`'vite' 不是内部或外部命令`；`Cannot find module '@rollup/rollup-win32-x64-msvc'`；`You installed esbuild for another platform than the one you're currently using`。
- 原因：`node_modules` 跨平台不可复用。在 Linux、macOS 或 WSL 里安装的依赖，到 Windows 上既缺少 `.cmd` 命令 shim，也缺少 `win32-x64` 原生二进制；反之亦然。
- 处理：删除 `frontend/node_modules`，在当前机器上重新安装：

  ```bash
  cd frontend
  npm ci
  ```

  `npm ci` 按 `package-lock.json` 严格重装，不会修改 lock 文件；国内网络可加 `--registry=https://registry.npmmirror.com`。不需要额外安装新依赖，也不涉及 Python 的 conda 环境。
- `node_modules/` 与 `dist/` 都在 `.gitignore` 中，重装和重建不会产生需要提交的变更。

### 端口被占用

修改 `backend/.env` 中的 `FLASK_PORT`，同时更新前端 API 地址和 curl 示例；前端端口可通过 Vite 命令行参数调整。

## 13. 本地维护建议

- 定期执行默认测试；只有实际启用 Milvus smoke 后，才把集成状态标记为已验证。
- 不提交密钥、临时上传文件、模型缓存、前端依赖和构建产物。
- 对公开接口、环境变量或目录职责的修改，应同步更新[架构设计](architecture.md)和 [README](../README.md)。
- 按目标选择后续阅读：[文档索引](README.md)、[配置参考](configuration.md)、[API 参考](api.md)、[开发与测试](development.md)。
