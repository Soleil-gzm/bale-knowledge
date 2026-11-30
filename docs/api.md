# HTTP API 与 Python 接口

本页是 Bale Knowledge 的接口参考，覆盖 Flask 路由、请求/响应字段、错误语义，以及脱离 Web 框架使用的 Python 服务与检索契约。本地运行步骤见[快速启动](quickstart.md)。

## 1. 通用约定

- 基础前缀：`http://<host>:<port>/api/vector`
- 请求与响应均为 JSON（上传接口为 `multipart/form-data`）。
- 成功响应包含 `"success": true`；业务失败返回 `"success": false` 与 `message`。五个业务端点的**服务异常**（500）统一额外带 `error` 类别码与固定安全文案，不回显上游异常细节；参数校验类 400/413/404 以及「未产生文本块」的 500 不带 `error`。类别码见[生成问答](#5-生成问答)。
- 当前**没有认证、授权、限流或集合级 ACL**，CORS 对所有来源开放，只应在本机或可信内网使用。
- `collection_name` 对应 Milvus 集合名。集合不存在时检索返回空结果，不会自动创建。
- 检索结果默认经过相似度阈值 `0.5` 过滤（生产侧可用 `SIMILARITY_THRESHOLD` 覆盖）；`score` 是向量相似度，不是答案置信度。

## 2. 接口总览

| 方法 | 路径 | 用途 | 认证 |
|---|---|---|---|
| `POST` | `/upload_file` | 上传文档并同步入库 | 无 |
| `POST` | `/search` | 相似度检索，不调用生成模型 | 无 |
| `POST` | `/query` | 检索并生成带来源的回答 | 无 |
| `GET` | `/collection_info` | 查询集合信息 | 无 |
| `POST` | `/clear_collection` | 清空（删除）集合 | 无 |
| `GET` | `/` | 服务状态文本 | 无 |

## 3. 上传文档

```http
POST /api/vector/upload_file
Content-Type: multipart/form-data
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | 文件 | 是 | 单个文件，扩展名必须在白名单内 |
| `collection_name` | 字符串 | 否 | 默认字面量 `agent_rag`，不是 `COLLECTION_NAME` 配置 |

允许的扩展名：`.txt`、`.md`、`.pdf`、`.csv`、`.docx`、`.xlsx`。旧版二进制格式 `.doc`/`.xls` 返回 400，并提示另存为 `.docx`/`.xlsx`——这两类格式无法用纯 Python 可靠解析，与其在解析阶段失败，不如在上传层明确拒绝。DOCX 由 `docx2txt`、XLSX 由 `openpyxl` 解析，均为默认依赖。

```bash
curl -X POST http://127.0.0.1:5000/api/vector/upload_file \
  -F "collection_name=agent_rag" \
  -F "file=@sample.txt"
```

成功响应：

```json
{
  "success": true,
  "message": "文件上传并处理成功: sample.txt",
  "database_info": {
    "milvus_host": "127.0.0.1",
    "milvus_port": "19530",
    "collection_name": "agent_rag",
    "is_initialized": true,
    "document_count": 12
  }
}
```

处理语义：

- 文件保存到独立临时目录，成功或失败后都会清理。
- 加载 → 递归切分 → Embedding → 写入 Milvus 全部在请求内同步完成。
- 加载、切分、Embedding 或写入 Milvus 失败都会抛 `IngestionError`，接口返回 `error: ingestion_failed` 与安全 `message`，不再静默返回空结果；原始异常只写服务端日志。
- 未产生任何文本块时返回 500（`文件处理失败`）。
- 没有去重：同一文件重复上传会产生重复块。

| 状态码 | 触发条件 |
|---|---|
| `400` | 服务未初始化、缺少 `file` 字段、文件名为空、扩展名不在白名单（含旧版 `.doc`/`.xls`） |
| `413` | `Content-Length` 超过 20 MiB |
| `500` | 解析、切分、Embedding 或写入失败统一为 `error: ingestion_failed`；服务层其他未预期异常为 `error: internal_error` |

## 4. 相似度检索

```http
POST /api/vector/search
Content-Type: application/json
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `query` | 字符串 | 是 | 查询文本 |
| `collection_name` | 字符串 | 是 | 目标集合 |
| `k` | 整数 | 否 | 候选数量，默认 `5`；必须是 `1`–`20` 的整数，否则返回 400 |
| `filter_expression` | 字符串 | 否 | 旧兼容路径，原样传给 Milvus 表达式 |

```bash
curl -X POST http://127.0.0.1:5000/api/vector/search \
  -H "Content-Type: application/json" \
  -d '{"query": "SearchHit 包含什么？", "collection_name": "agent_rag", "k": 3}'
```

成功响应：

```json
{
  "success": true,
  "query": "SearchHit 包含什么？",
  "results": [
    {
      "content": "检索返回内容、元数据和相似度分数。",
      "metadata": {"source": "sample.txt"},
      "score": 0.83,
      "source": "sample.txt",
      "chunk_id": "a1b2c3d4e5f60718:0000",
      "document_id": "a1b2c3d4e5f60718",
      "page": null
    }
  ]
}
```

- 结果先按 Milvus 相似度返回，再由 `RetrievalService` 过滤低于阈值（默认 `0.5`，可由 `SIMILARITY_THRESHOLD` 覆盖）的命中。
- `source` / `chunk_id` / `document_id` / `page` 来自入库时注入的 metadata，供引用定位；`page` 仅 PDF 等带页码的文档有值，其余为 `null`。通过 `/upload_file` 上传时，`source` 记录的是清理后的**原始文件名**（而非请求结束后即失效的临时路径）。
- 结构化 `filters` 未在 HTTP 暴露；`filter_expression` 只用于旧接口兼容，不适合作为不受信用户的通用过滤语言。
- 该接口不调用生成模型，可用于区分「检索问题」与「生成问题」。

| 状态码 | 触发条件 |
|---|---|
| `400` | 服务未初始化、缺少 `query` 或 `collection_name`、`k` 非整数或超出 `1`–`20`、请求体不是 JSON 对象 |
| `500` | Milvus 查询或表达式执行失败（响应带 `error` 类别码与固定安全文案，真实原因只写服务端日志） |

## 5. 生成问答

```http
POST /api/vector/query
Content-Type: application/json
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `question` | 字符串 | 是 | 用户问题 |
| `collection_name` | 字符串 | 是 | 检索目标集合 |
| `k` | 整数 | 否 | 检索条数，默认 `5`；必须是 `1`–`20` 的整数 |
| `filter_expression` | 字符串 | 否 | 旧兼容过滤表达式 |

```bash
curl -X POST http://127.0.0.1:5000/api/vector/query \
  -H "Content-Type: application/json" \
  -d '{"question": "独立检索接口返回什么？", "collection_name": "agent_rag", "k": 3}'
```

成功响应：

```json
{
  "success": true,
  "question": "独立检索接口返回什么？",
  "answer": "独立检索接口返回 SearchHit，包含内容、元数据和相似度分数。",
  "question_type": "通用查询",
  "sources": [
    {
      "content": "检索接口返回 SearchHit……",
      "metadata": {"source": "sample.txt"},
      "score": 0.81,
      "source": "sample.txt",
      "chunk_id": "a1b2c3d4e5f60718:0000",
      "document_id": "a1b2c3d4e5f60718",
      "page": null
    }
  ]
}
```

语义说明：

- 上下文按 `参考资料1`、`参考资料2` 拼接；没有命中时向模型传 `(无)`。
- 配置了 `ABSTAIN_MIN_SCORE` 且无命中或 top1 分数低于该底线时，**不调用生成模型**，直接返回固定文案「知识库中没有足够的相关资料，无法回答该问题。」、`sources: []`，此时 `success` 仍为 `true`（拒答是正常业务结果，不是错误）。
- `question_type` 是按问句措辞打的启发式标签（如「精确编号查询」「对比查询」「操作流程查询」），只作展示与调试参考，不参与检索或生成决策。
- 系统提示要求**只依据参考资料回答**，资料为空或不足时明确回复无法回答，不再鼓励使用通用知识补充。这属于提示词层约束；默认配置下没有检索层硬拒答，启用 `ABSTAIN_MIN_SCORE` 后才会在低分时短路拒答。
- 检索或生成失败不再伪装成答案：服务层抛领域异常，接口返回 `success: false` 与 HTTP 500，并带 `error` 类别码和安全的 `message`。错误响应**不含** `answer` / `sources` 字段，调用方只需判断 `success` 即可区分成功与失败。
- `message` 是固定安全文案，不含上游异常细节（API Key、Base URL、堆栈）；真实原因只写服务端日志。

失败响应示例：

```json
{
  "success": false,
  "error": "generation_failed",
  "message": "生成服务暂时不可用，请稍后重试。"
}
```

类别码定义如下，五个业务端点的服务异常 500 共用同一套与同样的安全文案（上面是 `/query` 的示例）：

| `error` | 含义 |
|---|---|
| `ingestion_failed` | 入库阶段失败（文档加载、切分、Embedding 或向量库写入） |
| `retrieval_failed` | 检索阶段失败（向量库或 embedding 不可用） |
| `generation_failed` | 生成阶段失败（LLM 上游不可用或返回异常） |
| `internal_error` | 请求处理中的未预期异常 |

| 状态码 | 触发条件 |
|---|---|
| `400` | 服务未初始化、缺少 `question` 或 `collection_name`、`k` 非整数或超出 `1`–`20`、请求体不是 JSON 对象 |
| `500` | 检索失败、生成失败或未预期异常（响应带 `error` 类别码） |

## 6. 集合信息与清空

### 6.1 查询集合信息

```http
GET /api/vector/collection_info?collection_name=agent_rag
```

```bash
curl "http://127.0.0.1:5000/api/vector/collection_info?collection_name=agent_rag"
```

响应：

```json
{
  "success": true,
  "database_info": {
    "milvus_host": "127.0.0.1",
    "milvus_port": "19530",
    "collection_name": "agent_rag",
    "is_initialized": true,
    "document_count": 12
  }
}
```

- `document_count` 来自 `Collection.num_entities`，读取前会 `flush()`。
- 集合不存在时 `document_count` 为 `0`；获取统计失败时 `database_info` 可能包含 `error` 字段，其值是固定文案 `集合统计暂时不可用`，不含 Milvus 地址、本地路径或堆栈。
- 缺少 `collection_name` 返回 400；服务异常返回 500 并带 `error` 类别码。

### 6.2 删除集合

```http
POST /api/vector/clear_collection
```

```bash
curl -X POST http://127.0.0.1:5000/api/vector/clear_collection \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "agent_rag"}'
```

**该操作调用 `drop_collection()` 删除整个 Milvus 集合（含数据与索引配置），不可撤销，且没有认证或审批保护；下次上传会按当前 schema 重建集合。** 端点名保留 `clear_collection` 以兼容既有调用方，但响应文案按「删除」口径表述。仅在确认集合不再需要时执行。

| 状态码 | 响应 |
|---|---|
| `200` | `{"success": true, "message": "集合 'agent_rag' 已删除（下次上传会重建）"}` |
| `400` | 服务未初始化、缺少 `collection_name`、请求体不是 JSON 对象 |
| `404` | `{"success": false, "message": "集合 'agent_rag' 不存在"}` |
| `500` | 删除失败（响应带 `error` 类别码与固定安全文案） |

## 7. 根路径

```bash
curl http://127.0.0.1:5000/
```

返回纯文本 `RAG Backend Service is Running!`，可用于确认 Flask 进程已启动；它不代表 Milvus 或模型可用。

## 8. Python 服务接口

服务层不依赖 Flask，可直接在脚本、测试或其他调用方中使用：

```python
from backend.composition import create_services

services = create_services()

# 同步检索（Flask 请求路径使用）
hits = services.retrieval.search_sync(
    "如何配置向量数据库？",
    namespace="agent_rag",
    top_k=5,
)
for hit in hits:
    print(hit.score, hit.content, hit.metadata)

# 生成问答
answer = services.generation.answer(
    "独立检索接口返回什么？",
    namespace="agent_rag",
    top_k=5,
)
print(answer.answer, answer.question_type, len(answer.sources))
```

### 8.1 异步 Retriever 契约

`Retriever` 是供 Bale 等外部调用方依赖的最小协议：

```python
import asyncio

from backend.composition import create_services

services = create_services()
hits = asyncio.run(
    services.retrieval.search(
        "SearchHit 包含什么？",
        namespace="agent_rag",
        top_k=5,
    )
)
```

- 异步接口通过 `asyncio.to_thread` 调用同步 Milvus 客户端。
- 独立脚本可以使用 `asyncio.run()`；**Flask 请求处理函数内不得嵌套启动事件循环**，应调用 `search_sync()`。
- `filters` 在 Service 层已支持等值匹配：`filters_to_expression()` 将其翻译为 Milvus 表达式（字段白名单 + 值转义，非法字段或类型直接拒绝），与 `FakeRetriever` 语义对齐，也可与旧 `filter_expression` 叠加。HTTP 接口尚未暴露 `filters`，仅 Python 服务调用方可直接使用。
- `FakeRetriever` 提供内存实现，支持 namespace 与 metadata 等值过滤，便于确定性测试。

### 8.2 返回模型

| 类型 | 字段 | 说明 |
|---|---|---|
| `SearchHit` | `content`、`score`、`namespace`、`metadata`、`source`、`chunk_id`、`document_id` | 检索证据；`score` 不是置信度 |
| `Answer` | `answer`、`question_type`、`sources` | 生成结果及其检索来源 |
| `Chunk` | `content`、`metadata` | 待写入向量存储的文本块 |

`GenerationService.answer()` 成功返回 `Answer`；检索或生成失败抛 [`backend/domain/errors.py`](../backend/domain/errors.py) 中的 `KnowledgeError` 子类，不再返回错误文案伪装的 `Answer`。

领域模型位于 [`backend/domain/models.py`](../backend/domain/models.py)，端口定义位于 [`backend/domain/ports.py`](../backend/domain/ports.py)。

## 9. 限制与兼容性

- 上传在请求内同步完成，大文件会占用请求线程；没有异步任务或进度查询。
- 没有幂等键、文档版本、SQL 元数据或对象存储；重复上传与失败重试可能产生重复数据。
- `filter_expression` 是底层表达式透传，不是安全的用户过滤语言。
- 删除集合（`clear_collection`）不可逆，也没有审计记录。
- 接口结构变更时应同步更新本页、[快速启动](quickstart.md)、[README](../README.md)与 Flask 回归测试。
