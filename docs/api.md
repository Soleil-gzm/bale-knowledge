# HTTP API 参考

所有接口挂载在 `/api/vector` 前缀下，基础地址默认 `http://localhost:5000`。

**通用约定**：

- 写操作（`upload_file` / `delete_document` / `clear_collection`）在服务端配置了 `API_KEY` 时，必须携带请求头 `X-API-Key: <key>`，否则返回 `401`；读操作（`search` / `query` / `task` / `documents` / `collection_info`）不校验。
- 成功响应统一为 `{"success": true, ...}`；失败为 `{"success": false, "error": <code>, "message": <文案>}`。
- 未配置生成端点时，`/query` 会返回 `generation_failed`；`/search` 不受影响。

---

## POST `/upload_file`（需认证）

异步入库。校验后立即落临时文件并排任务，**不等待解析完成**。

请求：`multipart/form-data`

| 字段 | 必填 | 说明 |
|---|---|---|
| `file` | 是 | 单个文件，扩展名限于 `.txt` `.md` `.pdf` `.csv` `.docx` `.xlsx`；`.doc` / `.xls` 会被拒绝；上限 20 MiB |
| `collection_name` | 否 | 命名空间，默认 `agent_rag` |

响应：

```json
{
  "success": true,
  "task_id": "5f3c…",
  "status": "pending",
  "message": "文件已接收，入库任务排队中"
}
```

可能错误：`400` 参数缺失 / 类型不支持、`413` 超过 20 MiB、`401` 缺少或错误的 `X-API-Key`。

## GET `/task/<task_id>`

查询入库任务状态（`pending` → `processing` → `completed` / `failed`）。

```json
{
  "success": true,
  "task_id": "5f3c…",
  "status": "completed",
  "chunk_count": 12,
  "namespace": "agent_rag",
  "error": null
}
```

`404`：任务不存在。

## GET `/documents?collection_name=<ns>`

列出该命名空间下的文档档案（含已软删除标记的排除在外）。

```json
{
  "success": true,
  "documents": [
    { "id": "…", "file_name": "runbook.pdf", "chunk_count": 12, "uploaded_at": "…" }
  ]
}
```

## DELETE `/documents/<doc_id>`（需认证）

软删除文档档案（标记 `deleted`）。当前版本向量不在 Milvus 侧按 `document_id` 物理清理；集合级清理见 `clear_collection`。

```json
{ "success": true, "message": "文档 … 已标记删除" }
```

`404`：文档不存在或已删除。

## POST `/search`

纯语义检索（不调用生成模型）。

请求体：

```json
{ "query": "如何重置集群", "collection_name": "agent_rag", "k": 5, "filter_expression": null }
```

| 字段 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `query` | 是 | — | 自然语言问题或关键词 |
| `collection_name` | 是 | — | 命名空间 |
| `k` | 否 | 5 | 返回条数，钳制在 1–20 |
| `filter_expression` | 否 | null | Milvus 标量过滤表达式 |

响应：

```json
{
  "success": true,
  "query": "如何重置集群",
  "results": [
    {
      "content": "…",
      "score": 0.712,
      "source": "runbook.pdf",
      "chunk_id": "c017",
      "document_id": "…",
      "page": 3,
      "metadata": { }
    }
  ]
}
```

## POST `/query`

检索 + 生成问答（需要配置 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`）。

请求体：

```json
{ "question": "如何重置集群？", "collection_name": "agent_rag", "k": 5 }
```

响应：

```json
{
  "success": true,
  "question": "如何重置集群？",
  "answer": "根据 runbook.pdf 第 3 页 ……",
  "question_type": "factual",
  "sources": [ /* 同 /search 的命中结构 */ ]
}
```

**拒答行为**：检索无结果或触发低分底线时，`answer` 为固定文案：

> 知识库中没有足够的相关资料，无法回答该问题。

此时 `sources` 为空数组，HTTP 仍为 `200`。

## GET `/collection_info?collection_name=<ns>`

返回集合统计信息（块数、索引状态等）。

## POST `/clear_collection`（需认证）

清空指定命名空间的全部数据与索引；下次上传会按当前 schema 重建。`404`：集合不存在。

---

## 错误码总览

| HTTP | body.error | 含义 |
|---|---|---|
| 400 | — | 参数缺失 / 非法（消息体说明具体字段） |
| 401 | — | 写接口 `X-API-Key` 缺失或不匹配 |
| 404 | — | 路由、任务或文档不存在 |
| 413 | — | 上传文件超过 20 MiB |
| 500 | `retrieval_failed` | 向量库或 Embedding 不可用 |
| 500 | `generation_failed` | 生成上游不可用或返回异常 |
| 500 | `ingestion_failed` | 文档加载 / 切分 / 向量化失败 |
| 500 | `internal_error` | 未预期异常（详情仅服务端日志） |
