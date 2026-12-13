# 架构与设计

## 分层总览

后端采用**依赖方向单向的四层结构**（架构约束由 `tests/test_architecture_split.py` 守护）：

```mermaid
flowchart TB
    subgraph Adapters["adapters（端口实现）"]
        A1["Flask API<br/>MCP Server<br/>Auth"]
        A2["Milvus Gateway<br/>Ollama Embedding<br/>OpenAI Generator"]
    end

    subgraph Services["services（应用编排与业务规则）"]
        S1["Ingestion / Worker"]
        S2["Retrieval"]
        S3["Generation / Collections"]
    end

    subgraph Domain["domain（纯类型定义）"]
        D1["models / ports"]
        D2["errors / constants<br/>abstention"]
    end

    Comp["composition.py<br/>唯一组装点：外部依赖只在这里接线"]

    Adapters -.->|实现 domain.ports| Services
    Services -->|依赖| Domain
    Comp -->|装配| Adapters
    Comp -->|装配| Services
```

**依赖规则**：

- `domain` 不导入任何外层模块，只放纯数据类（`Chunk` / `SearchHit` / `Answer`）、端口 Protocol（`VectorStore` 等）与领域异常（`KnowledgeError` 体系）；
- `services` 只依赖 `domain` 端口，不感知 Milvus / Ollama / Flask 的存在；
- `adapters` 是端口的具体实现（SDK 调用、HTTP 序列化），适配器之间不互相依赖；
- 除 `composition.py` 外，没有任何模块直接 `import` 另一个适配器。

## 进程入口

| 入口 | 作用 | 传输 |
|---|---|---|
| `python -m backend.server` | Flask Web 服务，全部 HTTP 接口 | HTTP `:5000` |
| `python -m backend.mcp_server` | 只读 MCP Server，单工具 `search_knowledge` | stdio（默认）/ streamable-http / sse |

两个入口共用同一个 `ServiceContainer`（由 `composition.create_services()` 组装），检索逻辑只有一份实现。

## 核心链路

### 入库（异步）

```mermaid
flowchart LR
    U["upload_file"] --> V["格式 / 大小校验"]
    V --> T["临时落盘"]
    T --> M["MetadataStore.create_task<br/>status=pending"]
    M --> R["立即返回 task_id"]

    W["IngestionWorker<br/>（后台串行）"] --> P["LangChainDocumentProcessor<br/>加载 + 切分（500 / overlap 50）"]
    P --> E["Ollama Embedding 向量化"]
    E --> VS["MilvusVectorStore 写入<br/>（按 namespace 分集合）"]
    VS --> ST["pending → processing<br/>→ completed(chunk_count) / failed"]
```

- 上传层**不等待入库完成**，避免大文档阻塞 HTTP 请求；
- Worker 串行消费，Embedding 与 Milvus 写入的并发压力可控；
- 旧版 Office 格式（`.doc` / `.xls`）在上传层直接拒绝——纯 Python 无法可靠解析。

### 检索

```mermaid
flowchart TB
    Q["search / query"] --> RS["RetrievalService.search_sync"]
    RS --> R1["1. 向量召回 top_candidate<br/>（Milvus COSINE）"]
    R1 --> R2["2. 按 SIMILARITY_THRESHOLD<br/>过滤弱相关块"]
    R2 --> R3["3. 截取 top_k（1–20，默认 5）"]
    R3 --> H["SearchHit[]<br/>content / score / source<br/>chunk_id / page / document_id"]
```

- 阈值与 `top_k` 校验复用同一套常量（`domain.constants`），MCP 与 HTTP 口径一致；
- `score` 只用于过滤，**不是答案置信度**；
- 拒答判定（`abstention.should_abstain`）由生产与评测共用同一份函数，避免口径漂移。

### 问答（生成）

```mermaid
flowchart TB
    G["GenerationService.answer"] --> C{"召回为空 /<br/>触发低分底线？"}
    C -->|是| A["返回固定拒答文案<br/>（不调用 LLM）"]
    C -->|否| LLM["OpenAICompatibleGenerator<br/>（任意 OpenAI 兼容端点）"]
    LLM --> ANS["Answer(answer, question_type,<br/>sources[SearchHit…])"]
```

- 生成失败归一化为 `generation_failed` 错误响应，不伪装成成功答案；
- 答案附带全部检索证据，调用方可逐条核对引用。

## 可选扩展（默认关闭）

| 扩展 | 开关 | 说明 |
|---|---|---|
| doc2query | `DOC2QUERY_ENABLED` | 入库时为每个块生成伪问题并入索引；检索链路不感知。注意会整体抬高 COSINE 分数，启用后阈值建议重扫到 0.60 |
| 低分拒答底线 | `ABSTAIN_MIN_SCORE` | top1 分数低于底线时直接拒答；留空关闭 |
| 写操作认证 | `API_KEY` | 配置后写接口校验 `X-API-Key`，读接口不拦 |

> 重排（Qwen3-Reranker）、混合 RRF 检索、查询改写目前**只存在于 `eval/` 评测侧**。按「评测验证有效才上生产」的约定，未接入生产组合根；前置条件见 [eval/README.md](../eval/README.md)。

## 错误模型

领域异常（`backend/domain/errors.py`）对外只暴露类别码与安全文案：

| code | 触发阶段 | 对外文案 |
|---|---|---|
| `retrieval_failed` | 向量库或 Embedding 不可用 | 检索服务暂时不可用，请稍后重试 |
| `generation_failed` | LLM 上游不可用 | 生成服务暂时不可用，请稍后重试 |
| `ingestion_failed` | 文档加载 / 切分 / 向量化失败 | 文档处理失败，请检查文件内容或稍后重试 |
| `internal_error` | 未预期异常 | 服务处理失败，请稍后重试 |

原始异常只写服务端日志，不回显堆栈、Key 或上游 URL。

## 测试约定

- `tests/test_architecture_split.py`：守护分层依赖方向，违反即失败；
- `tests/test_*` 其余文件按适配器 / 服务 / API 分层组织；
- 真实向量链路用 Milvus Lite（本地文件库）做冒烟测试，不需要网络版 Milvus；
- 评测框架自身正确性由 `tests/test_eval.py` 保证。
