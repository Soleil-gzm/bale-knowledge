# 设计与实现漂移审查（2026-11-30）

范围：`backend/`（生产链路）、`eval/`（评测侧）、`frontend/src/`、`docs/`。审查阶段为只读；全部修复记录见下节（含低优先级口径收尾 ⑥、2026-12-01 补记的 ⑦⑧⑨，以及 2026-12-02 的去品牌化 ⑩）。

方法：分层依赖方向核对、模块引用扫描、端到端异常路径走查、文档声称与代码逐条对照、默认依赖实测。

## 结论

分层没有漂移：`backend/domain` 不 import 任何外层模块，`backend/services` 只依赖 `domain`，生产代码不 import `eval/`，`RerankVectorStore` / `HybridVectorStore` / `rrf_fuse` 只存在于评测侧。组合根 `composition.py` 是设计上的唯一依赖装配点；**但本次审查漏核了 `vector_retriever.py` 自行 `new` 一套服务的第二装配点**——当时只核对「检索逻辑是否已委托给 services」，没核对「服务实例从哪里来」。该遗漏于 2026-12-01 补查：先收敛为 container 注入（⑦），随后删除旧门面（⑧）；现 `composition.py` 为唯一装配点。同日又把 `VectorDatabaseManager` 拆为配置 / Embedding / 文档 / 向量库四个组件，文档链与向量链不再共享实例（⑨）。

漂移集中在**「策略只落实了一半」**和**「声称的能力缺依赖/缺测试」**两类，共 10 项（高 2 / 中 4 / 低 4），其中 2 项会直接让用户踩到。高优先级 2 项、「错误信息安全化」1 项、「删除死代码」1 项与「Embedding 失败类别码」1 项已先行修复；剩余 1 项中等与 4 项低优先级「口径」问题（含收尾时补记的 MCP `openWorldHint` 文档口径）也于同日收尾，10 项全部完成，记录见下节。2026-12-01 追加补记**第 11 项（高：旧门面第二组合根）**，属于本次审查的漏网项，同样已修复，见 ⑦；同日另完成两次主动清理（删除门面与 manager 零调用职责见 ⑧，按方案 A 拆分 manager 见 ⑨）。

## 修复记录（2026-11-30）

**① Office 上传**——改为「保留真正能解析的格式，其余明确拒绝」：

- 新增 `backend/adapters/office_documents.py`：`.docx` 用 `docx2txt` 抽正文，`.xlsx` 用 `openpyxl` 按工作表抽取（空行跳过、单元格制表符分隔）。不引入 `unstructured`（它需要 libreoffice/pandoc 等系统依赖）。
- `requirements.txt` 增加 `docx2txt==0.9`、`openpyxl==3.1.5`，默认安装即支持 DOCX/XLSX。
- 白名单改为 `.txt/.md/.pdf/.csv/.docx/.xlsx`；`.doc/.xls` 在上传层返回 400 并提示「请另存为 `.docx`/`.xlsx` 后上传」，不再等到解析阶段被包成「文件内容有问题」。
- `load_document` 的分派从 LangChain 可选 Loader 改为显式调用适配器，旧版格式在适配器内也会被拒绝（内部调用方绕过 HTTP 时同样生效）。
- 实测：真实服务 + milvus-lite + ollama 上传 `spec.docx` / `fields.xlsx` 成功，检索命中来源与内容正确；`.doc` 返回 400 与预期文案。
- 顺带发现并规避一个存储约束：Milvus 集合字段由首次写入决定，后加的自定义 metadata（如 `sheet`）会被静默丢弃，因此多工作表时把表名写进正文而非 metadata。

**② 启动 fail-fast**——`init_vector_system()` 不再返回 `False`，失败即抛 `StartupError`（含原因与三条排查提示）；`register_vector_routes()` 不再吞掉结果，`create_app()` 因此失败，`python -m backend.server` 捕获后打印「启动失败」并以退出码 1 终止。

- 实测两条路径：非法 `EMBEDDING_PROVIDER` → 退出码 1；`MILVUS_DB_PATH` 指向不存在的目录 → 退出码 1，stderr 给出「Open local milvus failed, dir ... not exists」。修复前这两种情况都会「启动成功、接口全部 400」。
- 测试新增 3 项：初始化失败抛 `StartupError`、路由注册向上传播、`create_app` 拒绝启动。

**③ 错误信息安全化推广到全部端点**——原先只有 `/query` 不回显 `str(exc)`：

- `backend/api_integration.py` 新增 `failure_response(exc, *, context)`，五个端点（`/query`、`/upload_file`、`/search`、`/collection_info`、`/clear_collection`）的服务异常统一走它：领域异常保留 `error` 类别码与安全 `message`，其余归一化为 `internal_error` + `KnowledgeError.public_message`，真实异常只经 `logger.exception` 写服务端日志。蓝图 `errorhandler(500)` 也补上 `error` 码。
- `/search`、`/clear_collection` 改用 `get_json(silent=True)` + `isinstance(data, dict)`，非 JSON 请求体与数组/空对象都返回 400 JSON，不再抛 Werkzeug 异常返回 HTML；参数校验移出 `try`，与 `/query` 口径一致。
- 补上审查时漏看的旁路：`vector_db_manager.get_database_info()` 会把 `str(e)` 塞进成功响应的 `database_info.error`（200 里泄漏 Milvus 地址/本地路径）。现改为固定文案 `集合统计暂时不可用`，真实原因仍写日志。
- 新增 `tests/test_api_errors.py` 14 项：五个端点 × 未预期异常、领域异常保留类别码、非法请求体 400 JSON、统计错误文案去敏。测试 209 → **223 passed, 1 skipped**。

**④ 删除 350 行死代码**——`backend/document_loader.py` 已用 `git rm` 移除：

- 删除前复核：全仓 `.py` / `.md` 引用扫描为零；`backend/__init__.py` 未导出；无 `importlib` / `__import__` 动态加载；两个导入守卫测试只限制外部 SDK，不涉及该模块；顶层符号仅 `DocumentLoader` 类与 `main()` 演示函数，无被复用的常量。
- 该文件与 `vector_db_manager.load_document` / `split_documents` 是同一套 Loader 的重复实现，还额外带模块级 `logging.basicConfig`、教程遗留的 `load_academic_csv` 和 `main()`，无独有能力。
- 影响面：生产链路、评测、测试均不引用，删除后全量测试仍为 **223 passed, 1 skipped**，测试数量不变（无针对死代码的用例需要迁移）。

**⑤ Embedding / 写入失败的 `error` 码归属**——选择方案 A「在 `ingest_file` 包装」，让实现追上已有的设计意图，而不是把文档降级为"我们做不到"：

- `backend/services/ingestion.py` 的 `store.add` 外包异常：`KnowledgeError` 原样透传（不二次包装），其余异常包成 `IngestionError(cause=exc)`。写入阶段内部包含 Embedding 与 Milvus 写入，底层 SDK 抛的原始异常此前直接落到 `internal_error`。
- 理由：`IngestionError` 的类 docstring、`get_embedding()`、`code-audit.md` 的 P2-6 都已认定 Embedding 属于入库失败，只是真实写入链路漏接；且 ollama 未启动 / 模型未拉取是最常见的运维故障，应有专属类别码。选 B（改文档两分法）看似零代码，实际要同步改 `IngestionError` docstring、P2-6、`api.md:65/73`、补码表，还会留下「类型说 A、文档说 B」的新矛盾。
- 补上 `docs/api.md:188` 错误码表中一直缺漏的 `ingestion_failed` 行（原表只有 3 个码），并把 `:65`、`:73` 的枚举改为「加载/切分/Embedding/写入统一 `ingestion_failed`」。
- 新增 3 项测试：服务层 `store.add` 抛原始异常 → `IngestionError`（校验 `cause` 保留且不泄漏）、`KnowledgeError` 不被二次包装、HTTP 层用真实 `IngestionService` + 失败 `VectorStore` 断言 `error: ingestion_failed`。原有 `test_p2_hardening.py:221` 用 FakeIngestion 直接抛异常，绕过了 `store.add`，因此一直没覆盖真实路径。测试 223 → **226 passed, 1 skipped**。

**⑥ 低优先级口径收尾**——把「实现没错、但默认值与说法容易误读」的 5 项一次对齐，均不改功能行为：

- **`DEFAULT_TOP_K` 常量唯一**：新增 `backend/domain/constants.py` 存放 `MIN_TOP_K` / `MAX_TOP_K` / `DEFAULT_TOP_K`，`services/retrieval.py` 从领域层导入并沿用原有导出名（外部调用方导入路径不变）；`RetrievalService.search_sync/search`、`GenerationService.answer`、`domain/retriever.py` 协议、`domain/testing.py`、`mcp_server.py` 的 `RetrievalPort` 共 7 处默认值改为引用常量，不再硬编码 5。常量放领域层，是为了让协议签名能引用它而不反向依赖 `services`。
- **日志配置收敛到入口**：移除 `vector_db_manager.py` 与 `api_integration.py` 的模块级 `logging.basicConfig`（import 即改宿主级别）；`backend/server.py` 的 `__main__` 与 `mcp_server.main()` 成为唯一配置点。`mcp_server.main()` 把 `load_dotenv()` 挪到 `basicConfig()` 之前，`backend/.env` 里的 `LOG_LEVEL` 现在与 shell export 一样生效（后者优先），`docs/configuration.md` / `docs/mcp.md` / `.env.example` 已注明。
- **`max_results` 口径显式化**：`DEFAULT_MAX_RESULTS` 改为绑定 `MAX_TOP_K`（值仍为 20），把「默认配置下截断为恒等操作」写成代码意图而非遗漏；README、架构文档与 code-audit 的 P2-3 条目改为「默认不额外截断，只有显式调小或评测侧放开候选数时才生效」，不再用「真正生效」这类容易误读的说法。
- **`clear_collection` 文案**：响应从「集合 'xxx' 已清空」改为「集合 'xxx' 已删除（下次上传会重建）」，函数 docstring、失败日志上下文、`VectorStore.clear` 契约与 README / api / quickstart / configuration / architecture / mcp 文档统一为「删除集合」（端点名保留以兼容调用方）；`tests/test_collection_lifecycle.py` 断言同步。
- **MCP 只读标注口径**：代码一直设了 `openWorldHint=False`，但 `docs/mcp.md` 只列了另外三项；现补齐并说明「不访问开放世界，只检索本地知识库集合」，两处既有 MCP 测试断言一并补上。

新增 5 项测试（默认值共享与无硬编码、`LOG_LEVEL` 加载顺序、库模块不配 root logger / 入口负责配置）；全量测试 **234 → 239 passed, 1 skipped**。

**⑦ 补记：旧门面是第二组合根（2026-12-01，已修复）**——按方案 A「门面只做结构转换，装配交给 container」收尾：

- 发现：pull 公司电脑的 2 个提交后复核「一份 retrieval 多处复用」时发现。`backend/vector_retriever.py` 构造函数把 `similarity_threshold=0.5` / `max_results=10` 写死，并自行 `new` 了 `MilvusVectorStore` / `RetrievalService` / `GenerationService` / `CollectionService` / `OpenAICompatibleGenerator`；既不读 `SIMILARITY_THRESHOLD` 与 `ABSTAIN_MIN_SCORE`，`max_results` 也与 `composition.py` 的 `DEFAULT_MAX_RESULTS = MAX_TOP_K = 20` 不一致；`search_similar_content(k=None)` 取 `top_k=10`（HTTP / MCP 是 5），`answer_question(k=5)` 又硬编码 5。
- 审查为何漏掉：`4eeb93b refactor(compat): delegate legacy retriever to services` 只把**检索逻辑**委托给了 services，保留了自行组装的构造函数——「委托了逻辑，没委托配置」；文档同时存在 `architecture.md:237`「唯一组装点」与 `:18`「保留旧 Python 入口」两种说法，当时按「已委托」放过。
- 影响面：全仓与上游 harness 项目扫描显示**零生产调用方**（`api_integration.py` / `mcp_server.py` / `server.py` / `eval/` / harness 均不引用），只剩 `tests/test_retrieval.py` 3 处、`QuestionClassifier` 与 `main()` 自测。属潜伏漂移：照文档用旧入口会拿到不同结果条数、忽略环境变量且永不拒答，不是已发生的线上不一致。
- 改动：`__init__` 改为接收 `ServiceContainer | None = None`（不传则走 `create_services()`），删掉 5 处 `new`、模块级 `load_dotenv` 与 `RetrievalResult` / `_generate_answer_with_llm` / `get_statistics` 等零引用残留；两处 `k` 默认值统一引用 `DEFAULT_TOP_K`；`main()` 走 `create_services()`。门面不再暴露 `similarity_threshold` / `max_results`，阈值、上限、拒答底线一律沿用 container。
- 测试：`test_retrieval.py` 两处构造改为注入 fake container，删掉 `VectorRetriever.__new__` 手工塞服务的 hack；新增 3 项回归——门面共享 container 服务且无自带阈值、默认构造走组合根、`ABSTAIN_MIN_SCORE` 经门面仍生效。全量测试 **239 → 242 passed, 1 skipped**。
- **后续处理**：这两条剩余技术债随即在同日的清理（⑧）中收尾——旧门面直接删除；manager 里零调用的旧入口与演示 `main()` 删除。结构性职责拆分随后在 ⑨ 按方案 A 完成。

**⑧ 清理：删除旧门面与 manager 零调用职责（2026-12-01，已删除）**——在 ⑦ 收敛装配后，按「不需要就删」把两条剩余技术债清到最小：

- 旧门面 `backend/vector_retriever.py`：`git rm` 删除。删前复核全仓与上游 harness 项目零生产调用方，残留引用只在 `tests/test_retrieval.py`（3 处）、`tests/test_p2_hardening.py` 的 `QuestionClassifier` 与文件自带 `main()` 自测；`RetrievalResult` / `_generate_answer_with_llm` / `get_statistics` 已在 ⑦ 先行清掉。
- 测试迁移：`test_retrieval.py` 删掉 4 条门面用例，把「阈值过滤不遮挡过滤表达式」改为直接测 `RetrievalService` + `MilvusVectorStore`（保留等价覆盖）；`test_p2_hardening.py` 删掉 `QuestionClassifier` 委托用例（`test_classify_question_is_heuristic` 已直接覆盖 `GenerationService.classify_question`）。
- `VectorDatabaseManager` 删除 5 处零调用旧入口：`_load_existing_db()`（`__init__` 里的调用早已注释）、`process_file()`、`process_csv_data()`、`get_embedding()`、模块自带 `main()` 演示脚本；随之删掉只为 `main()` 存在的 `import json` 与 `__init__` 里的两行注释。文件 **573 → 412 行**，方法 19 → 15。
- 两处仍用 `process_file()` 的测试改为显式走生产同款三步（`load_document` → `split_documents` → `add_documents_to_db`）：`test_document_ingestion.py` 与 `test_milvus_smoke.py`；`test_p2_hardening.py` 里针对 `get_embedding` 的回归用例一并删除。
- **边界（当时）**：manager 仍混合连接 / 缓存 / loader / 切分 / 检索五类职责，但剩下的都是被实际调用的，删无可删；从调用方视角看外部无感、收益递减，故 ⑧ 未做结构性拆分。该判断在 ⑨ 中按构造视角修正并完成拆分。
- 文档：README 目录树、architecture 原则 6 / 4.3 / 8.5 / 测试覆盖表、development 4.4、code-audit 的 P2-6 与测试基线同步。测试 **242 → 236 passed, 1 skipped**（-6 条门面/死方法专属用例，无覆盖损失：等价路径由服务层测试承接）。

**⑨ 拆分 manager：配置集中、两条链独立（2026-12-01，方案 A）**——⑧ 之后 manager 仍有 412 行 / 15 个方法，混合配置读取、连接、Embedding 校验、文档解析切分、集合缓存与读写。从**构造视角**复核发现三个真实缺陷，上一阶段「外部无感、收益递减」的判断只覆盖了调用方视角，本次修正：

- `load_document()` 是纯本地操作，却挂在「构造时必须连 ollama（还会真发一次 `embed_query("test")`）+ 连 Milvus」的类上；想单独复用只能 `VectorDatabaseManager.__new__()` 绕过构造，全仓 15 处这种 hack。
- `composition` 把**同一个实例**同时注入两个适配器，文档处理器因此隐式依赖 embeddings 与连接状态。
- 外部装配不止生产一处：`eval/backends.create_milvus_store()` 也直接构造 manager。

改动（`domain/ports.py` 与 `services/` 一行未改）：

- 新增 `backend/config.py`：`MilvusSettings`（frozen dataclass）+ `from_env()` 集中读取全部环境变量；组件只读传入的快照，不再各自 `os.getenv`。
- 新增 `backend/adapters/embeddings.py`：`build_embeddings(settings)` 负责选型与启动验证，失败直接抛错、不静默回退外网模型。
- 新增 `backend/adapters/documents.py`：`load_document` / `split_documents` 与 `LangChainDocumentProcessor`（直接实现 `DocumentProcessor` 端口，产出 `Chunk`）；纯本地，构造不需要 Embedding 或 Milvus 连接。
- 新增 `backend/adapters/milvus.py`：`MilvusGateway` 负责连接参数、Embedding、按集合隔离的 store 缓存与原生 add/search/info/clear；提供 `set_store` / `cached_store` 供测试注入，构造支持 `embeddings=` 与 `connect=False`。
- `stores/vector.py` 改持 `MilvusGateway`；`composition.create_services()` 先构造 `MilvusSettings`，再装配两条独立链；`eval/backends.create_milvus_store()` 同步；删除 `vector_db_manager.py` 与 `adapters/legacy_documents.py`。
- 测试：约 10 个文件改造，清除全部 `__new__` hack 与类方法 monkeypatch；`FakeManager` 拆为 `FakeGateway`；`test_composition` 子进程断言改为检查 `backend.adapters.milvus` / `documents` / `config` 不被 Flask Adapter 间接加载；`test_logging_hygiene` 改用新模块名；新增 `tests/test_architecture_split.py` 5 项回归（配置集中、Gateway 可无网络构造、文档链独立、两链不共享实例、文档模块不加载 Milvus SDK）。全量测试 **236 → 241 passed, 1 skipped**。
- 文档：README 目录树、architecture（原则 7 / 分层图 / 3.1 表 / 4.3 / 5.1 / 5.2 / 8.5 / 10）、configuration、development、code-audit 同步。
- **边界**：不做 `CollectionGateway` 领域端口（方案 C）——`services/` 本就不接触 LangChain `Document`，多一层隔离收益很小；生产化能力仍按原计划后置。至此 ⑧ 记录的两条剩余技术债（manager 职责混合、旧门面未退场）全部闭环。

**⑩ 去品牌化：删外部 Embedding 分支、生成端改为厂商无关（2026-12-02）**——按「代码不绑定任何厂商或模型品牌」的口径，清理 ⑨ 之后仍残留的两类品牌耦合：

- **Embedding 侧**：删除外部 Embedding SDK 分支与 `dashscope==2.1.1` 依赖；`MilvusSettings` 去掉 `embedding_model` / `dashscope_api_key`，`embedding_provider` 保留但只接受本地推理服务。`create_services()` / `init_vector_system()` / `create_milvus_store()` 的同名参数一并删除，装配签名收窄到 3 个 Milvus 参数。
- **生成侧（重点）**：原先一个 Key 变量同时服务 Embedding 与 LLM，改为中性的 `LLM_API_KEY`，与 `LLM_BASE_URL` / `LLM_MODEL` 一起收进 `MilvusSettings`；三者默认全空，`OpenAICompatibleGenerator` 改为构造时注入配置、不再自读环境变量，也不再硬编码任何厂商 URL 或模型名。端点或模型缺失时 `/query` fail-fast（日志写明缺哪项），`/search` 不受影响；启动阶段补一条 warning。
- **评测侧**：`--rewrite-model` 与 `query_rewrite.DEFAULT_MODEL` 去掉写死的生成模型名，启用改写时必须显式指定；`Qwen3-Reranker` 作为实验对象与历史报告里的模型名保留（属实验事实，不是通用组件的品牌绑定）。
- **配置 / 文档 / 语料**：`.env.example`、README、configuration、quickstart、architecture、eval README、golden set 一条语料全部同步；`code-audit` 只加状态注记、不改历史结论。
- **验证**：新增 `tests/test_provider_neutrality.py`（源码不含品牌词、LLM 配置默认空、任意服务可注入、生成器不读 env、缺配置 fail-fast）；删 2 条外部 provider 专属用例，改造 4 处 `setenv`。全量测试 **241 → 249 passed, 1 skipped**。
- **边界**：Embedding 仍保留本地推理服务的默认模型名 `qwen3-embedding:0.6b`（可用 `OLLAMA_EMBEDDING_MODEL` 换任意模型），它是评测基线与 1024 维约定的一部分，不是厂商绑定；`OpenAICompatibleGenerator` 中的 OpenAI 指接口格式与客户端 SDK，不是模型品牌。

## 高：Office 上传声称支持，默认安装下必定失败（已修复）

| 位置 | 声称 | 事实 |
|---|---|---|
| `README.md:20`、`docs/quickstart.md:173` | 支持 DOC/DOCX/XLS/XLSX（"需安装相应可选 Loader 依赖"） | `requirements.txt` 里没有 `docx2txt`、`unstructured`，也没给安装命令 |
| `backend/api_integration.py:26,92` | 白名单放行 `.doc/.docx/.xls/.xlsx` | 全部进入 `load_document`，缺依赖时抛异常 |
| `backend/vector_db_manager.py:279-282` | `.doc` 与 `.docx` 共用 `Docx2txtLoader` | `docx2txt` 只解析 OOXML，`.doc` 是 OLE 复合文档，即使装了依赖也解不开 |

实测（当前环境）：`UnstructuredExcelLoader` 构造即 `ModuleNotFoundError: No module named 'unstructured'`；`Docx2txtLoader` 在 `load()` 阶段 `import docx2txt`，同样缺失。异常被 `IngestionError` 包成"文档处理失败，请检查文件内容或稍后重试"，**把缺依赖说成文件有问题**。

`tests/` 里没有任何 docx/xlsx/doc 用例，所以这条一直没被暴露。

建议之一（择一）：把 `.doc` 从白名单移除并说明只支持 `.docx`；把 `docx2txt`、`unstructured` 写进 `requirements.txt`（或新增 `requirements-office.txt`）并在 quickstart 给出命令；把 `IngestionError` 的文案区分"依赖缺失"与"文件损坏"。

## 高：启动失败被静默吞掉，服务"起来了但全 400"（已修复）

`backend/api_integration.py:47-69` 的 `init_vector_system()` 捕获所有异常后只 `logger.error` 并 `return False`；`register_vector_routes()`（同文件 326-335 行）忽略返回值。`backend/server.py:13` 照常完成 `create_app()`。

结果：Milvus 连不上、ollama embedding 不可用、provider 拼错时，Flask 仍然启动成功，所有接口返回 `400 向量系统未初始化`。而 `docs/configuration.md:179` 的「启动失败与排查」表描述的是"启动时报错"（`本地 ollama Embedding 不可用`、`不支持的 EMBEDDING_PROVIDER` 等），实际体验与之不符。

这也削弱了 `_init_embeddings()` 里"失败直接抛错、不静默回退"的设计意图——异常确实抛了，但被上层吞掉。

建议：`register_vector_routes` 在初始化失败时 `raise`（或 `app.config['STARTUP_FAILED']` + 拒绝注册路由），让 `create_app()` 直接失败退出。

## 中：错误信息安全化只覆盖 `/query`（已修复）

`P1-2` 把 `/query` 改造成不泄漏 `str(exc)`（`api_integration.py:165-178`），但同一文件另外三处仍是原样回显：

- `/search`：`logger.error(f"搜索API错误: {str(e)}")` + `'message': f'搜索失败: {str(e)}'`（230、233 行）
- `/collection_info`：`'message': f'获取数据库信息失败: {str(e)}'`（262、265 行）
- `/clear_collection`：`'message': f'清空数据库失败: {str(e)}'`（302、305 行）

Milvus 连接异常通常带 host/port，本地库异常带绝对路径，这些都会直接回显给前端。同时 `/search`、`/clear_collection` 用 `request.get_json()`（非 silent），非 JSON 请求会抛 Werkzeug 异常返回 HTML，而 `/query` 已改为 `get_json(silent=True)` + 400 JSON。

`docs/review/code-audit.md:74` 只声称 `/query` 已修复，表述本身没错，但同文件没有记录"其余三处待办"，容易被读成整条链路已安全化 → 本次已在 code-audit 的 P1-2 条目补全「全端点统一」的说明。

审查时另有一条旁路未被记录：`get_database_info()` 统计失败时把 `str(e)` 写入成功响应的 `database_info.error`，属于 200 响应里的泄漏，一并改为固定文案。

## 中：Embedding / 写入失败的 `error` 码与文档不符（已修复）

`docs/api.md:65` 写"加载、切分或 **Embedding** 失败会抛 `IngestionError`，接口返回 `error: ingestion_failed`"。实际只有前两者成立：

- `vector_db_manager.load_document` / `split_documents` 捕获异常后抛 `IngestionError`（291-293、302-304 行）；
- `add_documents_to_db` 捕获后 `raise` **原始异常**（341-343 行），`IngestionService.ingest_file` 也不包装（`services/ingestion.py:22`）。

因此 embedding 服务不可用、Milvus 写入失败时，`/upload_file` 走的是 `except Exception` 分支，返回 `error: internal_error` + 通用文案。文档接着说"未预期异常带 `internal_error`"（`api.md:73`），所以行为本身自洽，只是 `api.md:65` 的枚举把 Embedding 归错了类。

对使用方的影响：按 `ingestion_failed` 做重试/提示逻辑的客户端，接不到 embedding 故障这一类最常见的失败。

建议（二选一）：A. 在 `ingest_file` 把 `store.add` 的异常也包成 `IngestionError`（语义更对：入库阶段失败）；B. 把文档的枚举改成两分法。→ 本次按 **A** 执行，理由与改动见修复记录 ⑤；`docs/api.md` 的枚举和错误码表已同步。

## 中：`backend/document_loader.py` 是 350 行死代码（已删除）

全仓库引用扫描（`backend/`、`tests/`、`eval/`）显示该模块零引用。它与 `vector_db_manager.py` 的 `load_document`/`split_documents` 是同一套 Loader 的重复实现，另外还带：

- 模块级 `logging.basicConfig(level=logging.INFO)`，import 即覆盖宿主日志配置；
- `main()` 演示脚本与教程遗留的 `load_academic_csv`；
- 支持的扩展名集合（txt/csv/pdf/docx/xlsx）与生产实现一致，没有独有能力。

保留它会让后来者误以为它是加载入口，实际改这里不会影响任何行为 → 本次已删除，处理过程见修复记录 ④。

## 中：默认值在多处硬编码，常量不唯一（已修复）

`DEFAULT_TOP_K = 5` 定义在 `backend/services/retrieval.py:17`，但同一个 5 还写在：

- `RetrievalService.search_sync(top_k: int = 5)`（同文件 77 行）
- `RetrievalService.search(top_k: int = 5)`（同文件 117 行）
- `GenerationService.answer(top_k: int = 5)`（`generation.py:38`）
- `Retriever.search(top_k: int = 5)` 协议（`domain/retriever.py:17`）
- `backend/mcp_server.py` 用的是 `DEFAULT_TOP_K`（这一处是对的）

改 `DEFAULT_TOP_K` 时，前四处不会跟着变；`MAX_TOP_K` 与 `MIN_TOP_K` 则只有一处定义，说明这不是有意为之，是遗漏。

## 低：`max_results` 在生产默认配置下恒不触发（已修复口径）

`search_sync` 先按 `top_k` 取候选，再 `hits[:self.max_results]`（`retrieval.py:92-99`）。`max_results` 默认 20，而 `top_k` 上限就是 20，所以默认配置下这个截断永远是恒等操作。测试 `test_max_results_truncates_hits_after_threshold` 用 `max_results=3` + `top_k=8` 才能验证到它。

语义实现本身是对的，只是 README:5 的"`max_results` 真正生效"容易让读者以为它默认在限流。

## 低：模块级日志配置污染（已修复）

`backend/vector_db_manager.py:46` 的 `logging.basicConfig(level=logging.INFO)` 在 import 时执行（另一处 `document_loader.py:23` 已随死代码删除，见修复记录 ④）。服务端恰好想开 INFO，但 MCP（stdio）与评测 CLI import 同一模块时会被强制改级别；`backend/mcp_server.py` 自己又配了一遍日志，顺序依赖 import 先后。

同一处还有顺序问题：`backend/mcp_server.py:190-195` 先用 `os.getenv("LOG_LEVEL", "INFO")` 配日志，**之后**才 `load_dotenv(backend/.env)`。因此写在 `backend/.env` 里的 `LOG_LEVEL` 不生效，只有 shell 里 export 的才生效；而同文件其余变量（如集合名）都靠 `.env` 提供。`docs/configuration.md` 的 env 总表没有区分"哪些变量必须在 shell 里设"，容易踩。

## 低：`clear_collection` 的文案与实际动作（已修复）

`clear_database()` 执行的是 `utility.drop_collection()`（`vector_db_manager.py:505-521`），集合连同索引配置一起删除，下次上传会重建。响应文案是"集合已清空"，`docs/api.md:240` 已明确写"删除整个 Milvus 集合及其中数据"，文档无错，仅文案措辞可能让人以为集合还在。

## 低：文档数字与表述滞后（本次已同步）

- `docs/review/code-audit.md:12` 的测试基线写 `189 passed`，实际 `197 passed, 1 skipped`（新增重排相关 8 项后未同步）→ 已改为 197。
- `docs/architecture.md:7` 与 `docs/README.md:5` 描述"混合检索只在评测侧"时只提了词法 + 向量 RRF，没提 `Qwen3-Reranker` 重排实验 → 已补全。
- `docs/quickstart.md:73` 写 `FLASK_HOST` 默认 `127.0.0.1`，代码是 `0.0.0.0`（`server.py:28`），`.env.example` 里给的才是 `127.0.0.1` → 已在表格里区分"代码默认"与"示例值"。
- `README.md:5` 说"完成两组对照实验"，实际是三组（混合召回、低分拒答、交叉编码器重排）→ 已改为三组。

## 已核对无漂移的项

- 分层依赖方向：`domain` → 无外层依赖；`services` → 仅 `domain`；`adapters` 可反向依赖 `vectordb_manager`（这是遗留地基，已在架构文档标注）。
- 评测生产边界：`backend/` 无任何 `import eval`，`HybridVectorStore`/`RerankVectorStore`/`rrf_fuse` 未进组合根。
- 环境变量：代码读取的 21 个变量与 `.env.example` 一致（`RERANK_MODEL_PATH` 仅评测 CLI 使用，已在 `eval/README.md` 单独说明）。
- 上传白名单与文档声称的格式集合一致（Office 依赖与 `.doc` 解析问题已修复，见修复记录 ①）。
- 五个端点的服务异常统一为 `success:false` + `error` 类别码 + 500 + 固定安全 `message`，与 `docs/api.md:9` 一致；参数校验类 400/413/404 与「未产生文本块」的 500 不带 `error`（已在文档中明确）。
- `docs/mcp.md:34` 的"参数错误 / 后端故障归一化为 `isError=true`"与 `run_search` + FastMCP 的实际行为一致。
- `k` 的 1..20 校验在 HTTP 与 MCP 复用同一组常量。

## 附录：当前阶段与剩余内容

**阶段判断：功能闭环的本地单机版，评测闭环完整，生产化未启动。** 不是"半成品 demo"——上传→切分→入库→检索→带来源生成的主链路、协议集成（MCP / harness 内置工具）、评测回归都是通的；也不是"可上线的服务"——认证、异步、多租户都没做。

已完成（有测试覆盖，可演示）：

| 能力 | 状态 |
|---|---|
| 上传 → 解析（TXT/MD/PDF/CSV/DOCX/XLSX）→ 切分 → ollama embedding → Milvus 写入 | 通，`/upload_file` 含大小与类型校验；旧版 DOC/XLS 明确拒绝 |
| 单路向量检索 + 相似度阈值 + 结构化 `filters`（服务层） | 通，阈值 0.5 有评测依据 |
| 带来源生成（OpenAI 兼容，可切 ollama）+ 严格拒答提示词 | 通，失败返回显式错误码 |
| 多集合并发隔离、块/文档级引用坐标 | 通 |
| HTTP API 6 个端点 + Vue 单页对话界面 | 通，浏览器实测过 |
| 只读 MCP server（1 个工具）+ harness 内置工具 | 双路径均实测 |
| 评测框架：4 后端（词法 / 向量 / hybrid / +rerank）、拒答策略对比、阈值扫描 | 通，报告齐全 |
| 测试 243 passed / 1 skipped（2026-12-13 实测；249 → 243 为删除旧门面/死方法专属用例所致，无覆盖损失） | 通 |

半成品：

- **前端**：功能可用，但 API 地址硬编码、无组件测试、单包 1.25 MB（element-plus 全量引入）。
- **真实 Milvus Standalone**：只跑过 milvus-lite；19530 当前未监听，standalone 路径未实测。

未开始：认证/多租户/ACL/审批、异步 Worker、SQL 元数据与对象存储、hybrid 与 rerank 生产化、查询改写的生产上移（评测侧四组对照已完成，doc2query 为候选）、忠实度评测、Docker/CI。

建议的下一步顺序（按性价比，与"不过度设计"的约定一致）：

1. ~~修两个高优先级漂移：Office 依赖与 `.doc` 白名单、启动 fail-fast~~ —— 已完成。
2. ~~把 `/query` 的错误安全化推广到另外三个端点~~、~~删除 `document_loader.py`~~、~~确定 embedding 失败的 `error` 码归属~~ —— 均已完成（错误安全化补齐了 `get_database_info` 成功响应里的旁路泄漏；类别码按方案 A 包装 `store.add`）；~~剩余：`DEFAULT_TOP_K` 去重~~ —— 连同另外 4 项低优先级口径问题一并在修复记录 ⑥ 收尾。
3. ~~查询改写实验（评测驱动）~~ —— 已完成。复核后基线在 0.50 下实为 4 条可回答漏召（其中 2 条口语化 paraphrase）；四组配置见 `eval/reports/query-rewrite.md`。LLM 在线改写救回 `p002`/`p008` 两条口语化问法但抬高整体分数、拒答失效；doc2query 是唯一净收益为正的方案，均未上移生产。
4. ~~旧门面第二组合根~~ —— 已按方案 A 收尾（⑦），随后删除门面并清理 manager 零调用职责（⑧），最后按方案 A 把 manager 拆为配置 / Embedding / 文档 / 向量库四个组件（⑨）；审查发现的 10 项与补记 3 项全部闭环。其后另完成一次主动去品牌化清理（⑩，非审查发现项）：删外部 Embedding 分支、生成端改为厂商无关配置。
5. 生产化（认证、异步、多租户）继续后置，除非要在面试里展示"能上线"的部分。

