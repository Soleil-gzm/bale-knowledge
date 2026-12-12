# 检索质量评测（Golden Set）

本目录提供一套可重复、可回归的检索评测工具。评测的是**检索层**（给定问题能否召回正确的文档块），不评测生成答案的自然语言质量。

## 为什么需要它

当前检索链路默认使用相似度阈值 `0.5`（生产侧可通过 `SIMILARITY_THRESHOLD` 覆盖，默认值不变），但这个数值缺乏数据支撑：阈值过高会漏掉正确证据，过低会放过无关内容。评测集的作用是让阈值和检索策略的选择变成**可测量、可对比**的工程决策，而不是凭感觉调参。

## 目录结构

| 路径 | 用途 |
|---|---|
| `fixtures/golden_set.json` | 合成语料（49 块）+ 标注问题（42 条，五类），非业务数据 |
| `dataset.py` | 数据加载与引用完整性校验 |
| `metrics.py` | Recall@k / Precision@k / MRR / nDCG@k 纯函数 |
| `policies.py` | 拒答策略对比（不拒答 / 仅阈值 / 阈值+低分底线），复用生产判定函数 |
| `backends.py` | 可插拔检索后端：Milvus 原生 BM25、milvus-lite + ollama、引擎内 RRF 混合、可选交叉编码器重排包装（均仅评测；自实现 TF-IDF baseline 已删除） |
| `compare.py` | 同集同 k 的排序指标对照：只比 Recall/MRR/nDCG 与失败用例，不比阈值和拒答率 |
| `query_rewrite.py` | 查询改写实验后端：LLM 在线多查询改写、doc2query 离线伪问题扩索引（均仅评测，默认关闭） |
| `../backend/adapters/qwen_reranker.py` | Qwen3-Reranker 适配器；仅在传 `--rerank-model` 时导入，默认不引入 torch 依赖 |
| `runner.py` | 执行器：阈值扫描、报告渲染、命令行入口 |
| `reports/` | 运行产出的报告（当前基线结果） |
| `tests/test_eval.py` | 评测框架自身的正确性测试（在 `tests/` 下） |

## 运行

需要 conda 环境 `multi-turn-task-agent`。

```bash
# 注：自实现 TF-IDF 离线 baseline 后端已删除，不再可运行。
# 其历史报告（lexical-baseline.md 等）保留为实验沉淀，结论见文末。

# 真实向量检索：milvus-lite 本地库 + 本地 ollama embedding（无需下载模型）
# 要求 ollama 服务含 qwen3-embedding:0.6b，可用 --ollama-model 覆盖
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend ollama --db-path eval/.milvus-db/eval.db \
  --thresholds 0.3,0.4,0.5,0.55,0.6,0.65,0.7 \
  --policy-threshold 0.5 --abstain-floors 0.55,0.6,0.65,0.7 \
  --out eval/reports/ollama-baseline.md

# 网络版 Milvus（需自行启动服务并配置 Embedding Provider）
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend milvus --milvus-host 127.0.0.1 --milvus-port 19530 \
  --out eval/reports/milvus-baseline.md

# Milvus 原生 BM25 词法检索（jieba 分词，score 为负值）
# 阈值必须重扫：默认 0.5 会把所有命中过滤掉
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend bm25 --thresholds=-40,-35,-30,-28,-26,-24,-22,-20 \
  --out eval/reports/bm25-baseline.md

# 引擎内 RRF 混合：dense + sparse 同集合，Milvus 原生 RRFRanker，一次 RPC
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend hybrid-milvus --thresholds=0,0.020,0.028,0.030,0.031,0.032,0.033 \
  --out eval/reports/hybrid-native-baseline.md

# 排序对照（不比阈值）：原生 BM25 vs milvus-lite 单路向量
# （原「自实现 TF-IDF vs 原生 BM25」对照已随 TF-IDF 后端删除）
conda run -n multi-turn-task-agent python -m eval.compare \
  --left bm25 --right ollama --right-threshold=0.5 \
  --out eval/reports/bm25-vs-ollama.md

# BM25 vs 引擎内 RRF 混合：量化 dense 一路带来的排序增益
conda run -n multi-turn-task-agent python -m eval.compare \
  --left bm25 --right hybrid \
  --left-threshold=-1000000000 --right-threshold=-1000000000 \
  --out eval/reports/bm25-vs-native-hybrid.md

# 召回后加 Qwen3-Reranker 交叉编码器重排（需本地权重 + torch，见下）
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend ollama --rerank-model E:/models/Qwen3-Reranker-0.6B \
  --recall-k 20 --thresholds 0.0,0.3,0.5,0.6,0.7,0.8,0.9 \
  --db-path eval/.milvus-db/rerank.db \
  --out eval/reports/ollama-rerank.md

# 查询改写实验（--rewrite-model 填本地推理服务中已拉取的模型名，无新增 pip 依赖）
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend ollama --query-rewrite llm --rewrite-model <model-tag> \
  --db-path eval/.milvus-db/qr-llm.db --out eval/reports/query-rewrite-llm.md

conda run -n multi-turn-task-agent python -m eval.runner \
  --backend ollama --query-rewrite doc2query --rewrite-model <model-tag> \
  --db-path eval/.milvus-db/qr-d2q.db --out eval/reports/query-rewrite-doc2query.md
```

`--query-rewrite` 支持 `none`（默认）/ `llm` / `doc2query` / `both`：
`llm` 把问题改写成 2 条检索表述，原问题与改写各查一次并按 `chunk_id`
取最高 COSINE 分合并；`doc2query` 为每个语料块离线生成最多 4 条伪问题，
作为额外文档写入索引、命中时映射回原 `chunk_id`。两者都只调本地 ollama
的 `/api/chat`，**不装新依赖、不下载模型**，且按 query / 语料块缓存，
多个阈值复用同一次改写。默认关闭时评测行为完全不变。

重排需要 `torch`、`transformers` 与本地 `Qwen3-Reranker-0.6B` 权重（约 1.2 GB），
依赖清单见根目录 `requirements-rerank.txt`（**不进** `requirements.txt`，默认路径
不会拉 2.5 GB 的 torch）。**不传 `--rerank-model`、也没有设置 `RERANK_MODEL_PATH`
时完全不加载**，评测框架的默认依赖不变。

模型放在项目外（如 `E:/models/...`）时直接传**绝对路径**即可：`from_pretrained`
看到目录存在就按本地加载，不会联网，也不需要软链接或拷贝进仓库。想省掉每次都写
长路径，可以把路径写进环境变量（评测 CLI 只读进程环境，**不加载 `.env`**，
写在 `backend/.env` 里对评测无效）：

```bash
export RERANK_MODEL_PATH=E:/models/Qwen3-Reranker-0.6B   # 只写这一处
# 之后省略 --rerank-model，runner 自动读这个变量
python -m eval.runner --backend ollama --out eval/reports/ollama-rerank.md ...
```

`--rerank-model` 优先于环境变量；两者都没有则保持关闭。传错路径（或直接传
repo id）会立即报 `FileNotFoundError`，不会退化成联网下载。

ollama 没有 rerank 端点，也没有官方 reranker 模型，因此重排只能走
transformers，与 embedding 走 ollama 不冲突。`--device cuda` 可显式指定显卡，默认
自动探测。

`--backend hybrid` / `hybrid-milvus` 是同一个引擎内 RRF 混合后端，需要 ollama 服务与 `qwen3-embedding:0.6b`，与 `ollama` 后端前提相同；sparse 一路走 Milvus 原生 BM25 + jieba。旧的进程内 TF-IDF + 自写 RRF 融合已删除（含 TF-IDF 后端本体），对应报告（`hybrid-baseline.md`、`lexical-baseline.md` 等）保留为历史、不可与新报告按阈值对比。

`--backend bm25` 不需要 ollama，只用本地 Milvus Lite；中文分词用 `{"tokenizer": "jieba", "filter": ["lowercase"]}`。共享配置在 `backend/adapters/lexical_schema.py`，**当前仅评测侧引用**；生产组合根仍是单路 dense 检索，未接入 sparse 字段，未来上移混合检索时复用同一份配置。分数是引擎原始 BM25 distance（负值，越接近 0 越相关），与 TF-IDF/COSINE 的阈值口径不可混用。

### 为什么用 ollama 替代 HuggingFace

项目原始地基来自教程，依赖外部 Embedding API（需 API Key）并在失败时回退到在线模型下载（需从 `huggingface.co` 下载模型）。国内网络下这两条路径都不可靠。`ollama` 后端走本地服务与已拉取的模型（默认 `qwen3-embedding:0.6b`，1024 维），全程无外部网络、无 torch 依赖，默认评测路径不需要额外安装（只有重排实验例外）。若需容器化，ollama 服务按现有 harness 的 Docker 方式部署。

常用参数：`--backend`（`lexical` / `bm25` / `ollama` / `milvus` / `hybrid` / `hybrid-milvus`）、`--db-path`（ollama/hybrid 后端的 milvus-lite 本地库路径，默认 `eval/.milvus-db/eval.db`）、`--bm25-db-path`、`--hybrid-db-path`、`--ollama-model`（默认 `qwen3-embedding:0.6b`）、`--ollama-url`（默认 `http://127.0.0.1:11434`）、`--milvus-host` / `--milvus-port`（`--backend milvus` 网络版）、`--k`（评测位置，默认 5）、`--candidate-k`（候选数，默认 20）、`--thresholds`（注意负数需用 `--thresholds=-40,...` 形式）、`--policy-threshold`（策略对比所用固定阈值，默认 0.5，BM25/RRF 需显式覆盖）、`--abstain-floors`（低分底线候选，留空则不输出策略对比）、`--rerank-model`（提供则启用重排，未传时读 `RERANK_MODEL_PATH`）、`--recall-k`（重排前候选数，默认 20）、`--rerank-batch-size`、`--device`、`--query-rewrite`（`none` / `llm` / `doc2query` / `both`）、`--rewrite-model`（启用改写时必填，按实际推理服务填写）、`--dataset`、`--out`。

## 指标口径

| 指标 | 定义 | 统计范围 |
|---|---|---|
| Recall@k | 前 k 条命中相关块的比例 / 相关块总数 | 仅可回答问题 |
| Precision@k | 前 k 条中相关块的比例 | 仅可回答问题 |
| MRR | 第一个相关块所在名次的倒数均值 | 仅可回答问题 |
| nDCG@k | 二值相关性的折损累计增益，考虑排序位置 | 仅可回答问题 |
| 应答率 | 检索结果非空的可回答问题占比 | 可回答问题 |
| 拒答率 | 检索结果为空的超纲问题占比 | 超纲问题 |
| 拒答准确率 | 正确应答 + 正确拒答 / 全部用例 | 全部用例 |

相关性按 `chunk_id` 精确匹配判定。`score` 只用于阈值过滤，不参与相关性判定。阈值过滤直接复用生产的 `RetrievalService.search_sync`，因此评测的是真实过滤逻辑。

## 数据集设计

42 条问题分五类（语料 49 块，平均块长 87 字）：

- `factual`（12 条）：单一文档内的明确事实；
- `identifier`（7 条）：错误码、ADR 编号、提交格式等需精确匹配的内容；
- `comparison`（7 条）：答案分散在多个块，需同时召回；
- `paraphrase`（8 条）：不复用文档原词，考察语义泛化；
- `unanswerable`（8 条）：知识库内无答案，考察拒答。

问题措辞与语料文本独立书写，避免评测泄漏；`unanswerable` 用的是同一领域内
「听起来该有答案」的问题（节点数、桶名、预算、轮值表），才测得出误答。

语料是 synthetic fixture，仅用于回归测试，不代表真实业务知识。

## 基线与结论

### 词法 baseline（`reports/lexical-baseline.md`）

49 块语料下词法分数普遍低于 0.2：阈值 0.00 时 Recall@5 = 0.941，抬到 0.10 掉到 0.618，0.20 只剩 0.353。**只作为回归基线**——它的高召回建立在「几乎不过滤」之上，不代表真实向量质量。

### 真实向量基线（`reports/ollama-baseline.md`）

| 阈值 | Recall@5 | MRR@5 | 拒答准确率 |
|---|---|---|---|
| 0.30 | 0.912 | 0.819 | 0.810 |
| 0.40 | 0.882 | 0.809 | 0.857 |
| 0.50 | 0.882 | 0.809 | **0.952** |
| 0.60 | 0.824 | 0.779 | 0.905 |
| 0.70 | 0.412 | 0.456 | 0.595 |

结论：**阈值 0.50 仍是拒答准确率最高点（0.952），同时保持 0.882 召回**。降到 0.30 只多 0.03 召回，拒答准确率掉到 0.810；升到 0.65 以上拒答变好但召回腰斩。与词法 baseline 的「阈值 0 最好」相反，再次印证阈值必须绑定后端分数分布。

注意：召回/排序指标只统计 34 条可回答问题；`Precision@5 ≈ 0.21` 是因为多数问题的相关块只有 1 个，而 k=5 固定除以 5，属正常现象。

### 混合召回实验（`reports/hybrid-baseline.md`、`reports/hybrid-comparison.md`）

| 后端 | 可用阈值 | Recall@5 | MRR | nDCG@5 | 拒答准确率 |
|---|---|---|---|---|---|
| 词法 TF-IDF | 0.00 | 0.941 | 0.897 | 0.895 | 0.810 |
| 单路向量（ollama） | 0.50 | 0.882 | 0.809 | 0.822 | **0.952** |
| 混合 RRF | 0.50–0.90 | **0.956** | **0.861** | **0.882** | 0.833 |

**阈值数值不可横向比较**：词法路是 TF-IDF 余弦分，单路向量是 COSINE 相似度，RRF 路是归一化排名分，三者分布不同，同一个 0.5 表达的保守程度完全不同。

结论：

- 语料从 14 块扩到 49 块后**天花板消失**，混合召回第一次出现可测的召回提升（+0.074），可用阈值区间也更宽（0.50–0.90 稳定在 0.956）。
- 但**拒答没有变好**：RRF 最好 0.857，低于单路向量的 0.952。两路各自给出弱相关块、排名累加后反而保住它们。
- 因此当时的 `HybridVectorStore` 与 `rrf_fuse()` 只存在于 `eval/backends.py`，生产组合根未引用；按「验证有效才上生产」的约定**不做生产上移**。这两个进程内实现已在下一阶段删除，替换为 Milvus 引擎内 RRF；推进前置条件仍是：先解决拒答判据（rerank 或忠实度核验）、为 RRF 分数单列阈值口径。

### Milvus 原生词法与混合检索（`reports/bm25-baseline.md`、`reports/hybrid-native-baseline.md`、`reports/lexical-vs-bm25.md`、`reports/lexical-vs-native-hybrid.md`、`reports/bm25-vs-native-hybrid.md`）

自实现 TF-IDF 已替换为 Milvus 原生 BM25（jieba 分词），混合检索改为同集合 dense + sparse 的引擎内 `RRFRanker`，不再有进程内 `rrf_fuse()`。分数口径：**BM25 为负值（越接近 0 越相关），RRF 约 `1/(60+rank)`**；两者都不能沿用 TF-IDF/COSINE 的阈值。

| 后端 | 不过滤 Recall@5 | MRR@5 | nDCG@5 | 最高拒答准确率（阈值） |
| --- | --- | --- | --- | --- |
| 自实现 TF-IDF（历史） | 0.941 | **0.897** | **0.895** | 0.810（0.00） |
| Milvus 原生 BM25 | 0.941 | 0.750 | 0.787 | 0.810（-40） |
| 引擎内 RRF 混合 | 0.941 | 0.843 | 0.865 | 0.881（0.032） |

排序对照（同集同 k、不过滤）：

| 对比 | Recall 差 | MRR 差 | nDCG 差 | 失败用例变化 |
| --- | --- | --- | --- | --- |
| BM25 − TF-IDF | +0.000 | **-0.147** | **-0.108** | 无新增/救回 |
| RRF 混合 − TF-IDF | +0.000 | -0.054 | -0.030 | 新增 `c007` 失败 |
| RRF 混合 − BM25 | +0.000 | +0.093 | +0.078 | 新增 `c007` 失败 |

结论：

- **口径收益确定**：分词、倒排、过滤、融合全部由 Milvus 完成，配置集中在 `lexical_schema.py` 供未来上移时复用（目前仅评测侧引用）；删掉了进程内 TF-IDF、RRF 融合与过滤表达式求值替身。
- **排序质量没有提升**：这份 fixture 上 BM25 的 MRR/nDCG 明显低于字符二元组 TF-IDF——jieba 的实际切词与人工构造的口语化问法不完全对齐。召回率相同，但相关块排位更靠后。
- **混合的多样性收益仍在**：native RRF 相对单路 BM25 有 +0.093 MRR，但相对历史 TF-IDF 仍略低；拒答最高 0.881 也低于单路向量基线的 0.952。
- 因此三者都只留在评测侧；生产组合根 `backend.composition.create_services()` 本次未改动，仍是 `MilvusGateway` + `MilvusVectorStore` 的单路 dense 检索（这条链路在更早的 manager 拆分中已改为 Gateway，`create_milvus_store()` 是评测侧另一个独立工厂，二者都不是本次 BM25 改造引入的）。旧 `hybrid-baseline.md` 等报告保留为历史，**不可按阈值数值与新报告横向比较**。

### 拒答策略实验（`reports/abstain-policy.md`）

固定阈值 0.50，对比「不拒答 / 仅阈值 / 阈值 + top1 低分底线」：

| 策略 | 可回答被作答 | 超纲被拒答 | 拒答准确率 |
|---|---|---|---|
| 不拒答（基线） | 1.000 | 0.000 | 0.810 |
| 仅相似度阈值（当前） | 1.000 | 0.750 | **0.952** |
| 阈值 + top1≥0.55 | 0.971 | 0.750 | 0.929 |
| 阈值 + top1≥0.60 | 0.941 | 0.750 | 0.905 |

**低分底线在这份语料上没有收益**：漏出去的 2 条超纲问题 top1 为 0.635 / 0.659，而漏召的可回答问题 top1 高达 0.698，两个区间重叠——分数分不清「像不像」和「能不能答」。因此 `ABSTAIN_MIN_SCORE` 默认留空（关闭），能力保留以便换语料或换模型后复验；判定逻辑 `should_abstain()` 由生产与评测共用。

### 重排实验（`reports/ollama-rerank.md`、`reports/hybrid-rerank.md`、`reports/rerank-comparison.md`）

用 `Qwen3-Reranker-0.6B` 对召回候选做 query-document 联合打分，验证它能否解决
「COSINE 分数区间重叠、拒答判据失效」的问题：

| 配置 | 阈值 | Recall@5 | MRR@5 | nDCG@5 | 超纲被拒答 | 拒答准确率 | 有效召回@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 单路向量 | 0.50 | 0.882 | 0.809 | 0.822 | 0.750 | **0.952** | 0.882 |
| 单路向量 + rerank | 0.30 | **0.926** | **0.877** | **0.882** | **0.875** | **0.952** | **0.899** |
| 混合 RRF + rerank | 0.30 | 0.926 | 0.877 | 0.882 | 0.875 | **0.952** | 0.899 |

结论：

- **排序收益确定**：同为不过滤（阈值 0）时 MRR 0.819 → 0.887、nDCG 0.837 → 0.891。
- **拒答只算边际改善**：同拒答准确率下多拒 0.125 的超纲问题，有效召回 +0.017，
  代价是 1 条可回答问题被误拒。0.6B 模型对「部分相关」给连续中等分，8 条超纲
  问题仍有 1 条漏网。
- **RRF 的多样性收益被吸收**：重排后 hybrid 与单路结果几乎重合，说明两路召回的
  差异在联合打分面前不重要。
- **成本**：20 候选单次重排 265 ms（4060 laptop，bf16），模型 1.2 GB，额外依赖
  torch + transformers。

因此重排**只作为评测实验保留，生产组合根未引用**，与 `HybridVectorStore` 的处置
一致。推进前置条件：语料扩到千级、候选池扩到 50+ 后复验收益与延迟。

### 查询改写实验（`reports/query-rewrite.md`）

基线在 0.50 下有 4 条可回答漏召（2 条口语化 paraphrase、2 条术语鸿沟/多跳）。
用本地 `qwen2.5:7b` 对比四组配置：

| 配置 | 阈值 0.00 Recall@5 | MRR@5 | 最高拒答准确率（对应阈值） | 4 条漏召救回 |
| --- | --- | --- | --- | --- |
| 基线 | 0.912 | 0.799 | **0.952**（0.50） | 0 |
| LLM 在线改写 | 0.941 | 0.804 | 0.857（0.70） | 2（`p002`/`p008`） |
| doc2query 伪问题扩索引 | 0.926 | **0.858** | 0.929（0.60） | 3（`p002`/`f007`/`c007`） |
| 两者叠加 | **0.985** | 0.822 | 0.833（0.70） | **4** |

结论：

- **口语化的 2 条确实被改好**：`p002`、`p008` 在 0.50 下从漏召变命中（`p008` top1 0.695 → 0.967）。
- **但所有改写都抬高整体 COSINE 分数**，阈值 0.50 失效（LLM 改写与叠加在此阈值下拒答率 0.000，基线 0.750）。把 query 往语料表述靠，也把超纲问题往语料表述靠——这与低分拒答实验是同一个结构性矛盾。
- **doc2query 是唯一净收益为正的方案**：MRR +0.059、nDCG +0.044，阈值重扫到 0.60 后拒答 0.929（仅 -0.023），且在线零额外延迟。若将来只上移一个应选它，并同步重扫阈值。
- 四组配置全部只留评测侧；`--query-rewrite` 默认 `none`。前置探测（zero-shot 改写只是复述、HyDE 编造、术语扩展抬高超纲）详见报告第 2 节。

## 扩展数据集

在 `fixtures/golden_set.json` 的 `corpus` 增加块（必须带唯一 `chunk_id`），在 `cases` 增加问题并填写 `relevant_chunk_ids`。加载器会校验引用完整性。新增问题后重新跑一次评测，把报告差异写进变更说明。
