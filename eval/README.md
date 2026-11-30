# 检索质量评测（Golden Set）

本目录提供一套可重复、可回归的检索评测工具。评测的是**检索层**（给定问题能否召回正确的文档块），不评测生成答案的自然语言质量。

## 为什么需要它

当前检索链路默认使用相似度阈值 `0.5`（生产侧可通过 `SIMILARITY_THRESHOLD` 覆盖，默认值不变），但这个数值缺乏数据支撑：阈值过高会漏掉正确证据，过低会放过无关内容。评测集的作用是让阈值和检索策略的选择变成**可测量、可对比**的工程决策，而不是凭感觉调参。

## 目录结构

| 路径 | 用途 |
|---|---|
| `fixtures/golden_set.json` | 合成语料（14 块）+ 标注问题（20 条，五类），非业务数据 |
| `dataset.py` | 数据加载与引用完整性校验 |
| `metrics.py` | Recall@k / Precision@k / MRR / nDCG@k 纯函数 |
| `backends.py` | 可插拔检索后端：离线词法 baseline、milvus-lite + ollama、网络版 Milvus、词法 + 向量 RRF 融合（仅评测） |
| `runner.py` | 执行器：阈值扫描、报告渲染、命令行入口 |
| `reports/` | 运行产出的报告（当前基线结果） |
| `tests/test_eval.py` | 评测框架自身的正确性测试（在 `tests/` 下） |

## 运行

需要 conda 环境 `multi-turn-task-agent`。

```bash
# 离线词法 baseline：不需要 Milvus、不需要网络
# 词法分数偏低，用细粒度阈值扫描才有区分度
conda run -n multi-turn-task-agent python -m eval.runner \
  --thresholds 0,0.05,0.1,0.15,0.2 \
  --out eval/reports/lexical-baseline.md

# 真实向量检索：milvus-lite 本地库 + 本地 ollama embedding（无需下载模型）
# 要求 ollama 服务含 qwen3-embedding:0.6b，可用 --ollama-model 覆盖
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend ollama --thresholds 0,0.2,0.3,0.4,0.5,0.6,0.7,0.8 \
  --out eval/reports/ollama-baseline.md

# 网络版 Milvus（需自行启动服务并配置 Embedding Provider）
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend milvus --milvus-host 127.0.0.1 --milvus-port 19530 \
  --out eval/reports/milvus-baseline.md

# 词法 + 向量 RRF 融合（仅评测侧实验，生产组合根未引用）
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend hybrid --db-path eval/.milvus-db/cmp-hybrid.db \
  --thresholds 0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 \
  --out eval/reports/hybrid-baseline.md
```

`--backend hybrid` 需要 ollama 服务与 `qwen3-embedding:0.6b`，与 `ollama` 后端前提相同；词法一路是进程内 TF-IDF，无额外依赖。

### 为什么用 ollama 替代 HuggingFace

项目原始地基来自教程，默认走 DashScope（需 API Key）并在失败时回退到 HuggingFace Embeddings（需从 `huggingface.co` 下载模型）。国内网络下这两条路径都不可靠。`ollama` 后端走本地服务与已拉取的模型（默认 `qwen3-embedding:0.6b`，1024 维），全程无外部网络、无 torch 依赖，适合本地开发与评测。若需容器化，ollama 服务按现有 harness 的 Docker 方式部署。

常用参数：`--backend`（`lexical` / `ollama` / `milvus` / `hybrid`）、`--k`（评测位置，默认 5）、`--candidate-k`（候选数，默认 20）、`--thresholds`、`--dataset`、`--out`。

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

20 条问题分五类：

- `factual`（6 条）：单一文档内的明确事实；
- `identifier`（3 条）：错误码、ADR 编号、提交格式等需精确匹配的内容；
- `comparison`（3 条）：答案分散在多个块，需同时召回；
- `paraphrase`（4 条）：不复用文档原词，考察语义泛化；
- `unanswerable`（4 条）：知识库内无答案，考察拒答。

语料是 synthetic fixture，仅用于回归测试，不代表真实业务知识。

## 基线与结论

### 词法 baseline（`reports/lexical-baseline.md`）

词法分数普遍低于 0.2，默认阈值 0.5 会过滤掉几乎所有结果；`paraphrase` 类明显弱于 `factual` 类。**只作为回归基线**，不代表真实向量召回质量。

### 真实向量基线（`reports/ollama-baseline.md`）

milvus-lite + `qwen3-embedding:0.6b` 跑同一份 14 块语料 / 20 条问题：

| 阈值 | Recall@5 | MRR@5 | 拒答准确率 |
|---|---|---|---|
| 0.00 | 1.000 | 1.000 | 0.800 |
| 0.40 | 0.938 | 0.938 | 0.900 |
| 0.50 | 0.938 | 0.938 | 0.950 |
| 0.70 | 0.500 | 0.562 | 1.000 |

结论：**默认阈值 0.5 在真实向量检索下是合理的** — 保持 0.938 召回的同时把超纲问题全部拒答（拒答准确率 0.95）。这与词法 baseline 的结论相反，印证了"阈值必须与后端分数分布绑定"。0.7 以上虽然拒答完美，但召回腰斩，不可取。

注意：召回/排序指标只统计 16 条可回答问题；`Precision@5 = 0.238` 是因为多数问题的相关块只有 1 个，而 k=5 固定除以 5，属正常现象。

### 混合召回实验（`reports/hybrid-baseline.md`、`reports/hybrid-comparison.md`）

同一份数据集上追加词法 + 向量 RRF 融合，三后端对比：

| 后端 | 可用阈值 | Recall@5 | MRR | nDCG@5 | 拒答准确率 |
|---|---|---|---|---|---|
| 词法 TF-IDF | 0.00 | 1.000 | 0.958 | 0.964 | 0.900 |
| 单路向量（ollama） | 0.50 | 0.938 | 0.938 | 0.938 | **0.950** |
| 混合 RRF | 较宽区间 | **1.000** | **1.000** | **1.000** | 0.900 |

**阈值数值不可横向比较**：词法路是 TF-IDF 余弦分（普遍 < 0.2），单路向量是 COSINE 相似度，RRF 路是归一化排名分，三者分布不同，同一个 0.5 表达的保守程度完全不同。

结论：

- 混合召回**对阈值更稳健**：单路向量在 0.70 时 Recall@5 从 0.938 掉到 0.500，RRF 路在较宽区间保持全 1.000。
- 但**拒答没有变好**：RRF 最好只有 0.900，低于单路向量的 0.950。两路都给出弱相关块时，排名累加反而把它们保住了；「知道什么时候不答」需要独立的低分拒答策略，不是融合能解决的。
- **小样本有天花板效应**：14 块语料、`candidate_k=20` 接近全库，任何不过度过滤的后端都容易拿到 Recall@5 = 1.000。本实验能支持「阈值稳健性」结论，**不能**证明「真实语料上召回更优」。
- 因此 `HybridVectorStore` 与 `rrf_fuse()` 只存在于 `eval/backends.py`，生产组合根未引用，网页与 MCP / harness 工具行为不变；按「验证有效才上生产」的约定，本轮不做生产上移。推进前置条件是扩充语料与标注、为 RRF 分数单独定义阈值口径、补齐低分拒答策略。

## 扩展数据集

在 `fixtures/golden_set.json` 的 `corpus` 增加块（必须带唯一 `chunk_id`），在 `cases` 增加问题并填写 `relevant_chunk_ids`。加载器会校验引用完整性。新增问题后重新跑一次评测，把报告差异写进变更说明。
