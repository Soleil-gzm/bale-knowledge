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
  --backend lexical --thresholds 0.0,0.1,0.2,0.3 \
  --out eval/reports/lexical-baseline.md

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

# 词法 + 向量 RRF 融合（仅评测侧实验，生产组合根未引用）
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend hybrid --db-path eval/.milvus-db/cmp-hybrid.db \
  --thresholds 0.5,0.6,0.7,0.8,0.9,0.95 \
  --out eval/reports/hybrid-baseline.md
```

`--backend hybrid` 需要 ollama 服务与 `qwen3-embedding:0.6b`，与 `ollama` 后端前提相同；词法一路是进程内 TF-IDF，无额外依赖。

### 为什么用 ollama 替代 HuggingFace

项目原始地基来自教程，默认走 DashScope（需 API Key）并在失败时回退到 HuggingFace Embeddings（需从 `huggingface.co` 下载模型）。国内网络下这两条路径都不可靠。`ollama` 后端走本地服务与已拉取的模型（默认 `qwen3-embedding:0.6b`，1024 维），全程无外部网络、无 torch 依赖，适合本地开发与评测。若需容器化，ollama 服务按现有 harness 的 Docker 方式部署。

常用参数：`--backend`（`lexical` / `ollama` / `milvus` / `hybrid`）、`--k`（评测位置，默认 5）、`--candidate-k`（候选数，默认 20）、`--thresholds`、`--policy-threshold`（策略对比所用固定阈值，默认 0.5）、`--abstain-floors`（低分底线候选，留空则不输出策略对比）、`--dataset`、`--out`。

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
- 因此 `HybridVectorStore` 与 `rrf_fuse()` 只存在于 `eval/backends.py`，生产组合根未引用；按「验证有效才上生产」的约定**不做生产上移**。推进前置条件：先解决拒答判据（rerank 或忠实度核验）、为 RRF 分数单列阈值口径。

### 拒答策略实验（`reports/abstain-policy.md`）

固定阈值 0.50，对比「不拒答 / 仅阈值 / 阈值 + top1 低分底线」：

| 策略 | 可回答被作答 | 超纲被拒答 | 拒答准确率 |
|---|---|---|---|
| 不拒答（基线） | 1.000 | 0.000 | 0.810 |
| 仅相似度阈值（当前） | 1.000 | 0.750 | **0.952** |
| 阈值 + top1≥0.55 | 0.971 | 0.750 | 0.929 |
| 阈值 + top1≥0.60 | 0.941 | 0.750 | 0.905 |

**低分底线在这份语料上没有收益**：漏出去的 2 条超纲问题 top1 为 0.635 / 0.659，而漏召的可回答问题 top1 高达 0.698，两个区间重叠——分数分不清「像不像」和「能不能答」。因此 `ABSTAIN_MIN_SCORE` 默认留空（关闭），能力保留以便换语料或换模型后复验；判定逻辑 `should_abstain()` 由生产与评测共用。

## 扩展数据集

在 `fixtures/golden_set.json` 的 `corpus` 增加块（必须带唯一 `chunk_id`），在 `cases` 增加问题并填写 `relevant_chunk_ids`。加载器会校验引用完整性。新增问题后重新跑一次评测，把报告差异写进变更说明。
