# 检索质量评测（Golden Set）

本目录提供一套可重复、可回归的检索评测工具。评测的是**检索层**（给定问题能否召回正确的文档块），不评测生成答案的自然语言质量。

## 为什么需要它

当前检索链路使用固定的相似度阈值 `0.5`，但这个数值缺乏数据支撑：阈值过高会漏掉正确证据，过低会放过无关内容。评测集的作用是让阈值和检索策略的选择变成**可测量、可对比**的工程决策，而不是凭感觉调参。

## 目录结构

| 路径 | 用途 |
|---|---|
| `fixtures/golden_set.json` | 合成语料（14 块）+ 标注问题（20 条，五类），非业务数据 |
| `dataset.py` | 数据加载与引用完整性校验 |
| `metrics.py` | Recall@k / Precision@k / MRR / nDCG@k 纯函数 |
| `backends.py` | 可插拔检索后端：离线词法 baseline 与真实 Milvus |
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

# 真实 Milvus（需自行启动服务并配置 Embedding Provider）
# 向量余弦分数通常更高，用默认阈值范围 0~0.8 即可
conda run -n multi-turn-task-agent python -m eval.runner \
  --backend milvus --milvus-host 127.0.0.1 --milvus-port 19530 \
  --out eval/reports/milvus-baseline.md
```

常用参数：`--k`（评测位置，默认 5）、`--candidate-k`（候选数，默认 20）、`--thresholds`、`--dataset`、`--out`。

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

## 当前基线与局限

默认词法 backend（`lexical-tfidf`，TF-IDF 余弦）跑出的结果见 `reports/lexical-baseline.md`。观察到的两点：

1. **分数分布与向量检索不同**：词法分数普遍低于 0.2，默认阈值 0.5 会把几乎所有结果过滤掉。这说明阈值必须与实际检索后端的分数分布绑定，不能跨后端照搬。
2. **词法无法处理语义改写**：`paraphrase` 类问题召回明显弱于 `factual` 类；这正是接入真实向量检索后应重点对比的部分。

因此词法 baseline 的指标**只作为回归基线**，不代表真实向量召回质量。安装 Milvus 后请用 `--backend milvus` 对同一份数据集重跑，再决定阈值与检索策略。

## 扩展数据集

在 `fixtures/golden_set.json` 的 `corpus` 增加块（必须带唯一 `chunk_id`），在 `cases` 增加问题并填写 `relevant_chunk_ids`。加载器会校验引用完整性。新增问题后重新跑一次评测，把报告差异写进变更说明。
