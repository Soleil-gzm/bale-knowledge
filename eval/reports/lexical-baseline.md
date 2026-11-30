# Golden Set 检索评测报告

- 后端：`lexical-tfidf`
- 命名空间：`eval-fixtures`
- 语料：49 块；用例：42 条（可回答 34 / 超纲 8）
- 评测位置：k=5，候选数见运行参数
- 相关性判定：chunk_id 精确匹配；召回/排序指标仅统计可回答用例

## 阈值扫描

| 阈值 | Recall@k | MRR@k | Precision@k | nDCG@k | F1@k | 应答率 | 拒答率 | 拒答准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 0.941 | 0.897 | 0.224 | 0.895 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.10 | 0.618 | 0.642 | 0.141 | 0.605 | 0.230 | 0.735 | 0.875 | 0.762 |
| 0.20 | 0.353 | 0.368 | 0.076 | 0.349 | 0.126 | 0.382 | 1.000 | 0.500 |
| 0.30 | 0.118 | 0.103 | 0.024 | 0.107 | 0.039 | 0.118 | 1.000 | 0.286 |

F1 最高阈值：**0.00**（F1=0.361，拒答准确率=0.810）。

> 阈值越高越保守：超纲问题更易拒答，但可回答问题也可能被过滤。
> 当前后端为词法 baseline，指标不代表真实向量召回质量。

## 失败明细（阈值 0.00）

- `u001` [unanswerable] 公司的差旅报销标准是多少？ → 期望 ['<应拒答>']，实际 ['prd-kb-c3']
- `u002` [unanswerable] 当前生产环境使用的是什么型号的 GPU？ → 期望 ['<应拒答>']，实际 ['deploy-c2', 'faq-c1', 'runbook-oom-c3', 'security-baseline-c2', 'style-c2']
- `u003` [unanswerable] 这个项目的负责人是谁？ → 期望 ['<应拒答>']，实际 ['runbook-ollama-c2', 'adr-007-c1']
- `u004` [unanswerable] 2027 年的季度目标是什么？ → 期望 ['<应拒答>']，实际 ['faq-c1', 'prd-kb-c1']
- `f007` [factual] 首版知识库支持哪些文件类型？ → 期望 ['runbook-upload-c2']，实际 ['adr-008-c1', 'prd-kb-c1', 'runbook-oom-c1', 'runbook-upload-c3', 'dd-c1']
- `u005` [unanswerable] 知识库集群一共有几个查询节点？ → 期望 ['<应拒答>']，实际 ['runbook-oom-c1', 'runbook-oom-c3', 'api-query-c3', 'adr-008-c1', 'prd-kb-c1']
- `u006` [unanswerable] 知识库的月度调用量预算是多少？ → 期望 ['<应拒答>']，实际 ['adr-008-c1', 'adr-007-c1', 'prd-kb-c1', 'api-query-c2', 'prd-kb-c4']
- `u007` [unanswerable] Milvus 使用的对象存储桶名是什么？ → 期望 ['<应拒答>']，实际 ['runbook-oom-c3', 'faq-c1', 'onboarding-c3', 'style-c2', 'security-baseline-c2']
- `u008` [unanswerable] 团队的 on-call 轮值表在哪里？ → 期望 ['<应拒答>']，实际 ['prd-kb-c1']
