# Golden Set 检索评测报告

- 后端：`milvus-hybrid-rrf`
- 命名空间：`eval-fixtures`
- 语料：49 块；用例：42 条（可回答 34 / 超纲 8）
- 评测位置：k=5，候选数见运行参数
- 相关性判定：chunk_id 精确匹配；召回/排序指标仅统计可回答用例

## 阈值扫描

| 阈值 | Recall@k | MRR@k | Precision@k | nDCG@k | F1@k | 应答率 | 拒答率 | 拒答准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 0.941 | 0.843 | 0.224 | 0.865 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.010 | 0.941 | 0.843 | 0.224 | 0.865 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.020 | 0.941 | 0.843 | 0.224 | 0.865 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.025 | 0.941 | 0.843 | 0.224 | 0.865 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.028 | 0.941 | 0.843 | 0.224 | 0.865 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.030 | 0.941 | 0.843 | 0.224 | 0.865 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.031 | 0.897 | 0.828 | 0.212 | 0.835 | 0.343 | 0.971 | 0.125 | 0.810 |
| 0.032 | 0.882 | 0.828 | 0.206 | 0.827 | 0.334 | 0.941 | 0.625 | 0.881 |
| 0.033 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.190 |

F1 最高阈值：**0.000**（F1=0.361，拒答准确率=0.810）。

> 阈值越高越保守：超纲问题更易拒答，但可回答问题也可能被过滤。
> 当前后端为 dense + sparse 同集合、引擎内 RRFRanker 融合；`score` 是原始 RRF 排名分（约 1/(60+rank)），不是相似度，阈值需重扫。

## 失败明细（阈值 0.000）

- `u001` [unanswerable] 公司的差旅报销标准是多少？ → 期望 ['<应拒答>']，实际 ['faq-c1', 'dd-c2', 'api-query-c3', 'ops-metrics-c3', 'api-auth-c2']
- `u002` [unanswerable] 当前生产环境使用的是什么型号的 GPU？ → 期望 ['<应拒答>']，实际 ['runbook-oom-c3', 'api-query-c3', 'prd-kb-c1', 'api-auth-c1', 'onboarding-c1']
- `u003` [unanswerable] 这个项目的负责人是谁？ → 期望 ['<应拒答>']，实际 ['prd-kb-c1', 'api-query-c3', 'prd-kb-c2', 'adr-007-c1', 'api-search-c2']
- `u004` [unanswerable] 2027 年的季度目标是什么？ → 期望 ['<应拒答>']，实际 ['prd-kb-c1', 'prd-kb-c2', 'adr-007-c2', 'api-query-c3', 'dd-c2']
- `f007` [factual] 首版知识库支持哪些文件类型？ → 期望 ['runbook-upload-c2']，实际 ['prd-kb-c1', 'adr-008-c1', 'prd-kb-c2', 'prd-kb-c4', 'runbook-upload-c3']
- `c007` [comparison] 相似度阈值和 k 分别约束什么？ → 期望 ['api-search-c1', 'runbook-upload-c1']，实际 ['faq-c1', 'dd-c2', 'faq-c2', 'changelog-c2', 'api-query-c1']
- `u005` [unanswerable] 知识库集群一共有几个查询节点？ → 期望 ['<应拒答>']，实际 ['runbook-oom-c3', 'api-query-c3', 'runbook-oom-c1', 'deploy-c2', 'faq-c1']
- `u006` [unanswerable] 知识库的月度调用量预算是多少？ → 期望 ['<应拒答>']，实际 ['prd-kb-c1', 'prd-kb-c4', 'api-query-c3', 'adr-007-c1', 'adr-007-c2']
- `u007` [unanswerable] Milvus 使用的对象存储桶名是什么？ → 期望 ['<应拒答>']，实际 ['deploy-c1', 'runbook-oom-c3', 'deploy-c2', 'deploy-c3', 'onboarding-c2']
- `u008` [unanswerable] 团队的 on-call 轮值表在哪里？ → 期望 ['<应拒答>']，实际 ['prd-kb-c1', 'api-auth-c1', 'eval-guide-c3', 'prd-kb-c4', 'adr-007-c1']
