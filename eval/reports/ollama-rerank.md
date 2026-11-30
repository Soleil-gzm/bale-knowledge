# Golden Set 检索评测报告

- 后端：`ollama-milvus-lite+rerank`
- 命名空间：`eval-fixtures`
- 语料：49 块；用例：42 条（可回答 34 / 超纲 8）
- 评测位置：k=5，候选数见运行参数
- 相关性判定：chunk_id 精确匹配；召回/排序指标仅统计可回答用例
- 重排模型：`E:/models/Qwen3-Reranker-0.6B`（召回候选 20）

## 阈值扫描

| 阈值 | Recall@k | MRR@k | Precision@k | nDCG@k | F1@k | 应答率 | 拒答率 | 拒答准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 0.941 | 0.887 | 0.224 | 0.891 | 0.361 | 1.000 | 0.000 | 0.810 |
| 0.30 | 0.926 | 0.877 | 0.218 | 0.882 | 0.352 | 0.971 | 0.875 | 0.952 |
| 0.50 | 0.897 | 0.877 | 0.206 | 0.863 | 0.335 | 0.971 | 0.875 | 0.952 |
| 0.60 | 0.882 | 0.877 | 0.200 | 0.854 | 0.326 | 0.971 | 0.875 | 0.952 |
| 0.70 | 0.838 | 0.853 | 0.188 | 0.827 | 0.307 | 0.971 | 0.875 | 0.952 |
| 0.80 | 0.824 | 0.824 | 0.182 | 0.808 | 0.299 | 0.941 | 0.875 | 0.929 |
| 0.85 | 0.824 | 0.824 | 0.182 | 0.808 | 0.299 | 0.941 | 0.875 | 0.929 |
| 0.90 | 0.794 | 0.794 | 0.171 | 0.779 | 0.281 | 0.882 | 0.875 | 0.881 |
| 0.95 | 0.676 | 0.676 | 0.147 | 0.661 | 0.242 | 0.765 | 0.875 | 0.786 |

F1 最高阈值：**0.00**（F1=0.361，拒答准确率=0.810）。

> 阈值越高越保守：超纲问题更易拒答，但可回答问题也可能被过滤。
> 当前后端在召回后接了 Qwen3-Reranker 交叉编码器重排；`score` 是「能回答」概率，阈值口径与 COSINE 不可直接比较。

## 失败明细（阈值 0.00）

- `u001` [unanswerable] 公司的差旅报销标准是多少？ → 期望 ['<应拒答>']，实际 ['api-search-c2', 'api-query-c3', 'onboarding-c3', 'faq-c1', 'eval-guide-c1']
- `u002` [unanswerable] 当前生产环境使用的是什么型号的 GPU？ → 期望 ['<应拒答>']，实际 ['deploy-c2', 'onboarding-c1', 'adr-008-c3', 'eval-guide-c1', 'eval-guide-c3']
- `u003` [unanswerable] 这个项目的负责人是谁？ → 期望 ['<应拒答>']，实际 ['api-query-c2', 'api-search-c2', 'api-auth-c1', 'prd-kb-c1', 'prd-kb-c4']
- `u004` [unanswerable] 2027 年的季度目标是什么？ → 期望 ['<应拒答>']，实际 ['api-query-c3', 'eval-guide-c1', 'dd-c2', 'dd-c1', 'onboarding-c3']
- `f007` [factual] 首版知识库支持哪些文件类型？ → 期望 ['runbook-upload-c2']，实际 ['prd-kb-c1', 'adr-008-c1', 'prd-kb-c2', 'eval-guide-c1', 'api-query-c3']
- `u005` [unanswerable] 知识库集群一共有几个查询节点？ → 期望 ['<应拒答>']，实际 ['api-query-c3', 'api-search-c2', 'runbook-oom-c3', 'eval-guide-c1', 'ops-metrics-c2']
- `u006` [unanswerable] 知识库的月度调用量预算是多少？ → 期望 ['<应拒答>']，实际 ['api-query-c3', 'eval-guide-c1', 'eval-guide-c3', 'security-baseline-c1', 'prd-kb-c4']
- `u007` [unanswerable] Milvus 使用的对象存储桶名是什么？ → 期望 ['<应拒答>']，实际 ['deploy-c2', 'deploy-c1', 'onboarding-c2', 'runbook-oom-c1', 'runbook-oom-c3']
- `u008` [unanswerable] 团队的 on-call 轮值表在哪里？ → 期望 ['<应拒答>']，实际 ['api-query-c3', 'prd-kb-c1', 'security-baseline-c1', 'api-auth-c1', 'prd-kb-c4']
