# Golden Set 检索评测报告

- 后端：`ollama-milvus-lite`
- 命名空间：`eval-fixtures`
- 语料：49 块；用例：42 条（可回答 34 / 超纲 8）
- 评测位置：k=5，候选数见运行参数
- 相关性判定：chunk_id 精确匹配；召回/排序指标仅统计可回答用例

## 阈值扫描

| 阈值 | Recall@k | MRR@k | Precision@k | nDCG@k | F1@k | 应答率 | 拒答率 | 拒答准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 0.912 | 0.819 | 0.218 | 0.837 | 0.351 | 1.000 | 0.000 | 0.810 |
| 0.30 | 0.912 | 0.819 | 0.218 | 0.837 | 0.351 | 1.000 | 0.000 | 0.810 |
| 0.40 | 0.882 | 0.809 | 0.212 | 0.822 | 0.342 | 1.000 | 0.250 | 0.857 |
| 0.50 | 0.882 | 0.809 | 0.212 | 0.822 | 0.342 | 1.000 | 0.750 | 0.952 |
| 0.55 | 0.868 | 0.809 | 0.206 | 0.814 | 0.333 | 0.971 | 0.750 | 0.929 |
| 0.60 | 0.824 | 0.779 | 0.194 | 0.774 | 0.314 | 0.941 | 0.750 | 0.905 |
| 0.65 | 0.632 | 0.676 | 0.147 | 0.627 | 0.239 | 0.853 | 0.875 | 0.857 |
| 0.70 | 0.412 | 0.456 | 0.094 | 0.414 | 0.153 | 0.500 | 1.000 | 0.595 |

F1 最高阈值：**0.00**（F1=0.351，拒答准确率=0.810）。

> 阈值越高越保守：超纲问题更易拒答，但可回答问题也可能被过滤。
> 当前后端为真实向量检索（milvus-lite + 本地 ollama embedding）。

## 拒答策略对比（固定阈值 0.50）

| 策略 | 可回答被作答 | 超纲被拒答 | 拒答准确率 | 有效召回@k |
| --- | --- | --- | --- | --- |
| 不拒答（基线） | 1.000 | 0.000 | 0.810 | 0.882 |
| 仅相似度阈值（当前） | 1.000 | 0.750 | 0.952 | 0.882 |
| 阈值 + top1≥0.55 | 0.971 | 0.750 | 0.929 | 0.882 |
| 阈值 + top1≥0.60 | 0.941 | 0.750 | 0.905 | 0.853 |
| 阈值 + top1≥0.65 | 0.853 | 0.875 | 0.857 | 0.794 |
| 阈值 + top1≥0.70 | 0.500 | 1.000 | 0.595 | 0.500 |

> 「有效召回」对未作答的可回答问题记 0，等价于「既作答又命中」的覆盖率。
> 低分底线的作用是拦掉「过阈值但证据很弱」的命中；底线过高会连正确证据一起拒掉。

## 失败明细（阈值 0.00）

- `u001` [unanswerable] 公司的差旅报销标准是多少？ → 期望 ['<应拒答>']，实际 ['api-query-c3', 'dd-c2', 'faq-c1', 'ops-metrics-c3', 'eval-guide-c3']
- `u002` [unanswerable] 当前生产环境使用的是什么型号的 GPU？ → 期望 ['<应拒答>']，实际 ['changelog-c1', 'runbook-oom-c3', 'api-query-c3', 'onboarding-c2', 'api-auth-c1']
- `u003` [unanswerable] 这个项目的负责人是谁？ → 期望 ['<应拒答>']，实际 ['api-query-c3', 'prd-kb-c1', 'api-query-c1', 'api-query-c2', 'api-auth-c1']
- `u004` [unanswerable] 2027 年的季度目标是什么？ → 期望 ['<应拒答>']，实际 ['ops-metrics-c2', 'prd-kb-c2', 'adr-007-c1', 'adr-007-c2', 'changelog-c2']
- `f007` [factual] 首版知识库支持哪些文件类型？ → 期望 ['runbook-upload-c2']，实际 ['api-query-c1', 'security-baseline-c1', 'api-search-c2', 'api-auth-c1', 'prd-kb-c4']
- `c007` [comparison] 相似度阈值和 k 分别约束什么？ → 期望 ['api-search-c1', 'runbook-upload-c1']，实际 ['eval-guide-c3', 'dd-c2', 'faq-c1', 'changelog-c2', 'eval-guide-c1']
- `p008` [paraphrase] 回答能查到具体是哪份文档的哪一块吗？ → 期望 ['prd-kb-c4']，实际 ['api-query-c3', 'api-search-c2', 'security-baseline-c1', 'runbook-upload-c1', 'eval-guide-c1']
- `u005` [unanswerable] 知识库集群一共有几个查询节点？ → 期望 ['<应拒答>']，实际 ['runbook-oom-c3', 'api-query-c1', 'api-search-c1', 'deploy-c2', 'api-query-c3']
- `u006` [unanswerable] 知识库的月度调用量预算是多少？ → 期望 ['<应拒答>']，实际 ['api-query-c1', 'ops-metrics-c2', 'api-query-c3', 'prd-kb-c1', 'api-auth-c1']
- `u007` [unanswerable] Milvus 使用的对象存储桶名是什么？ → 期望 ['<应拒答>']，实际 ['deploy-c1', 'deploy-c2', 'deploy-c3', 'onboarding-c2', 'runbook-oom-c3']
- `u008` [unanswerable] 团队的 on-call 轮值表在哪里？ → 期望 ['<应拒答>']，实际 ['api-query-c3', 'api-query-c1', 'api-auth-c1', 'api-search-c1', 'ops-metrics-c2']
