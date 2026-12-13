# 贡献指南

感谢你愿意改进 Bale Knowledge！本文档说明开发规范与提交流程。

## 开发环境

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt   # 含 pytest、milvus-lite
```

运行测试：

```bash
pytest
```

本地联调需要 Ollama 与 Milvus（或 `MILVUS_DB_PATH` 本地库），详见 [README.md](../README.md) 快速开始。

## 代码规范

本项目是 Python 3.10+，无强制 formatter / linter 配置，遵循现有代码风格即可：

- 模块顶部用 `from __future__ import annotations`；
- 领域模型用 `@dataclass(frozen=True, slots=True)`；
- 日志只在进程入口配置，库模块只 `logging.getLogger(__name__)`，**不要**在适配器 / 服务层调用 `basicConfig`；
- 配置读取集中在 `backend/config.py` 与 `composition.py`，业务组件只读传入的 settings，不自己 `os.getenv`。

## 分层约束（强约束）

由 `tests/test_architecture_split.py` 自动守护，违反会直接失败：

1. `domain/` 不导入 `services` / `adapters` / `stores` / `composition`；
2. `services/` 只依赖 `domain` 端口，不 import 任何具体 SDK（pymilvus / openai / flask）；
3. `adapters/` 之间不互相 import；
4. 新外部依赖一律先落 `domain/ports.py` 的 Protocol，再在 `adapters/` 写实现，最后由 `composition.py` 接线。

新增行为的推荐落点：

- 业务规则（拒答、阈值、top_k 钳制）→ `services/` 或 `domain/`；
- SDK / 协议细节 → `adapters/`；
- 组装 → 只改 `composition.py`。

## 提交流程

1. Fork 并新建分支：`git checkout -b feat/your-feature`；
2. **小步提交**，每个 commit 只做一件事；
3. commit message 使用英文，建议格式：

   ```
   feat: add collection lifecycle endpoint
   fix: clamp top_k before Milvus query
   docs: update configuration reference
   test: cover abstention policy boundary
   ```

4. 确保 `pytest` 全绿；
5. 涉及检索行为变更时，在 `eval/` 下跑一次 Golden Set 评测并把结论写进 PR 描述；
6. 发起 Pull Request，描述：动机 / 做法 / 评测或测试证据。

## 实验性特性上生产的约定

评测侧的实验（重排、混合 RRF、查询改写）**默认不上生产**。要把某个实验从 `eval/backends.py` 上移到 `backend/composition.py`，需要同时满足：

- Golden Set 上有可测量的净收益（召回或拒答准确率提升，且无副作用）；
- 阈值口径已重扫并写进 `docs/configuration.md`；
- 生产与评测共用同一份判定函数，不复制逻辑。

## 报告 Bug

提 Issue 时请附上：

- 复现步骤；
- 相关环境（OS、Python 版本、Ollama / Milvus 版本）；
- 服务端日志片段（脱敏后）；
- 期望行为 vs 实际行为。
