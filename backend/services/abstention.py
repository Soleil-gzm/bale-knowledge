"""检索层拒答判定：生产与评测共用同一函数，避免口径各自漂移。

- 相似度阈值（``RetrievalService``）负责过滤「不相关的块」；
- 低分底线（这里）负责过滤「相关但证据太弱」的命中。

两者是不同问题：前者决定候选集，后者决定是否值得调用生成模型。
"""

from __future__ import annotations

# 与生成器严格提示词一致的固定拒答文案，便于调用方识别而非解析模型输出。
ABSTAIN_ANSWER = "知识库中没有足够的相关资料，无法回答该问题。"


def should_abstain(*, top_score: float | None, min_score: float | None) -> bool:
    """是否在检索阶段直接拒答。

    `min_score` 为 None 表示未启用低分底线，交由生成端判断；
    `top_score` 为 None 表示没有任何命中。
    """
    if min_score is None:
        return False
    if top_score is None:
        return True
    return top_score < min_score
