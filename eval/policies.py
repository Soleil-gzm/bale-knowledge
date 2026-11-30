"""拒答策略对比：纯函数，回答「该不该答」而不调用生成模型。

三种口径：
- ``none``：不拒答，总有答案（等价于完全依赖模型自觉，容易编造）；
- ``threshold``：仅相似度阈值过滤，命中为空才拒答（当前生产口径）；
- ``floor``：阈值过滤之后再要求 top1 达到低分底线，证据太弱也拒答。

指标含义：
- ``answered_answerable``：可回答问题被作答的比例（该答有没有答）；
- ``rejected_unanswerable``：超纲问题被拒答的比例（不该答有没有答）；
- ``refusal_accuracy``：两者合并的正确率；
- ``effective_recall``：可回答问题中「既作答又命中」的平均召回，未作答记 0，
  用来衡量端到端有效覆盖，避免只看作答率自我感觉良好。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from backend.services.abstention import should_abstain

from .metrics import mean, recall_at_k


@dataclass(frozen=True, slots=True)
class PolicyCase:
    """一条用例在某个阈值下的检索结果，与具体后端无关。"""

    is_unanswerable: bool
    relevant_chunk_ids: frozenset[str]
    chunk_ids: tuple[str, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PolicyReport:
    name: str
    floor: float | None
    answered_answerable: float
    rejected_unanswerable: float
    refusal_accuracy: float
    effective_recall: float


def decide_answered(scores: Sequence[float], *, floor: float | None = None) -> bool:
    """是否作答：无命中必拒答；配置底线时 top1 低于底线也拒答。

    低分部分直接复用生产的 ``should_abstain``，避免评测与线上判定分叉。
    """
    if not scores:
        return False
    return not should_abstain(top_score=scores[0], min_score=floor)


def evaluate_policy(
    cases: Sequence[PolicyCase],
    *,
    name: str,
    floor: float | None,
    k: int,
    always_answer: bool = False,
) -> PolicyReport:
    answerable = [case for case in cases if not case.is_unanswerable]
    unanswerable = [case for case in cases if case.is_unanswerable]

    def answered(case: PolicyCase) -> bool:
        return True if always_answer else decide_answered(case.scores, floor=floor)

    answered_answerable = (
        mean([1.0 if answered(case) else 0.0 for case in answerable]) if answerable else 0.0
    )
    rejected_unanswerable = (
        mean([0.0 if answered(case) else 1.0 for case in unanswerable]) if unanswerable else 0.0
    )
    correct = sum(1 for case in answerable if answered(case)) + sum(
        1 for case in unanswerable if not answered(case)
    )
    total = len(cases)

    effective = mean(
        [
            recall_at_k(case.chunk_ids, case.relevant_chunk_ids, k) if answered(case) else 0.0
            for case in answerable
        ]
    )

    return PolicyReport(
        name=name,
        floor=floor,
        answered_answerable=answered_answerable,
        rejected_unanswerable=rejected_unanswerable,
        refusal_accuracy=correct / total if total else 0.0,
        effective_recall=effective,
    )


def compare_policies(
    cases: Sequence[PolicyCase],
    *,
    k: int,
    floors: Sequence[float] = (),
) -> list[PolicyReport]:
    """固定检出口径，对比「不拒答 / 仅阈值 / 阈值+低分底线」。"""
    reports = [
        evaluate_policy(cases, name="不拒答（基线）", floor=None, k=k, always_answer=True),
        evaluate_policy(cases, name="仅相似度阈值（当前）", floor=None, k=k),
    ]
    for floor in floors:
        reports.append(
            evaluate_policy(
                cases, name=f"阈值 + top1≥{floor:.2f}", floor=floor, k=k
            )
        )
    return reports
