"""拒答策略对比的纯函数测试。"""

import pytest

from eval.policies import PolicyCase, compare_policies, decide_answered, evaluate_policy


def _case(scores, relevant=(), *, chunk_ids=None):
    return PolicyCase(
        is_unanswerable=not relevant,
        relevant_chunk_ids=frozenset(relevant),
        chunk_ids=tuple(chunk_ids or relevant),
        scores=tuple(scores),
    )


def test_decide_answered_requires_hits():
    assert decide_answered(()) is False


def test_decide_answered_without_floor_accepts_any_hit():
    assert decide_answered((0.51,)) is True


def test_decide_answered_respects_floor():
    assert decide_answered((0.59,), floor=0.6) is False
    assert decide_answered((0.6,), floor=0.6) is True


def _mixed_cases():
    return [
        _case((0.80,), {"a"}),          # 可回答、命中、分数高
        _case((), {"b"}),               # 可回答、被阈值过滤
        _case((0.52,)),                 # 超纲、但有一条过阈值噪声
        _case(()),                      # 超纲、干净拒答
    ]


def test_policy_without_abstention_always_answers():
    report = evaluate_policy(
        _mixed_cases(), name="不拒答", floor=None, k=5, always_answer=True
    )

    assert report.answered_answerable == pytest.approx(1.0)
    assert report.rejected_unanswerable == pytest.approx(0.0)
    assert report.refusal_accuracy == pytest.approx(0.5)


def test_threshold_only_policy_refuses_on_empty_hits():
    report = evaluate_policy(_mixed_cases(), name="仅阈值", floor=None, k=5)

    assert report.answered_answerable == pytest.approx(0.5)
    assert report.rejected_unanswerable == pytest.approx(0.5)
    assert report.refusal_accuracy == pytest.approx(0.5)
    assert report.effective_recall == pytest.approx(0.5)


def test_floor_policy_rejects_weak_hits():
    report = evaluate_policy(_mixed_cases(), name="阈值+底线", floor=0.6, k=5)

    assert report.answered_answerable == pytest.approx(0.5)
    assert report.rejected_unanswerable == pytest.approx(1.0)
    assert report.refusal_accuracy == pytest.approx(0.75)


def test_compare_policies_returns_baseline_threshold_and_floors():
    reports = compare_policies(_mixed_cases(), k=5, floors=(0.55, 0.6))

    assert [report.floor for report in reports] == [None, None, 0.55, 0.6]
    assert reports[0].name.startswith("不拒答")
    assert reports[1].name.startswith("仅相似度阈值")
    # 底线越高，拒答越积极，拒答准确率不应下降（本例）
    assert reports[3].refusal_accuracy >= reports[2].refusal_accuracy


def test_compare_policies_without_floors_only_returns_baselines():
    reports = compare_policies(_mixed_cases(), k=5)

    assert len(reports) == 2
