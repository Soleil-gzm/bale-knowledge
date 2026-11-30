"""检索层低分拒答的行为测试。"""

import pytest

from backend.composition import abstain_min_score_from_env
from backend.domain.models import SearchHit
from backend.services.abstention import should_abstain
from backend.services.generation import ABSTAIN_ANSWER, GenerationService


@pytest.mark.parametrize(
    ("top_score", "min_score", "expected"),
    [
        (0.9, None, False),   # 未启用底线
        (None, 0.6, True),    # 无命中
        (0.59, 0.6, True),    # 证据太弱
        (0.6, 0.6, False),    # 恰好达到底线
        (None, None, False),  # 都未配置
    ],
)
def test_should_abstain_rule(top_score, min_score, expected):
    assert should_abstain(top_score=top_score, min_score=min_score) is expected


class StubRetriever:
    def __init__(self, hits):
        self.hits = list(hits)
        self.calls = []

    def search_sync(self, query, *, namespace, filters=None, top_k=5, filter_expression=None):
        self.calls.append((query, namespace, top_k))
        return self.hits


class StubGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, context):
        self.calls.append((question, context))
        return "模型回答"


def test_abstains_without_hits_when_floor_is_configured():
    retriever = StubRetriever([])
    generator = StubGenerator()
    service = GenerationService(retriever, generator, abstain_min_score=0.6)

    answer = service.answer("没有资料的问题", namespace="docs")

    assert answer.answer == ABSTAIN_ANSWER
    assert answer.sources == []
    assert generator.calls == []  # 不调用生成模型


def test_abstains_when_top_hit_is_below_floor():
    retriever = StubRetriever([SearchHit("弱证据", 0.599, "docs")])
    generator = StubGenerator()
    service = GenerationService(retriever, generator, abstain_min_score=0.6)

    answer = service.answer("证据太弱的问题", namespace="docs")

    assert answer.answer == ABSTAIN_ANSWER
    assert answer.sources == []
    assert generator.calls == []


def test_answers_when_top_hit_meets_floor():
    hit = SearchHit("足够强的证据", 0.6, "docs")
    generator = StubGenerator()
    service = GenerationService(StubRetriever([hit]), generator, abstain_min_score=0.6)

    answer = service.answer("正常问题", namespace="docs")

    assert answer.answer == "模型回答"
    assert answer.sources == [hit]
    assert len(generator.calls) == 1


def test_without_floor_empty_context_is_still_passed_to_generator():
    generator = StubGenerator()
    service = GenerationService(StubRetriever([]), generator)

    answer = service.answer("没有资料的问题", namespace="docs")

    assert answer.answer == "模型回答"
    assert generator.calls and generator.calls[0][1] == ""


def test_abstain_keeps_question_type():
    service = GenerationService(
        StubRetriever([]), StubGenerator(), abstain_min_score=0.6
    )

    answer = service.answer("ERR_OOM_KILL_001 怎么处理？", namespace="docs")

    assert answer.question_type == "精确编号查询"


@pytest.mark.parametrize("raw", ["", "   ", "abc", "-0.1", "1.5"])
def test_invalid_floor_falls_back_to_disabled(monkeypatch, raw):
    monkeypatch.setenv("ABSTAIN_MIN_SCORE", raw)

    assert abstain_min_score_from_env() is None


def test_floor_is_read_from_env(monkeypatch):
    monkeypatch.setenv("ABSTAIN_MIN_SCORE", "0.62")

    assert abstain_min_score_from_env() == pytest.approx(0.62)


def test_floor_is_disabled_when_unset(monkeypatch):
    monkeypatch.delenv("ABSTAIN_MIN_SCORE", raising=False)

    assert abstain_min_score_from_env() is None
