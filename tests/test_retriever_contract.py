import asyncio
import re

import pytest

from backend.domain.models import SearchHit
from backend.domain.testing import FakeRetriever
from backend.services.retrieval import RetrievalService, filters_to_expression


HITS = [
    SearchHit("first", 0.9, "docs", {"kb_id": "docs", "year": 2024}),
    SearchHit("second", 0.8, "docs", {"kb_id": "docs", "year": 2025}),
    SearchHit("other", 0.7, "other", {"kb_id": "other", "year": 2024}),
]


_CLAUSE = re.compile(r'^(\w+) == ("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false)$')


def matches_expression(metadata: dict, expression: str | None) -> bool:
    """仅用于测试的最小等值表达式求值器。"""
    if not expression:
        return True
    for clause in expression.split(" and "):
        match = _CLAUSE.fullmatch(clause.strip())
        assert match, f"测试求值器不支持的子句: {clause}"
        key, raw = match.groups()
        if raw.startswith('"'):
            expected = raw[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        elif raw in ("true", "false"):
            expected = raw == "true"
        elif "." in raw:
            expected = float(raw)
        else:
            expected = int(raw)
        if metadata.get(key) != expected:
            return False
    return True


class ContractVectorStore:
    def search(self, query, *, namespace, top_k, filter_expression=None):
        return [
            hit
            for hit in HITS
            if hit.namespace == namespace
            and matches_expression(hit.metadata, filter_expression)
        ][:top_k]


def fake_retriever():
    return FakeRetriever(HITS)


def real_retrieval_service():
    return RetrievalService(ContractVectorStore(), similarity_threshold=0.0)


@pytest.mark.parametrize("factory", [fake_retriever, real_retrieval_service])
def test_async_retriever_contract_preserves_namespace_top_k_and_order(factory):
    retriever = factory()

    results = asyncio.run(retriever.search("query", namespace="docs", top_k=1))

    assert results == [HITS[0]]
    assert asyncio.run(retriever.search("query", namespace="missing")) == []


@pytest.mark.parametrize("factory", [fake_retriever, real_retrieval_service])
def test_async_retriever_contract_honors_structured_filters(factory):
    retriever = factory()

    results = asyncio.run(
        retriever.search(
            "query",
            namespace="docs",
            filters={"kb_id": "docs", "year": 2024},
        )
    )

    assert results == [HITS[0]]


def test_filters_to_expression_escapes_and_rejects_invalid_keys():
    assert filters_to_expression({"kb_id": "a\"b", "year": 2024, "ok": True}) == (
        'kb_id == "a\\"b" and year == 2024 and ok == true'
    )
    with pytest.raises(ValueError, match="非法过滤字段"):
        filters_to_expression({"bad key": "x"})
    with pytest.raises(ValueError, match="不受支持"):
        filters_to_expression({"nested": {"a": 1}})
