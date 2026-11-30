"""重排包装器的行为测试；不加载真实模型，用替身控制打分。"""

from __future__ import annotations

import pytest

from backend.domain.models import Chunk, SearchHit
from eval.backends import RerankVectorStore


class _FixedStore:
    """按预定顺序返回候选，记录收到的 top_k。"""

    name = "fixed"

    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.calls: list[int] = []

    def add(self, chunks, *, namespace: str) -> None:
        return None

    def search(self, query, *, namespace, top_k, filter_expression=None):
        self.calls.append(top_k)
        return list(self.hits[:top_k])

    def info(self, namespace: str):
        return {"namespace": namespace, "chunks": len(self.hits)}

    def clear(self, namespace: str) -> bool:
        return True


class _RecordingReranker:
    """按关键词给固定分数，并记录被打了多少次分。"""

    def __init__(self, table: dict[str, float]) -> None:
        self.table = table
        self.calls: list[tuple[str, int]] = []

    def score(self, query: str, documents):
        documents = list(documents)
        self.calls.append((query, len(documents)))
        return [self.table.get(document, 0.0) for document in documents]


def _hit(chunk_id: str, content: str, score: float) -> SearchHit:
    return SearchHit(
        content=content,
        score=score,
        namespace="ns",
        metadata={"chunk_id": chunk_id},
        source="doc.txt",
        chunk_id=chunk_id,
        document_id="doc",
    )


def _store() -> _FixedStore:
    return _FixedStore(
        [
            _hit("a", "术语很像但不回答", 0.90),
            _hit("b", "真正回答了问题", 0.70),
            _hit("c", "弱相关", 0.60),
        ]
    )


def test_rerank_reorders_by_cross_encoder_score():
    base = _store()
    reranker = _RecordingReranker({"真正回答了问题": 0.98, "术语很像但不回答": 0.02, "弱相关": 0.5})
    store = RerankVectorStore(base, reranker, recall_k=3)

    hits = store.search("问题", namespace="ns", top_k=3)

    assert [hit.chunk_id for hit in hits] == ["b", "c", "a"]
    assert hits[0].score == pytest.approx(0.98)


def test_rerank_keeps_original_score_in_metadata():
    store = RerankVectorStore(
        _store(), _RecordingReranker({"真正回答了问题": 0.98}), recall_k=3
    )

    hits = store.search("问题", namespace="ns", top_k=3)

    top = next(hit for hit in hits if hit.chunk_id == "b")
    assert top.metadata["retrieval_score"] == pytest.approx(0.70)
    assert top.score == pytest.approx(0.98)


def test_rerank_recalls_more_than_it_returns():
    base = _store()
    store = RerankVectorStore(base, _RecordingReranker({}), recall_k=3)

    store.search("问题", namespace="ns", top_k=1)

    assert base.calls == [3]
    assert len(store.search("问题", namespace="ns", top_k=1)) == 1


def test_rerank_caches_scores_per_query():
    base = _store()
    reranker = _RecordingReranker({"真正回答了问题": 0.98})
    store = RerankVectorStore(base, reranker, recall_k=3)

    store.search("问题", namespace="ns", top_k=3)
    store.search("问题", namespace="ns", top_k=2)
    store.search("另一个问题", namespace="ns", top_k=3)

    assert [count for _, count in reranker.calls] == [3, 3]


def test_cache_survives_new_candidates_by_chunk_id():
    base = _store()
    reranker = _RecordingReranker({"真正回答了问题": 0.98})
    store = RerankVectorStore(base, reranker, recall_k=3)

    store.search("问题", namespace="ns", top_k=3)
    base.hits.insert(0, _hit("d", "新增候选", 0.99))
    store.search("问题", namespace="ns", top_k=1)

    # 只有新增的那条需要重新打分。
    assert reranker.calls[-1] == ("问题", 1)


def test_empty_candidates_skip_rerank():
    reranker = _RecordingReranker({})
    store = RerankVectorStore(_FixedStore([]), reranker, recall_k=3)

    assert store.search("问题", namespace="ns", top_k=3) == []
    assert reranker.calls == []


def test_add_and_clear_reset_cache():
    reranker = _RecordingReranker({"真正回答了问题": 0.98})
    store = RerankVectorStore(_store(), reranker, recall_k=3)

    store.search("问题", namespace="ns", top_k=3)
    store.clear("ns")
    store.search("问题", namespace="ns", top_k=3)

    assert len(reranker.calls) == 2


def test_model_path_must_be_a_local_directory(tmp_path):
    """传 repo id 或拼错的路径时立刻报错，而不是让 transformers 去联网。"""
    from backend.adapters.qwen_reranker import QwenReranker

    with pytest.raises(FileNotFoundError, match="绝对路径"):
        QwenReranker(str(tmp_path / "not-downloaded"))
    with pytest.raises(FileNotFoundError, match="绝对路径"):
        QwenReranker("Qwen/Qwen3-Reranker-0.6B")
