"""Milvus 原生 BM25 与混合检索后端契约（本地 milvus-lite，无需外部服务）。"""

from backend.adapters.lexical_schema import RRF_K
from backend.domain.models import Chunk
from eval.backends import MilvusBM25Store, MilvusHybridStore


def _chunks():
    return [
        Chunk(
            "错误码 ERR_4021 表示鉴权失败",
            {"chunk_id": "c1", "document_id": "d1", "source": "a.md"},
        ),
        Chunk(
            "ADR-007 记录混合检索决策",
            {"chunk_id": "c2", "document_id": "d2", "source": "b.md"},
        ),
    ]


def test_rrf_k_shared_with_lexical_schema():
    assert RRF_K == 60


def test_bm25_backend_roundtrip_and_native_filter(tmp_path):
    store = MilvusBM25Store(str(tmp_path / "bm25.db"))
    assert store.clear("docs") is True
    store.add(_chunks(), namespace="docs")

    assert store.info("docs")["chunks"] == 2
    hits = store.search("ERR_4021", namespace="docs", top_k=2)
    assert hits[0].chunk_id == "c1"
    assert all(hit.score < 0 for hit in hits)  # BM25 distance 为负值

    filtered = store.search(
        "ADR-007", namespace="docs", top_k=2, filter_expression='chunk_id == "c2"'
    )
    assert [hit.chunk_id for hit in filtered] == ["c2"]

    assert store.clear("docs") is True
    assert store.info("docs")["chunks"] == 0


def test_bm25_search_passes_none_filter_when_unset(monkeypatch, tmp_path):
    """部分 pymilvus 版本把空字符串当表达式会报错，无过滤时必须传 None。"""
    store = MilvusBM25Store(str(tmp_path / "bm25.db"))
    store.add(_chunks(), namespace="docs")
    captured: dict = {}
    real_search = store.client.search

    def spy(**kwargs):
        captured["filter"] = kwargs.get("filter", "MISSING")
        return real_search(**kwargs)

    monkeypatch.setattr(store.client, "search", spy)
    store.search("ERR_4021", namespace="docs", top_k=1)
    assert captured["filter"] is None

    store.search(
        "ERR_4021", namespace="docs", top_k=1, filter_expression='chunk_id == "c1"'
    )
    assert captured["filter"] == 'chunk_id == "c1"'


def test_bm25_backend_handles_chinese_and_identifier(tmp_path):
    store = MilvusBM25Store(str(tmp_path / "bm25.db"))
    store.add(_chunks(), namespace="docs")

    assert store.search("鉴权失败", namespace="docs", top_k=1)[0].chunk_id == "c1"
    assert store.search("ADR-007", namespace="docs", top_k=1)[0].chunk_id == "c2"


def test_hybrid_backend_roundtrip_and_native_filter(monkeypatch, tmp_path):
    """用假 embedding 验证 dense+sparse 同集合与引擎内 RRF，不依赖 ollama。"""

    class FakeEmbeddings:
        def __init__(self, *args, **kwargs):
            pass

        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] if "ERR" in text else [0.0, 1.0, 0.0, 0.0] for text in texts]

    monkeypatch.setattr("eval.backends.OllamaEmbeddings", FakeEmbeddings)
    store = MilvusHybridStore(str(tmp_path / "hybrid.db"), dimension=4)
    assert store.clear("docs") is True
    store.add(_chunks(), namespace="docs")

    assert store.info("docs")["chunks"] == 2
    hits = store.search("ERR 鉴权", namespace="docs", top_k=2)
    assert {hit.chunk_id for hit in hits} == {"c1", "c2"}
    assert all(0.0 < hit.score < 1.0 for hit in hits)  # 原始 RRF 分

    filtered = store.search(
        "ERR 鉴权", namespace="docs", top_k=2, filter_expression='chunk_id == "c2"'
    )
    assert [hit.chunk_id for hit in filtered] == ["c2"]

    assert store.clear("docs") is True
    assert store.info("docs")["chunks"] == 0
