"""doc2query 生产侧契约测试：全部使用替身，不调用 ollama / Milvus。"""

from backend.adapters.doc2query_store import PseudoQueryExpandingStore
from backend.adapters.pseudo_query import PSEUDO_QUERY_FLAG
from backend.config import MilvusSettings
from backend.domain.models import Chunk, SearchHit


class FakeBaseStore:
    def __init__(self):
        self.added = []
        self.searches = []
        self.info_calls = []
        self.clears = []

    def add(self, chunks, *, namespace):
        self.added.append((list(chunks), namespace))

    def search(self, query, *, namespace, top_k, filter_expression=None):
        self.searches.append((query, namespace, top_k, filter_expression))
        return [
            SearchHit(content="hit", score=0.9, namespace=namespace, chunk_id="c1")
        ]

    def info(self, namespace):
        self.info_calls.append(namespace)
        return {"collection_name": namespace}

    def clear(self, namespace):
        self.clears.append(namespace)
        return True


class FakeExpander:
    """测试替身：把每个 chunk 展开为原块 + 1 条伪问题块。"""

    def __init__(self):
        self.calls = []

    def expand(self, chunks):
        self.calls.append(list(chunks))
        expanded = []
        for chunk in chunks:
            expanded.append(chunk)
            metadata = dict(chunk.metadata)
            chunk_id = str(metadata.get("chunk_id", ""))
            expanded.append(
                Chunk(
                    content=f"用户会怎么问 {chunk_id}?",
                    metadata={**metadata, "row_id": f"{chunk_id}::pq0", PSEUDO_QUERY_FLAG: True},
                )
            )
        return expanded


def test_expanding_store_adds_expanded_chunks():
    base = FakeBaseStore()
    expander = FakeExpander()
    store = PseudoQueryExpandingStore(base, expander)

    original = Chunk("鉴权：Header 携带 X-API-Key", {"chunk_id": "c1", "source": "api.md"})
    store.add([original], namespace="ns")

    assert expander.calls == [[original]]
    expanded, namespace = base.added[0]
    assert namespace == "ns"
    assert len(expanded) == 2
    assert expanded[0] is original
    assert expanded[1].metadata["chunk_id"] == "c1"
    assert expanded[1].metadata["pseudo_query"] is True
    assert expanded[1].metadata["row_id"] == "c1::pq0"


def test_expanding_store_passes_search_through():
    base = FakeBaseStore()
    store = PseudoQueryExpandingStore(base, FakeExpander())

    hits = store.search("query", namespace="ns", top_k=5, filter_expression="x == 1")

    assert base.searches == [("query", "ns", 5, "x == 1")]
    assert [h.chunk_id for h in hits] == ["c1"]


def test_expanding_store_passes_info_and_clear_through():
    base = FakeBaseStore()
    store = PseudoQueryExpandingStore(base, FakeExpander())

    assert store.info("ns") == {"collection_name": "ns"}
    assert store.clear("ns") is True
    assert base.info_calls == ["ns"]
    assert base.clears == ["ns"]


def test_doc2query_disabled_by_default():
    settings = MilvusSettings.from_env()
    assert settings.doc2query_enabled is False
    assert settings.doc2query_model == ""
    assert settings.doc2query_per_chunk == 4
    assert settings.doc2query_timeout == 90.0


def test_doc2query_enabled_reads_env(monkeypatch):
    monkeypatch.setenv("DOC2QUERY_ENABLED", "true")
    monkeypatch.setenv("DOC2QUERY_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("DOC2QUERY_PER_CHUNK", "6")

    settings = MilvusSettings.from_env()

    assert settings.doc2query_enabled is True
    assert settings.doc2query_model == "qwen2.5:7b"
    assert settings.doc2query_per_chunk == 6
