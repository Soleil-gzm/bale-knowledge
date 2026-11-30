"""RRF 混合召回评测后端：纯函数与组合后端的确定性契约。"""

from backend.domain.models import Chunk, SearchHit
from eval.backends import RRF_K, HybridVectorStore, rrf_fuse


def hit(cid, score, content=None):
    return SearchHit(
        content or cid,
        score,
        "docs",
        {"source": "guide.md"},
        source="guide.md",
        chunk_id=cid,
        document_id="d1",
    )


class FakeStore:
    def __init__(self, results=None):
        self.results = results or []
        self.added = []
        self.cleared = []
        self.searches = []

    def add(self, chunks, *, namespace):
        self.added.append((chunks, namespace))

    def search(self, query, *, namespace, top_k, filter_expression=None):
        self.searches.append((query, namespace, top_k, filter_expression))
        return self.results[:top_k]

    def info(self, namespace):
        return {"namespace": namespace, "chunks": len(self.results)}

    def clear(self, namespace):
        self.cleared.append(namespace)
        return True


# --- RRF 纯函数 ------------------------------------------------------------

def test_rrf_empty_rankings_return_empty():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_rrf_promotes_documents_found_by_both_routes():
    lexical = [hit("a", 0.9), hit("b", 0.4)]
    dense = [hit("b", 0.88), hit("a", 0.3)]

    merged = rrf_fuse([lexical, dense])

    assert [h.chunk_id for h in merged] == ["a", "b"]
    # a: 1/(k+1) + 1/(k+2)，b: 1/(k+2) + 1/(k+1) 相同，按 key 稳定排序打破平局
    assert merged[0].score >= merged[1].score
    assert all(0.0 < h.score <= 1.0 for h in merged)


def test_rrf_score_is_normalized_to_unit_interval():
    merged = rrf_fuse([[hit("a", 0.9)], [hit("a", 0.9)]])

    assert len(merged) == 1
    assert merged[0].score == 1.0  # 两路都排第一 = 理论上限


def test_rrf_single_route_score_is_about_half_of_both_routes():
    """一路缺席时不应被归一化放大到满分，否则抹掉多路共识信号。"""
    only_one = rrf_fuse([[hit("a", 0.9)], []])
    both = rrf_fuse([[hit("a", 0.9)], [hit("a", 0.9)]])

    assert 0.0 < only_one[0].score < both[0].score
    assert only_one[0].score == 0.5
    assert both[0].score == 1.0


def test_rrf_deduplicates_by_chunk_id_and_keeps_metadata():
    first = hit("a", 0.9, "content-a")
    second = hit("a", 0.7, "content-a")
    merged = rrf_fuse([[first], [second]])

    assert len(merged) == 1
    assert merged[0].content == "content-a"
    assert merged[0].source == "guide.md"
    assert merged[0].document_id == "d1"


def test_rrf_falls_back_to_content_when_chunk_id_missing():
    merged = rrf_fuse([[SearchHit("same text", 0.9, "docs")],
                       [SearchHit("same text", 0.8, "docs")]])

    assert len(merged) == 1


def test_rrf_honors_top_k_and_is_deterministic():
    rankings = [[hit(f"c{i}", 1.0 - i / 10) for i in range(6)]]
    first = rrf_fuse(rankings, top_k=3)
    second = rrf_fuse(rankings, top_k=3)

    assert len(first) == 3
    assert [h.chunk_id for h in first] == [h.chunk_id for h in second]


def test_rrf_k_constant_is_standard():
    assert RRF_K == 60


# --- HybridVectorStore 组合后端 ---------------------------------------------

def test_hybrid_writes_to_both_routes_and_clears_both():
    lexical, dense = FakeStore(), FakeStore()
    store = HybridVectorStore(lexical, dense)
    chunks = [Chunk("text", {"chunk_id": "c1"})]

    store.add(chunks, namespace="docs")
    assert lexical.added == [(chunks, "docs")]
    assert dense.added == [(chunks, "docs")]

    assert store.clear("docs") is True
    assert lexical.cleared == ["docs"] and dense.cleared == ["docs"]


def test_hybrid_searches_both_routes_and_fuses():
    lexical = FakeStore([hit("a", 0.9), hit("b", 0.5)])
    dense = FakeStore([hit("b", 0.88), hit("c", 0.4)])
    store = HybridVectorStore(lexical, dense)

    merged = store.search("q", namespace="docs", top_k=3, filter_expression='kb_id == "docs"')

    assert {h.chunk_id for h in merged} == {"a", "b", "c"}
    assert all(0.0 <= h.score <= 1.0 for h in merged)
    for fake in (lexical, dense):
        assert fake.searches == [("q", "docs", 3, 'kb_id == "docs"')]


def test_hybrid_respects_top_k_truncation():
    lexical = FakeStore([hit(f"a{i}", 0.9) for i in range(5)])
    dense = FakeStore([hit(f"b{i}", 0.8) for i in range(5)])
    store = HybridVectorStore(lexical, dense)

    assert len(store.search("q", namespace="docs", top_k=4)) == 4


def test_hybrid_info_delegates_to_dense_route():
    dense = FakeStore([hit("a", 0.9)])
    store = HybridVectorStore(FakeStore(), dense)

    assert store.info("docs") == {"namespace": "docs", "chunks": 1}


def test_hybrid_survives_one_empty_route():
    store = HybridVectorStore(FakeStore(), FakeStore([hit("a", 0.9)]))

    merged = store.search("q", namespace="docs", top_k=5)

    assert [h.chunk_id for h in merged] == ["a"]
