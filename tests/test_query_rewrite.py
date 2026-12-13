"""查询改写实验的契约测试：全部使用替身，不调用 ollama。"""

from backend.domain.models import Chunk, SearchHit
from eval import query_rewrite as qr


class FakeBase:
    def __init__(self, results=None):
        self.results = results or {}
        self.searches = []
        self.added = []
        self.name = "fake"

    def add(self, chunks, *, namespace):
        self.added.append((list(chunks), namespace))

    def search(self, query, *, namespace, top_k, filter_expression=None):
        self.searches.append((query, namespace, top_k, filter_expression))
        return list(self.results.get(query, []))

    def info(self, namespace):
        return {"collection_name": namespace}

    def clear(self, namespace):
        return True


class FakeRewriter:
    def __init__(self, variants):
        self.variants = tuple(variants)
        self.calls = []

    def rewrite(self, query):
        self.calls.append(query)
        return self.variants


class FakeGenerator:
    """测试替身：同时提供 generate() 与 expand()，与生产 adapter 接口对齐。"""

    def __init__(self, questions):
        self.questions = tuple(questions)
        self.calls = []

    def generate(self, content):
        self.calls.append(content)
        return self.questions

    def expand(self, chunks):
        expanded = []
        for chunk in chunks:
            expanded.append(chunk)
            self.calls.append(chunk.content)
            metadata = dict(chunk.metadata)
            chunk_id = str(metadata.get("chunk_id", ""))
            for index, question in enumerate(self.questions):
                expanded.append(
                    Chunk(
                        content=question,
                        metadata={**metadata, "row_id": f"{chunk_id}::pq{index}", "pseudo_query": True},
                    )
                )
        return expanded


def hit(chunk_id, score):
    return SearchHit(chunk_id, score, "ns", chunk_id=chunk_id)


def test_merge_max_score_keeps_highest_and_orders_by_score():
    merged = qr._merge_max_score(
        [[hit("a", 0.40), hit("b", 0.90)], [hit("a", 0.75), hit("c", 0.60)]],
        top_k=2,
    )

    assert [h.chunk_id for h in merged] == ["b", "a"]
    assert merged[1].score == 0.75


def test_query_rewrite_store_fuses_original_and_rewrites():
    results = {
        "原问题": [hit("a", 0.40), hit("b", 0.70)],
        "改写一": [hit("a", 0.88), hit("c", 0.55)],
        "改写二": [hit("b", 0.65)],
    }
    base = FakeBase(results)
    store = qr.QueryRewriteStore(base, FakeRewriter(["改写一", "改写二"]))

    hits = store.search("原问题", namespace="ns", top_k=3)

    assert [h.chunk_id for h in hits] == ["a", "b", "c"]
    assert hits[0].score == 0.88
    assert [call[0] for call in base.searches] == ["原问题", "改写一", "改写二"]


def test_query_rewrite_store_delegates_add_info_clear():
    base = FakeBase()
    store = qr.QueryRewriteStore(base, FakeRewriter(["x"]))
    chunks = [Chunk("body", {"chunk_id": "a"})]

    store.add(chunks, namespace="ns")

    assert base.added == [(chunks, "ns")]
    assert store.info("ns") == {"collection_name": "ns"}
    assert store.clear("ns") is True


def test_rewriter_is_cached_per_query(monkeypatch):
    calls = []

    def fake_chat(prompt, **kwargs):
        calls.append(prompt)
        return "改写甲\n改写乙\n改写丙"

    monkeypatch.setattr(qr, "_chat", fake_chat)
    rewriter = qr.OllamaQueryRewriter([Chunk("上传白名单为 txt、pdf")], variants=2)

    assert rewriter.rewrite("密钥放哪") == ("改写甲", "改写乙")
    assert rewriter.rewrite("密钥放哪") == ("改写甲", "改写乙")
    assert len(calls) == 1
    assert "上传白名单" in calls[0]


def test_corpus_excerpt_is_derived_from_chunks():
    excerpt = qr.corpus_excerpt([Chunk("第一行内容很长很长"), Chunk("第二行内容")], per_chunk=5)

    assert excerpt.splitlines() == ["- 第一行内容", "- 第二行内容"]


def test_pseudo_query_store_expands_index_with_original_chunk_id():
    base = FakeBase()
    generator = FakeGenerator(["密钥在哪配置？", "请求头要带什么？"])
    store = qr.PseudoQueryStore(base, generator, per_chunk=2)
    original = Chunk("鉴权：Header 携带 X-API-Key", {"chunk_id": "c1", "source": "api.md"})

    store.add([original], namespace="ns")

    expanded, namespace = base.added[0]
    assert namespace == "ns"
    assert len(expanded) == 3
    assert expanded[0] is original
    assert generator.calls == [original.content]
    for pseudo in expanded[1:]:
        assert pseudo.metadata["chunk_id"] == "c1"
        assert pseudo.metadata["source"] == "api.md"
        assert pseudo.metadata["pseudo_query"] is True
    assert [p.metadata["row_id"] for p in expanded[1:]] == ["c1::pq0", "c1::pq1"]


def test_pseudo_query_store_deduplicates_by_chunk_id():
    base = FakeBase({"q": [hit("a", 0.45), hit("a", 0.82), hit("b", 0.60)]})
    store = qr.PseudoQueryStore(base, FakeGenerator([]))

    hits = store.search("q", namespace="ns", top_k=2)

    assert [h.chunk_id for h in hits] == ["a", "b"]
    assert hits[0].score == 0.82


def test_pseudo_query_generator_calls_backend_per_chunk(monkeypatch):
    """生产版展开器无进程内缓存（评测复用场景已下线）；每次 generate 都调用。"""
    from backend.adapters import pseudo_query as pq

    calls = []

    def fake_chat(prompt, **kwargs):
        calls.append(prompt)
        return "问题一\n问题二\n问题三"

    monkeypatch.setattr(pq, "_chat", fake_chat)
    generator = qr.OllamaPseudoQueryGenerator(
        model="test-model", base_url="http://127.0.0.1:11434", per_chunk=2
    )

    assert generator.generate("正文") == ("问题一", "问题二")
    assert generator.generate("正文") == ("问题一", "问题二")
    assert len(calls) == 2
    assert "正文" in calls[0]
