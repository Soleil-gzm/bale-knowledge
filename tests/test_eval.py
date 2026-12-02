"""评测框架自身的正确性测试：指标、数据校验、阈值复用、后端确定性。"""

import json

from backend.domain.models import Chunk, SearchHit
from eval.backends import LexicalVectorStore, tokenize
from eval.dataset import GoldenCase, GoldenSet, load_golden_set
from eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from eval.runner import evaluate, render_markdown


class FixedScoreStore:
    """返回固定分数，用于验证阈值过滤确实走生产 RetrievalService。"""

    def clear(self, namespace):
        return True

    def add(self, chunks, *, namespace):
        return None

    def search(self, query, *, namespace, top_k, filter_expression=None):
        return [
            SearchHit(content="high", score=0.9, namespace=namespace, chunk_id="a"),
            SearchHit(content="low", score=0.3, namespace=namespace, chunk_id="b"),
        ][:top_k]


class OracleStore:
    """按标注直接返回相关块，用于验证指标端到端能拿满分。"""

    def __init__(self, cases):
        self.cases = {case.query: case for case in cases}

    def clear(self, namespace):
        return True

    def add(self, chunks, *, namespace):
        return None

    def search(self, query, *, namespace, top_k, filter_expression=None):
        case = self.cases[query]
        return [
            SearchHit(content=cid, score=1.0, namespace=namespace, chunk_id=cid)
            for cid in sorted(case.relevant_chunk_ids)[:top_k]
        ]


def _golden(cases):
    return GoldenSet(
        namespace="test",
        chunks=(Chunk(content="content", metadata={"chunk_id": "a"}),),
        cases=tuple(cases),
    )


def test_metrics_handle_ranking_and_unknown_relevance():
    assert recall_at_k(["a", "x"], frozenset({"a"}), 2) == 1.0
    assert recall_at_k(["x", "y"], frozenset({"a"}), 2) == 0.0
    assert recall_at_k(["x"], frozenset(), 1) == 0.0  # 超纲问题不计入召回
    assert precision_at_k(["a", "x"], frozenset({"a"}), 2) == 0.5
    assert reciprocal_rank(["x", "a"], frozenset({"a"})) == 0.5
    assert reciprocal_rank(["x"], frozenset({"a"})) == 0.0
    assert ndcg_at_k(["a"], frozenset({"a"}), 1) == 1.0
    assert ndcg_at_k(["x"], frozenset({"a"}), 1) == 0.0


def test_dataset_rejects_dangling_references(tmp_path):
    payload = {
        "namespace": "test",
        "corpus": [{"chunk_id": "a", "content": "text"}],
        "cases": [{"id": "q1", "query": "q", "relevant_chunk_ids": ["missing"], "category": "factual"}],
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        load_golden_set(path)
        assert False, "应拒绝引用不存在 chunk 的用例"
    except ValueError as exc:
        assert "missing" in str(exc)


def test_dataset_loads_fixture_well_formed():
    golden = load_golden_set("eval/fixtures/golden_set.json")
    assert len(golden.chunks) == 49
    assert len(golden.cases) == 42
    assert sum(case.is_unanswerable for case in golden.cases) == 8
    # 五类问题都要有足够样本，避免单类指标由 1-2 条用例决定。
    categories = {case.category for case in golden.cases}
    assert categories == {"factual", "identifier", "comparison", "paraphrase", "unanswerable"}


def test_evaluate_reuses_production_threshold_filter():
    case = GoldenCase("q1", "q", frozenset({"a"}), "factual")
    result = evaluate(
        _golden([case]),
        lambda: FixedScoreStore(),
        thresholds=(0.0, 0.5),
        backend_name="fixed",
    )
    assert result.case_results[0.0][0].retrieved_chunk_ids == ("a", "b")
    assert result.case_results[0.5][0].retrieved_chunk_ids == ("a",)


def test_oracle_achieves_full_recall_and_refusal():
    cases = [
        GoldenCase("q1", "q", frozenset({"a"}), "factual"),
        GoldenCase("q2", "none", frozenset(), "unanswerable"),
    ]
    result = evaluate(
        _golden(cases),
        lambda: OracleStore(cases),
        thresholds=(0.5,),
        backend_name="oracle",
    )
    report = result.reports[0]
    assert report.recall == 1.0
    assert report.mrr == 1.0
    assert report.ndcg == 1.0
    assert report.refusal_accuracy == 1.0
    assert "无失败用例" in render_markdown(result)


def test_compare_helper_uses_ranking_not_threshold():
    from eval.compare import _failures, _ranking

    cases = [
        GoldenCase("q1", "q", frozenset({"a"}), "factual"),
        GoldenCase("q2", "none", frozenset(), "unanswerable"),
    ]
    result = evaluate(
        _golden(cases),
        lambda: OracleStore(cases),
        thresholds=(0.0,),
        backend_name="oracle",
    )
    assert _failures(result, 0.0) == set()
    assert _ranking(result, 0.0, 5)["Recall@k"] == 1.0


def test_ollama_milvus_backend_roundtrip(monkeypatch, tmp_path):
    """用假 embedding 验证 ollama+milvus-lite 的 add/search/clear 链路，不依赖服务。"""

    class FakeEmbeddings:
        def __init__(self, *args, **kwargs):
            pass

        def embed_documents(self, texts):
            return [[float(len(text) % 7), 1.0, 0.0, 0.0] for text in texts]

    monkeypatch.setattr("eval.backends.OllamaEmbeddings", FakeEmbeddings)
    from eval.backends import OllamaMilvusStore

    store = OllamaMilvusStore(str(tmp_path / "test.db"), dimension=4)
    store.clear("test")
    store.add(
        [
            Chunk(content="内存溢出", metadata={"chunk_id": "c1", "document_id": "d1", "source": "a.md"}),
            Chunk(content="鉴权配置", metadata={"chunk_id": "c2", "document_id": "d2", "source": "b.md"}),
        ],
        namespace="test",
    )
    assert store.info("test")["chunks"] == 2
    hits = store.search("内存", namespace="test", top_k=2)
    assert {hit.chunk_id for hit in hits} == {"c1", "c2"}
    assert all("chunk_id" in hit.metadata for hit in hits)
    assert store.clear("test") is True
    assert store.info("test")["chunks"] == 0


def test_lexical_backend_is_deterministic_and_filters():
    chunks = [Chunk(content="Milvus 查询节点内存溢出", metadata={"chunk_id": "a"})]
    store = LexicalVectorStore()
    store.add(chunks, namespace="test")
    first = store.search("内存溢出", namespace="test", top_k=5)
    second = store.search("内存溢出", namespace="test", top_k=5)
    assert [hit.chunk_id for hit in first] == [hit.chunk_id for hit in second]
    assert first[0].score > 0
    assert store.search("内存溢出", namespace="test", top_k=5, filter_expression='chunk_id == "b"') == []
    assert "milvus" in tokenize("Milvus 查询")
