from types import SimpleNamespace

from flask import Flask
from langchain_core.documents import Document

from backend import api_integration
from backend import vector_db_manager as manager_module
from backend import vector_retriever as facade_module
from backend.composition import ServiceContainer
from backend.domain.models import Answer, SearchHit
from backend.services.abstention import ABSTAIN_ANSWER
from backend.services.generation import GenerationService
from backend.services.retrieval import RetrievalService
from backend.stores.vector import MilvusVectorStore
from backend.vector_db_manager import VectorDatabaseManager
from backend.vector_retriever import VectorRetriever


def make_container(**overrides) -> ServiceContainer:
    """构造只含 fakes 的 ServiceContainer，供门面注入，不触碰 Milvus。"""
    fields = {
        "ingestion": object(),
        "retrieval": object(),
        "generation": object(),
        "collections": object(),
    }
    fields.update(overrides)
    return ServiceContainer(**fields)


def make_manager() -> VectorDatabaseManager:
    manager = VectorDatabaseManager.__new__(VectorDatabaseManager)
    manager.collection_name = "docs"
    manager.vectorstore = None
    manager.milvus_host = "localhost"
    manager.milvus_port = "19530"
    manager.embeddings = object()
    return manager


def test_new_collection_uses_cosine_metric(monkeypatch):
    captured = {}
    store = object()
    monkeypatch.setattr(manager_module.utility, "has_collection", lambda name: False)

    def from_documents(**kwargs):
        captured.update(kwargs)
        return store

    monkeypatch.setattr(manager_module.Milvus, "from_documents", from_documents)
    manager = make_manager()

    manager.add_documents_to_db([Document(page_content="content")])

    assert captured["index_params"]["metric_type"] == "COSINE"
    assert captured["drop_old"] is False
    assert manager.vectorstore is store


def test_manager_passes_metadata_filter_to_milvus():
    class FakeStore:
        def __init__(self):
            self.kwargs = None

        def similarity_search_with_score(self, **kwargs):
            self.kwargs = kwargs
            return [(Document(page_content="matched"), 0.8)]

    manager = make_manager()
    manager.vectorstore = FakeStore()

    results = manager.search(
        "query",
        filter_expression='kb_id == "docs"',
        collection_name="docs",
    )

    assert results[0][1] == 0.8
    assert manager.vectorstore.kwargs["expr"] == 'kb_id == "docs"'


def test_retriever_applies_threshold_without_hiding_filter():
    class FakeManager:
        def __init__(self):
            self.kwargs = None

        def search(self, **kwargs):
            self.kwargs = kwargs
            return [
                (Document(page_content="high"), 0.8),
                (Document(page_content="low"), 0.2),
            ]

    manager = FakeManager()
    container = make_container(
        retrieval=RetrievalService(MilvusVectorStore(manager), similarity_threshold=0.5)
    )
    retriever = VectorRetriever(container)

    results = retriever.search_similar_content(
        "query",
        collection_name="docs",
        filter_expression='kb_id == "docs"',
    )

    assert [(doc.page_content, score) for doc, score in results] == [("high", 0.8)]
    assert manager.kwargs["filter_expression"] == 'kb_id == "docs"'


def test_search_api_passes_metadata_filter(monkeypatch):
    class FakeRetrievalService:
        def __init__(self):
            self.kwargs = None

        def search_sync(self, query, **kwargs):
            self.kwargs = kwargs
            return [SearchHit("matched", 0.8, "docs", {"kb_id": "docs"})]

    retriever = FakeRetrievalService()
    monkeypatch.setattr(
        api_integration,
        "services",
        SimpleNamespace(retrieval=retriever),
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)

    response = app.test_client().post(
        "/api/vector/search",
        json={
            "query": "query",
            "collection_name": "docs",
            "filter_expression": 'kb_id == "docs"',
        },
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "success": True,
        "query": "query",
        "results": [{
            "content": "matched",
            "metadata": {"kb_id": "docs"},
            "score": 0.8,
            "source": None,
            "chunk_id": None,
            "document_id": None,
            "page": None,
        }],
    }
    assert retriever.kwargs == {
        "top_k": 5,
        "namespace": "docs",
        "filter_expression": 'kb_id == "docs"',
    }


def test_query_api_does_not_report_synthetic_confidence(monkeypatch):
    class FakeGenerationService:
        def answer(self, question, **kwargs):
            return Answer(
                answer="answer",
                question_type="通用查询",
                sources=[SearchHit("evidence", 0.8, "docs", {"source": "guide.md"})],
            )

    monkeypatch.setattr(
        api_integration,
        "services",
        SimpleNamespace(generation=FakeGenerationService()),
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)

    response = app.test_client().post(
        "/api/vector/query",
        json={"question": "question", "collection_name": "docs"},
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "success": True,
        "question": "question",
        "answer": "answer",
        "question_type": "通用查询",
        "sources": [{
            "content": "evidence",
            "metadata": {"source": "guide.md"},
            "score": 0.8,
            "source": "guide.md",
            "chunk_id": None,
            "document_id": None,
            "page": None,
        }],
    }


def test_legacy_answer_question_converts_domain_answer_to_answer_result():
    class FakeGenerationService:
        def answer(self, question, **kwargs):
            assert question == "question"
            assert kwargs == {
                "namespace": "docs",
                "top_k": 2,
                "filter_expression": 'kb_id == "docs"',
            }
            return Answer(
                answer="answer",
                question_type="通用查询",
                sources=[SearchHit("evidence", 0.8, "docs", {"source": "guide.md"})],
            )

    retriever = VectorRetriever(make_container(generation=FakeGenerationService()))

    result = retriever.answer_question(
        "question",
        collection_name="docs",
        k=2,
        filter_expression='kb_id == "docs"',
    )

    assert result.answer == "answer"
    assert result.question_type == "通用查询"
    assert result.scores == [0.8]
    assert len(result.source_documents) == 1
    assert result.source_documents[0].page_content == "evidence"
    assert result.source_documents[0].metadata == {"source": "guide.md"}


# --- 兼容门面不得成为第二组合根 -------------------------------------------

def test_facade_shares_container_services_without_own_policy():
    """注入 container 后门面不重新组装服务，也不再自带阈值/上限。"""
    retrieval, generation = object(), object()
    container = make_container(retrieval=retrieval, generation=generation)

    facade = VectorRetriever(container)

    assert facade.retrieval_service is retrieval
    assert facade.generation_service is generation
    assert not hasattr(facade, "similarity_threshold")
    assert not hasattr(facade, "max_results")


def test_facade_defaults_to_composition_root(monkeypatch):
    """不传 services 时由 create_services() 装配，而不是就地 new 一套。"""
    container = make_container()
    monkeypatch.setattr(facade_module, "create_services", lambda: container)

    facade = VectorRetriever()

    assert facade.services is container
    assert facade.retrieval_service is container.retrieval


def test_facade_preserves_abstain_policy_from_container():
    """ABSTAIN_MIN_SCORE 经由 container 生效：旧入口不再无条件生成。"""
    class StubStore:
        def search(self, query, *, namespace, top_k, filter_expression=None):
            return [SearchHit("weak evidence", 0.3, namespace, {})]

    class NeverCalledGenerator:
        def generate(self, question, context):
            raise AssertionError("低分拒答时不应调用生成模型")

    retrieval = RetrievalService(StubStore(), similarity_threshold=0.0)
    generation = GenerationService(
        retrieval, NeverCalledGenerator(), abstain_min_score=0.9
    )
    facade = VectorRetriever(make_container(generation=generation))

    result = facade.answer_question("question", collection_name="docs")

    assert result.answer == ABSTAIN_ANSWER
    assert result.scores == []
    assert result.source_documents == []
