"""P2 健壮性修复：结果上限、参数校验、问题分类、入库失败、阈值配置、拒答提示。"""

import os
from types import SimpleNamespace

import pytest
from flask import Flask
from langchain_core.documents import Document

from backend import api_integration
from backend import composition
from backend.adapters.openai_generator import OpenAICompatibleGenerator
from backend.domain.errors import IngestionError, KnowledgeError
from backend.domain.models import Chunk, SearchHit
from backend.services.generation import GenerationService
from backend.services.retrieval import (
    DEFAULT_MAX_RESULTS,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    MIN_TOP_K,
    RetrievalService,
    validate_top_k,
)
from backend.vector_db_manager import VectorDatabaseManager
from backend.vector_retriever import QuestionClassifier


class FakeStore:
    def __init__(self, hits=()):
        self.hits = list(hits)

    def add(self, chunks, *, namespace):
        return None

    def search(self, query, *, namespace, top_k, filter_expression=None):
        return self.hits[:top_k]

    def info(self, namespace):
        return {}

    def clear(self, namespace):
        return True


# --- P2-3: max_results 真正生效 -------------------------------------------

def test_max_results_truncates_hits_after_threshold():
    hits = [SearchHit(f"c{i}", 0.9 - i * 0.01, "docs", chunk_id=f"c{i}") for i in range(8)]
    service = RetrievalService(FakeStore(hits), similarity_threshold=0.0, max_results=3)

    result = service.search_sync("q", namespace="docs", top_k=8)

    assert [h.chunk_id for h in result] == ["c0", "c1", "c2"]


def test_max_results_does_not_reorder_or_expand():
    hits = [SearchHit("a", 0.9, "docs", chunk_id="a")]
    service = RetrievalService(FakeStore(hits), max_results=DEFAULT_MAX_RESULTS)

    assert service.search_sync("q", namespace="docs") == hits


# --- 默认值常量唯一 & max_results 口径（漂移收尾） -------------------------

def test_top_k_defaults_share_single_constant():
    import inspect

    from backend.domain.retriever import Retriever
    from backend.domain.testing import FakeRetriever

    signatures = (
        inspect.signature(RetrievalService.search_sync),
        inspect.signature(RetrievalService.search),
        inspect.signature(GenerationService.answer),
        inspect.signature(Retriever.search),
        inspect.signature(FakeRetriever.search_sync),
        inspect.signature(FakeRetriever.search),
    )
    for signature in signatures:
        assert signature.parameters["top_k"].default == DEFAULT_TOP_K

    # 默认不额外截断：候选数已由 MAX_TOP_K 约束，这是显式口径而非遗漏。
    assert DEFAULT_MAX_RESULTS == MAX_TOP_K


def test_no_hardcoded_top_k_defaults_in_production():
    from pathlib import Path

    backend_root = Path(__file__).resolve().parents[1] / "backend"
    modules = (
        "services/retrieval.py",
        "services/generation.py",
        "domain/retriever.py",
        "domain/testing.py",
        "mcp_server.py",
    )
    for relative in modules:
        source = (backend_root / relative).read_text(encoding="utf-8")
        assert "top_k: int = 5" not in source, relative


# --- P2-2: top_k 边界校验 --------------------------------------------------

@pytest.mark.parametrize("value", [MIN_TOP_K, 5, MAX_TOP_K])
def test_validate_top_k_accepts_bounds(value):
    assert validate_top_k(value) == value


@pytest.mark.parametrize("value", [0, -1, MAX_TOP_K + 1, True, False, 1.5, "5", None])
def test_validate_top_k_rejects_invalid(value):
    with pytest.raises(ValueError):
        validate_top_k(value)


@pytest.mark.parametrize("bad_k", [0, -1, MAX_TOP_K + 1, "many", True])
@pytest.mark.parametrize("path", ["/api/vector/query", "/api/vector/search"])
def test_http_rejects_invalid_k(bad_k, path, monkeypatch):
    class Never:
        def answer(self, *a, **k):
            raise AssertionError("不应进入生成")

        def search_sync(self, *a, **k):
            raise AssertionError("不应进入检索")

    monkeypatch.setattr(
        api_integration,
        "services",
        SimpleNamespace(generation=Never(), retrieval=Never()),
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)
    payload = {"question": "q", "query": "q", "collection_name": "docs", "k": bad_k}

    response = app.test_client().post(path, json=payload)

    assert response.status_code == 400
    assert response.get_json()["success"] is False


def test_http_accepts_k_at_upper_bound(monkeypatch):
    class FakeGeneration:
        def answer(self, question, *, namespace, top_k=5, filter_expression=None, **kwargs):
            assert top_k == MAX_TOP_K
            from backend.domain.models import Answer
            return Answer("ok", "通用查询", [])

    monkeypatch.setattr(
        api_integration, "services", SimpleNamespace(generation=FakeGeneration())
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)

    response = app.test_client().post(
        "/api/vector/query",
        json={"question": "q", "collection_name": "docs", "k": MAX_TOP_K},
    )

    assert response.status_code == 200


# --- P2-4: 问题分类不再是占位 stub -----------------------------------------

@pytest.mark.parametrize("question, expected", [
    ("错误码 ERR_OOM 怎么处理", "精确编号查询"),
    ("A 和 B 有什么区别", "对比查询"),
    ("如何配置向量数据库", "操作流程查询"),
    ("score 表示什么", "事实定义查询"),
    ("随便问一句", "通用查询"),
    ("", "通用查询"),
])
def test_classify_question_is_heuristic(question, expected):
    assert GenerationService.classify_question(question) == expected


def test_legacy_question_classifier_delegates_to_new_logic():
    assert QuestionClassifier.classify_question("两者的差异是什么") == "对比查询"


def test_classification_does_not_change_retrieval_behavior():
    """分类只是标签：不同问句走同一条检索路径，参数不变。"""
    class RecordingStore(FakeStore):
        def __init__(self):
            super().__init__([SearchHit("c", 0.9, "docs", chunk_id="c")])
            self.calls = []

        def search(self, query, *, namespace, top_k, filter_expression=None):
            self.calls.append((query, namespace, top_k))
            return self.hits

    class RecordingGenerator:
        def generate(self, question, context):
            return "answer"

    store = RecordingStore()
    service = GenerationService(RetrievalService(store), RecordingGenerator())

    for question in ("错误码 500 是什么", "随便问一句"):
        service.answer(question, namespace="docs", top_k=4)

    assert [call[2] for call in store.calls] == [4, 4]


# --- P2-6: 入库失败显式化 --------------------------------------------------

def _bare_manager() -> VectorDatabaseManager:
    manager = VectorDatabaseManager.__new__(VectorDatabaseManager)
    manager.collection_name = "docs"
    manager.vectorstore = None
    manager.milvus_host = "localhost"
    manager.milvus_port = "19530"
    manager.embeddings = object()
    return manager


def test_load_document_raises_ingestion_error(monkeypatch, tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("content", encoding="utf-8")

    def boom(*args, **kwargs):
        raise RuntimeError("loader exploded")

    monkeypatch.setattr("backend.vector_db_manager.TextLoader", boom)
    manager = _bare_manager()

    with pytest.raises(IngestionError) as exc_info:
        manager.load_document(str(path))

    assert exc_info.value.code == "ingestion_failed"
    assert isinstance(exc_info.value.cause, RuntimeError)
    assert "loader exploded" not in str(exc_info.value)


def test_split_documents_raises_instead_of_returning_original(monkeypatch):
    manager = _bare_manager()

    class BrokenSplitter:
        def split_documents(self, documents):
            raise RuntimeError("split failed")

    manager.text_splitter = BrokenSplitter()
    original = [Document(page_content="a very long document")]

    with pytest.raises(IngestionError):
        manager.split_documents(original)


def test_get_embedding_raises_instead_of_returning_empty(monkeypatch):
    manager = _bare_manager()

    class BrokenEmbeddings:
        def embed_documents(self, texts):
            raise RuntimeError("ollama down")

    manager.embeddings = BrokenEmbeddings()

    with pytest.raises(IngestionError):
        manager.get_embedding(["text"])


def test_upload_maps_ingestion_error_to_coded_response(monkeypatch):
    class FailingIngestion:
        def ingest_file(self, file_path, *, namespace, source_name=None):
            raise IngestionError(cause=RuntimeError("secret-detail"))

    monkeypatch.setattr(
        api_integration,
        "services",
        SimpleNamespace(ingestion=FailingIngestion(), collections=SimpleNamespace()),
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)

    response = app.test_client().post(
        "/api/vector/upload_file",
        data={"file": (__import__("io").BytesIO(b"data"), "notes.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 500
    body = response.get_json()
    assert body["success"] is False
    assert body["error"] == "ingestion_failed"
    assert "secret-detail" not in str(body)


# --- P2-7: 阈值可配 -------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    (None, DEFAULT_SIMILARITY_THRESHOLD),
    ("", DEFAULT_SIMILARITY_THRESHOLD),
    ("0.7", 0.7),
    ("0", 0.0),
    ("1", 1.0),
    ("not-a-number", DEFAULT_SIMILARITY_THRESHOLD),
    ("1.5", DEFAULT_SIMILARITY_THRESHOLD),
    ("-0.1", DEFAULT_SIMILARITY_THRESHOLD),
])
def test_similarity_threshold_from_env(raw, expected, monkeypatch):
    if raw is None:
        monkeypatch.delenv("SIMILARITY_THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("SIMILARITY_THRESHOLD", raw)

    assert composition.similarity_threshold_from_env() == expected


def test_composition_passes_env_threshold_to_retrieval(monkeypatch):
    captured = {}

    monkeypatch.setattr(composition, "VectorDatabaseManager", lambda **kw: object())
    monkeypatch.setattr(composition, "LegacyDocumentProcessor", lambda m: object())
    monkeypatch.setattr(composition, "MilvusVectorStore", lambda m: object())

    def fake_retrieval(store, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(composition, "RetrievalService", fake_retrieval)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.65")

    composition.create_services()

    assert captured["similarity_threshold"] == 0.65
    assert captured["max_results"] == DEFAULT_MAX_RESULTS


# --- P2-9: 严格拒答提示词 --------------------------------------------------

def test_system_prompt_grounds_answers_and_refuses_without_evidence(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "secret")

    OpenAICompatibleGenerator().generate("question", "evidence")

    system_prompt = captured["messages"][0]["content"]
    assert "只能依据" in system_prompt
    assert "不要使用通用知识" in system_prompt
    assert "无法回答" in system_prompt
    # user prompt 契约保持不变
    assert captured["messages"][1]["content"] == "问题：question\n\n【参考资料】：\nevidence"
