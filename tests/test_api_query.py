"""/query 的 HTTP 契约：成功响应与失败显式化。"""

from types import SimpleNamespace

import pytest
from flask import Flask

from backend import api_integration
from backend.domain.errors import GenerationError, KnowledgeError, RetrievalError
from backend.domain.models import Answer, SearchHit


class FakeGeneration:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def answer(self, question, *, namespace, top_k=5, filter_expression=None, **kwargs):
        self.calls.append({
            "question": question,
            "namespace": namespace,
            "top_k": top_k,
            "filter_expression": filter_expression,
        })
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def ctx(monkeypatch):
    generation = FakeGeneration()
    monkeypatch.setattr(
        api_integration, "services", SimpleNamespace(generation=generation)
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)
    return app.test_client(), generation


def _payload(**overrides):
    data = {"question": "what is this?", "collection_name": "agent_rag"}
    data.update(overrides)
    return data


def test_query_success_returns_answer_and_serialized_sources(ctx):
    client, generation = ctx
    hit = SearchHit(
        "evidence", 0.9, "agent_rag", {"source": "guide.md"},
        source="guide.md", chunk_id="c-1", document_id="d-1",
    )
    generation.result = Answer("the answer", "通用查询", [hit])

    response = client.post("/api/vector/query", json=_payload(k=3))

    assert response.status_code == 200
    assert response.get_json() == {
        "success": True,
        "question": "what is this?",
        "answer": "the answer",
        "question_type": "通用查询",
        "sources": [{
            "content": "evidence",
            "metadata": {"source": "guide.md"},
            "score": 0.9,
            "source": "guide.md",
            "chunk_id": "c-1",
            "document_id": "d-1",
            "page": None,
        }],
    }
    assert generation.calls == [{
        "question": "what is this?",
        "namespace": "agent_rag",
        "top_k": 3,
        "filter_expression": None,
    }]


@pytest.mark.parametrize("error", [
    RetrievalError(cause=RuntimeError("secret-milvus")),
    GenerationError(cause=RuntimeError("secret-llm")),
])
def test_query_domain_failures_return_coded_error_without_leaking(ctx, error):
    client, generation = ctx
    generation.error = error

    response = client.post("/api/vector/query", json=_payload())

    assert response.status_code == 500
    body = response.get_json()
    assert body["success"] is False
    assert body["error"] == error.code
    assert body["message"] == error.public_message
    # 错误响应里不能出现答案字段，调用方只看 success 也不会误判。
    assert "answer" not in body and "sources" not in body
    assert "secret-" not in str(body)


def test_query_unexpected_error_is_normalized(ctx):
    client, generation = ctx
    generation.error = RuntimeError("secret-traceback-detail")

    response = client.post("/api/vector/query", json=_payload())

    assert response.status_code == 500
    assert response.get_json() == {
        "success": False,
        "error": KnowledgeError.code,
        "message": KnowledgeError.public_message,
    }
    assert "secret-traceback-detail" not in str(response.get_json())


def test_query_error_is_never_a_success_answer(ctx):
    """回归 P1-2：错误不得伪装成 HTTP 200 + success: true 的答案。"""
    client, generation = ctx
    generation.error = GenerationError()

    response = client.post("/api/vector/query", json=_payload())

    assert response.status_code != 200
    assert response.get_json()["success"] is False


@pytest.mark.parametrize("payload", [
    {},
    {"question": "q"},
    {"collection_name": "agent_rag"},
    ["not", "an", "object"],
])
def test_query_rejects_invalid_payloads(ctx, payload):
    client, generation = ctx

    response = client.post("/api/vector/query", json=payload)

    assert response.status_code == 400
    assert response.get_json() == {
        "success": False,
        "message": "请提供 question 和 collection_name 参数",
    }
    assert generation.calls == []


def test_query_rejects_non_json_body(ctx):
    client, generation = ctx

    response = client.post(
        "/api/vector/query", data="not json", content_type="text/plain"
    )

    assert response.status_code == 400
    assert response.get_json()["success"] is False
    assert generation.calls == []


def test_query_requires_initialized_services(monkeypatch):
    monkeypatch.setattr(api_integration, "services", None)
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)

    response = app.test_client().post("/api/vector/query", json=_payload())

    assert response.status_code == 400
    assert response.get_json() == {"success": False, "message": "向量系统未初始化"}
