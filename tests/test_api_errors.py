"""HTTP 错误响应契约：所有端点不回显内部异常细节。"""

from io import BytesIO
from types import SimpleNamespace

import pytest
from flask import Flask

from backend import api_integration, vector_db_manager as manager_module
from backend.domain.errors import IngestionError, KnowledgeError, RetrievalError
from backend.domain.models import Chunk
from backend.services.ingestion import IngestionService
from backend.vector_db_manager import VectorDatabaseManager

SECRET = "milvus://127.0.0.1:19530 / E:/private/secret.db"


class FakeServices:
    """同一实例充当四个服务，按方法名注入要抛出的异常。"""

    def __init__(self, errors=None):
        self.errors = errors or {}
        self.calls = []

    def _check(self, name):
        self.calls.append(name)
        if name in self.errors:
            raise self.errors[name]

    def ingest_file(self, *args, **kwargs):
        self._check("ingest_file")
        return 1

    def info(self, *args, **kwargs):
        self._check("info")
        return {"collection_name": "docs", "document_count": 1}

    def clear(self, *args, **kwargs):
        self._check("clear")
        return True

    def search_sync(self, *args, **kwargs):
        self._check("search_sync")
        return []

    def answer(self, *args, **kwargs):
        self._check("answer")
        return SimpleNamespace(answer="ok", question_type="factual", sources=[])


@pytest.fixture
def make_client(monkeypatch):
    def build(errors=None):
        fake = FakeServices(errors)
        monkeypatch.setattr(
            api_integration,
            "services",
            SimpleNamespace(
                ingestion=fake,
                retrieval=fake,
                generation=fake,
                collections=fake,
            ),
        )
        app = Flask(__name__)
        app.register_blueprint(api_integration.vector_bp)
        return app.test_client(), fake

    return build


JSON_FAILURES = [
    (
        "answer",
        lambda c: c.post(
            "/api/vector/query",
            json={"question": "q", "collection_name": "docs"},
        ),
    ),
    (
        "search_sync",
        lambda c: c.post(
            "/api/vector/search",
            json={"query": "q", "collection_name": "docs"},
        ),
    ),
    ("info", lambda c: c.get("/api/vector/collection_info?collection_name=docs")),
    (
        "clear",
        lambda c: c.post(
            "/api/vector/clear_collection", json={"collection_name": "docs"}
        ),
    ),
    (
        "ingest_file",
        lambda c: c.post(
            "/api/vector/upload_file",
            data={"file": (BytesIO(b"content"), "notes.txt")},
            content_type="multipart/form-data",
        ),
    ),
]


@pytest.mark.parametrize("method,invoke", JSON_FAILURES)
def test_unexpected_error_is_normalized_on_every_endpoint(make_client, method, invoke):
    client, _ = make_client({method: RuntimeError(SECRET)})

    response = invoke(client)

    assert response.status_code == 500
    assert response.get_json() == {
        "success": False,
        "error": KnowledgeError.code,
        "message": KnowledgeError.public_message,
    }
    assert SECRET not in response.get_data(as_text=True)


@pytest.mark.parametrize("error_class", [RetrievalError, IngestionError])
def test_domain_error_keeps_its_code_without_leaking_cause(make_client, error_class):
    client, _ = make_client({"search_sync": error_class(cause=RuntimeError(SECRET))})

    response = client.post(
        "/api/vector/search", json={"query": "q", "collection_name": "docs"}
    )

    assert response.status_code == 500
    assert response.get_json() == {
        "success": False,
        "error": error_class.code,
        "message": error_class.public_message,
    }
    assert SECRET not in response.get_data(as_text=True)


@pytest.mark.parametrize("path", ["/api/vector/search", "/api/vector/clear_collection"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"data": "not json", "content_type": "text/plain"},
        {"json": ["not", "an", "object"]},
        {"json": {}},
    ],
)
def test_invalid_request_body_returns_400_json(make_client, path, kwargs):
    client, fake = make_client()

    response = client.post(path, **kwargs)

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json()["success"] is False
    assert fake.calls == []


def test_upload_write_failure_returns_ingestion_failed(monkeypatch):
    """真实入库链路：store.add 抛原始异常时，HTTP 层应返回 ingestion_failed。

    与 test_unexpected_error_is_normalized_on_every_endpoint 的区别：后者把异常
    注入在 ingest_file 本身（模拟服务层未预期异常），这里走真实 IngestionService
    + 失败的 VectorStore，覆盖 Embedding / Milvus 写入失败的归类路径。
    """

    class FakeProcessor:
        def load_and_split(self, file_path, *, source_name=None):
            return [Chunk("content")]

    class FailingStore:
        def add(self, chunks, *, namespace):
            raise RuntimeError(SECRET)

    monkeypatch.setattr(
        api_integration,
        "services",
        SimpleNamespace(
            ingestion=IngestionService(FakeProcessor(), FailingStore()),
            collections=FakeServices(),
        ),
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)

    response = app.test_client().post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"content"), "notes.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 500
    assert response.get_json() == {
        "success": False,
        "error": IngestionError.code,
        "message": IngestionError.public_message,
    }
    assert SECRET not in response.get_data(as_text=True)


def test_collection_stats_error_uses_safe_message(monkeypatch):
    manager = VectorDatabaseManager.__new__(VectorDatabaseManager)
    manager.collection_name = "docs"
    manager.vectorstore = None
    manager.milvus_host = "127.0.0.1"
    manager.milvus_port = "19530"

    def broken_has_collection(_name):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(manager_module.utility, "has_collection", broken_has_collection)

    info = manager.get_database_info("docs")

    assert info["error"] == manager_module.COLLECTION_STATS_ERROR
    assert SECRET not in str(info)
