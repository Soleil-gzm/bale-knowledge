from types import SimpleNamespace

import pytest
from flask import Flask
from langchain_core.documents import Document

from backend import api_integration
from backend.adapters import milvus as milvus_module
from backend.adapters.milvus import MilvusGateway
from backend.config import MilvusSettings


def make_gateway() -> MilvusGateway:
    settings = MilvusSettings(
        collection_name="current",
        milvus_host="localhost",
        milvus_port="19530",
    )
    return MilvusGateway(settings, embeddings=object(), connect=False)


def test_schema_failure_never_drops_collection(monkeypatch):
    dropped = []
    monkeypatch.setattr(milvus_module.utility, "has_collection", lambda name: True)
    monkeypatch.setattr(milvus_module.utility, "drop_collection", dropped.append)

    class FailingStore:
        def add_documents(self, documents):
            raise RuntimeError("inconsistent with defined schema")

    gateway = make_gateway()
    gateway.set_store("current", FailingStore())

    with pytest.raises(RuntimeError, match="inconsistent with defined schema"):
        gateway.add_documents([Document(page_content="content")])

    assert dropped == []


def test_clear_only_drops_cached_store_of_target_collection(monkeypatch):
    existing = {"current", "other"}
    dropped = []
    monkeypatch.setattr(milvus_module.utility, "has_collection", lambda name: name in existing)
    monkeypatch.setattr(milvus_module.utility, "drop_collection", dropped.append)

    gateway = make_gateway()
    current_store = object()
    gateway.set_store("current", current_store)

    assert gateway.clear("other") is True
    assert gateway.cached_store("current") is current_store
    assert gateway.clear("current") is True
    assert gateway.cached_store("current") is None
    assert gateway.clear("missing") is False
    assert dropped == ["other", "current"]


def make_collection_client(monkeypatch):
    class FakeCollections:
        def __init__(self):
            self.calls = []

        def info(self, namespace):
            self.calls.append(("info", namespace))
            return {"collection_name": namespace, "document_count": 1}

        def clear(self, namespace):
            self.calls.append(("clear", namespace))
            return namespace != "missing"

    collections = FakeCollections()
    monkeypatch.setattr(
        api_integration,
        "services",
        SimpleNamespace(collections=collections),
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)
    return app.test_client(), collections


def test_clear_collection_api_passes_collection_name(monkeypatch):
    client, collections = make_collection_client(monkeypatch)

    response = client.post("/api/vector/clear_collection", json={"collection_name": "docs"})
    assert response.status_code == 200
    assert response.get_json() == {"success": True, "message": "集合 'docs' 已删除（下次上传会重建）"}

    response = client.post("/api/vector/clear_collection", json={"collection_name": "missing"})
    assert response.status_code == 404
    assert response.get_json() == {"success": False, "message": "集合 'missing' 不存在"}
    assert collections.calls == [("clear", "docs"), ("clear", "missing")]


def test_collection_info_api_uses_collection_service(monkeypatch):
    client, collections = make_collection_client(monkeypatch)

    response = client.get("/api/vector/collection_info?collection_name=docs")

    assert response.status_code == 200
    assert response.get_json() == {
        "success": True,
        "database_info": {"collection_name": "docs", "document_count": 1},
    }
    assert collections.calls == [("info", "docs")]
