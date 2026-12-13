"""API 密钥认证测试：默认关闭放行，配置后拦截写操作。"""

from io import BytesIO
from types import SimpleNamespace

import pytest
from flask import Flask

from backend import api_integration


@pytest.fixture
def client(monkeypatch):
    """构造一个带假 services 的 Flask 测试客户端。"""
    monkeypatch.setattr(
        api_integration,
        "services",
        SimpleNamespace(
            metadata=SimpleNamespace(
                create_task=lambda *, namespace, file_name: SimpleNamespace(id="t1", status="pending"),
                get_task=lambda task_id: SimpleNamespace(
                    id=task_id, status="completed", chunk_count=5, namespace="ns", error=None
                ),
                list_documents=lambda *, namespace: [],
                mark_document_deleted=lambda doc_id: True,
            ),
            collections=SimpleNamespace(info=lambda namespace: {}),
        ),
    )
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)
    return app.test_client()


def test_upload_passes_when_api_key_not_set(client, monkeypatch):
    """未配置 API_KEY：装饰器放行，保持本地开发体验。"""
    monkeypatch.delenv("API_KEY", raising=False)

    response = client.post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"data"), "notes.txt"), "collection_name": "ns"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.get_json()["success"] is True


def test_upload_rejects_when_api_key_missing(client, monkeypatch):
    """配置了 API_KEY 但请求未带 X-API-Key：返回 401。"""
    monkeypatch.setenv("API_KEY", "secret-123")

    response = client.post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"data"), "notes.txt"), "collection_name": "ns"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 401
    assert "unauthorized" in response.get_json()["message"]


def test_upload_rejects_when_api_key_wrong(client, monkeypatch):
    """配置了 API_KEY 但请求头值不匹配：返回 401。"""
    monkeypatch.setenv("API_KEY", "secret-123")

    response = client.post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"data"), "notes.txt"), "collection_name": "ns"},
        content_type="multipart/form-data",
        headers={"X-API-Key": "wrong-key"},
    )

    assert response.status_code == 401


def test_upload_passes_when_api_key_correct(client, monkeypatch):
    """配置了 API_KEY 且请求头值匹配：放行。"""
    monkeypatch.setenv("API_KEY", "secret-123")

    response = client.post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"data"), "notes.txt"), "collection_name": "ns"},
        content_type="multipart/form-data",
        headers={"X-API-Key": "secret-123"},
    )

    assert response.status_code == 200


def test_clear_collection_requires_api_key(client, monkeypatch):
    """clear_collection 同样受保护。"""
    monkeypatch.setenv("API_KEY", "secret-123")

    response = client.post(
        "/api/vector/clear_collection",
        json={"collection_name": "ns"},
    )

    assert response.status_code == 401


def test_read_endpoints_do_not_require_api_key(client, monkeypatch):
    """读操作（task 查询、documents 列表）不受保护。"""
    monkeypatch.setenv("API_KEY", "secret-123")

    task_response = client.get("/api/vector/task/t1")
    assert task_response.status_code == 200

    list_response = client.get("/api/vector/documents?collection_name=ns")
    assert list_response.status_code == 200
