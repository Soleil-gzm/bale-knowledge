from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask import Flask

from backend import api_integration


class FakeMetadata:
    """测试替身：记录 create_task 调用，返回假任务。"""

    def __init__(self):
        self.created_tasks = []

    def create_task(self, *, namespace, file_name):
        task = SimpleNamespace(id="task-test-001", status="pending")
        self.created_tasks.append((namespace, file_name))
        return task


@pytest.fixture
def client_and_services(monkeypatch):
    container = SimpleNamespace(metadata=FakeMetadata())
    monkeypatch.setattr(api_integration, "services", container)
    app = Flask(__name__)
    app.register_blueprint(api_integration.vector_bp)
    return app.test_client(), container


@pytest.mark.parametrize(
    "filename", ["notes.txt", "readme.md", "report.pdf", "spec.docx", "matrix.xlsx"]
)
def test_upload_creates_async_task(client_and_services, filename):
    """异步上传：立即返回 task_id，不再等待入库。"""
    client, container = client_and_services

    response = client.post(
        "/api/vector/upload_file",
        data={
            "collection_name": "docs",
            "file": (BytesIO(b"document content"), filename),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True
    assert body["task_id"] == "task-test-001"
    assert body["status"] == "pending"
    assert "文件已接收" in body["message"]
    assert len(container.metadata.created_tasks) == 1
    namespace, temp_path = container.metadata.created_tasks[0]
    assert namespace == "docs"
    assert Path(temp_path).name.endswith(Path(filename).name)


def test_upload_rejects_unsupported_extension(client_and_services):
    client, container = client_and_services

    response = client.post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"print('unsafe')"), "script.py")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert container.metadata.created_tasks == []


@pytest.mark.parametrize("filename", ["legacy.doc", "legacy.xls"])
def test_upload_rejects_legacy_binary_office_formats(client_and_services, filename):
    client, container = client_and_services

    response = client.post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"\xd0\xcf\x11\xe0"), filename)},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert filename[-3:] + "x" in response.get_json()["message"]
    assert container.metadata.created_tasks == []


def test_upload_rejects_oversized_request(client_and_services, monkeypatch):
    client, container = client_and_services
    monkeypatch.setattr(api_integration, "MAX_UPLOAD_BYTES", 8)

    response = client.post(
        "/api/vector/upload_file",
        data={"file": (BytesIO(b"too large"), "notes.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 413
    assert container.metadata.created_tasks == []


def test_arbitrary_server_path_upload_is_not_available(client_and_services):
    client, container = client_and_services

    response = client.post(
        "/api/vector/upload_document",
        json={"file_path": "/etc/passwd", "collection_name": "docs"},
    )

    assert response.status_code == 404
    assert container.metadata.created_tasks == []
