"""方案 A 拆分后的架构回归：配置集中、两链独立、文档链不依赖 Milvus。"""

import subprocess
import sys
from pathlib import Path

from backend import composition
from backend.adapters import milvus as milvus_module
from backend.adapters.documents import LangChainDocumentProcessor
from backend.adapters.milvus import MilvusGateway
from backend.config import MilvusSettings


def test_settings_from_env_centralizes_all_configuration(monkeypatch):
    monkeypatch.setenv("MILVUS_DB_PATH", "  ./env.db  ")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "OLLAMA")

    settings = MilvusSettings.from_env(
        milvus_host="10.0.0.2",
        milvus_port=19531,
        collection_name="docs",
        chunk_size=80,
    )

    assert settings.milvus_host == "10.0.0.2"
    assert settings.milvus_port == "19531"
    assert settings.milvus_uri == "./env.db"
    assert settings.embedding_provider == "ollama"
    assert settings.collection_name == "docs"
    assert settings.chunk_size == 80
    assert settings.chunk_overlap == 50


def test_gateway_construction_does_not_require_network_when_injected(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("构造不应触发 Embedding 验证或连接")

    monkeypatch.setattr(milvus_module, "build_embeddings", forbidden)
    monkeypatch.setattr(MilvusGateway, "connect", forbidden)

    gateway = MilvusGateway(
        MilvusSettings(collection_name="docs"),
        embeddings=object(),
        connect=False,
    )

    assert gateway.embeddings is not None
    assert gateway.connection_args == {"host": "127.0.0.1", "port": "19530"}


def test_document_chain_works_without_vector_chain(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("独立文档链测试", encoding="utf-8")

    processor = LangChainDocumentProcessor(chunk_size=50, chunk_overlap=5)
    chunks = processor.load_and_split(str(path))

    assert len(chunks) == 1
    assert chunks[0].content == "独立文档链测试"
    assert not hasattr(processor, "gateway")


def test_composition_builds_two_independent_chains(monkeypatch):
    gateway = object()
    captured = {}

    def fake_gateway(settings):
        captured["settings"] = settings
        return gateway

    monkeypatch.setattr(composition, "MilvusGateway", fake_gateway)

    container = composition.create_services()

    assert captured["settings"].chunk_size == container.ingestion.processor.splitter._chunk_size
    assert container.retrieval.store.gateway is gateway
    assert not hasattr(container.ingestion.processor, "gateway")


def test_document_module_import_does_not_load_milvus_sdk():
    project_root = Path(__file__).resolve().parents[1]
    code = """
import builtins
import sys

blocked = {"pymilvus", "langchain_milvus", "openai"}
original_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise AssertionError(f"forbidden dependency in document chain: {name}")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from backend.adapters import documents
assert callable(documents.load_document)
assert "pymilvus" not in sys.modules
assert "backend.adapters.milvus" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
