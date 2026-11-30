"""Embedding provider 选择与失败语义测试。"""

import pytest

from backend import vector_db_manager as module
from backend.vector_db_manager import VectorDatabaseManager


def _manager(provider, **overrides):
    manager = VectorDatabaseManager.__new__(VectorDatabaseManager)
    manager.embedding_provider = provider
    manager.ollama_model = "qwen3-embedding:0.6b"
    manager.ollama_base_url = "http://127.0.0.1:11434"
    manager.embedding_model = "text-embedding-v1"
    manager.dashscope_api_key = "secret"
    manager.__dict__.update(overrides)
    return manager


def test_default_provider_is_ollama(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.setattr(
        VectorDatabaseManager, "_init_embeddings", lambda self: setattr(self, "embeddings", object())
    )
    monkeypatch.setattr(VectorDatabaseManager, "_connect_to_milvus", lambda self: None)
    manager = VectorDatabaseManager()
    assert manager.embedding_provider == "ollama"
    assert manager.ollama_model == "qwen3-embedding:0.6b"


def test_ollama_provider_uses_local_adapter(monkeypatch):
    created = {}

    class FakeOllama:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def embed_query(self, text):
            return [0.1] * 1024

    monkeypatch.setattr(module, "OllamaEmbeddings", FakeOllama)
    manager = _manager("ollama")
    manager._init_embeddings()
    assert isinstance(manager.embeddings, FakeOllama)
    assert created["model"] == "qwen3-embedding:0.6b"
    assert created["base_url"] == "http://127.0.0.1:11434"


def test_ollama_failure_is_explicit(monkeypatch):
    class BrokenOllama:
        def __init__(self, **kwargs):
            pass

        def embed_query(self, text):
            raise ConnectionError("ollama unreachable")

    monkeypatch.setattr(module, "OllamaEmbeddings", BrokenOllama)
    manager = _manager("ollama")
    with pytest.raises(RuntimeError, match="ollama Embedding 不可用"):
        manager._init_embeddings()


def test_dashscope_requires_api_key(monkeypatch):
    manager = _manager("dashscope")
    manager.dashscope_api_key = ""
    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        manager._init_embeddings()


def test_dashscope_provider_uses_dashscope_adapter(monkeypatch):
    created = {}

    class FakeDashScope:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def embed_query(self, text):
            return [0.2] * 1536

    monkeypatch.setattr(module, "DashScopeEmbeddings", FakeDashScope)
    manager = _manager("dashscope")
    manager._init_embeddings()
    assert isinstance(manager.embeddings, FakeDashScope)
    assert created["model"] == "text-embedding-v1"
    assert created["dashscope_api_key"] == "secret"


def test_unknown_provider_is_rejected():
    manager = _manager("huggingface")
    with pytest.raises(ValueError, match="不支持的 EMBEDDING_PROVIDER"):
        manager._init_embeddings()
