"""Embedding provider 选择与失败语义测试（拆分后直接测 build_embeddings）。"""

import pytest

from backend.adapters import embeddings as embeddings_module
from backend.adapters.embeddings import build_embeddings
from backend.config import MilvusSettings


def _settings(provider, **overrides):
    return MilvusSettings(embedding_provider=provider, **overrides)


def test_default_provider_is_ollama(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    settings = MilvusSettings.from_env()

    assert settings.embedding_provider == "ollama"
    assert settings.ollama_model == "qwen3-embedding:0.6b"


def test_ollama_provider_uses_local_adapter(monkeypatch):
    created = {}

    class FakeOllama:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def embed_query(self, text):
            return [0.1] * 1024

    monkeypatch.setattr(embeddings_module, "OllamaEmbeddings", FakeOllama)

    embeddings = build_embeddings(_settings("ollama"))

    assert isinstance(embeddings, FakeOllama)
    assert created["model"] == "qwen3-embedding:0.6b"
    assert created["base_url"] == "http://127.0.0.1:11434"


def test_ollama_failure_is_explicit(monkeypatch):
    class BrokenOllama:
        def __init__(self, **kwargs):
            pass

        def embed_query(self, text):
            raise ConnectionError("ollama unreachable")

    monkeypatch.setattr(embeddings_module, "OllamaEmbeddings", BrokenOllama)

    with pytest.raises(RuntimeError, match="ollama Embedding 不可用"):
        build_embeddings(_settings("ollama"))


def test_dashscope_requires_api_key():
    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        build_embeddings(_settings("dashscope"))


def test_dashscope_provider_uses_dashscope_adapter(monkeypatch):
    created = {}

    class FakeDashScope:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def embed_query(self, text):
            return [0.2] * 1536

    monkeypatch.setattr(embeddings_module, "DashScopeEmbeddings", FakeDashScope)

    embeddings = build_embeddings(_settings("dashscope", dashscope_api_key="secret"))

    assert isinstance(embeddings, FakeDashScope)
    assert created["model"] == "text-embedding-v1"
    assert created["dashscope_api_key"] == "secret"


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="不支持的 EMBEDDING_PROVIDER"):
        build_embeddings(_settings("huggingface"))
