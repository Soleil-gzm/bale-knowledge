"""MILVUS_DB_PATH 连接方式的配置测试（milvus-lite 本地库，无需服务端）。"""

from backend.adapters import milvus as milvus_module
from backend.adapters.milvus import MilvusGateway
from backend.config import MilvusSettings


def _gateway(settings):
    """注入 fake embeddings 并跳过连接，只验证配置与连接参数。"""
    return MilvusGateway(settings, embeddings=object(), connect=False)


def test_uri_takes_precedence_over_host_and_port():
    settings = MilvusSettings(milvus_uri="./local/x.db", milvus_host="10.0.0.9")

    assert settings.milvus_uri == "./local/x.db"
    assert _gateway(settings).connection_args == {"uri": "./local/x.db"}


def test_uri_can_come_from_env(monkeypatch):
    monkeypatch.setenv("MILVUS_DB_PATH", "./env/x.db")

    settings = MilvusSettings.from_env()

    assert settings.milvus_uri == "./env/x.db"
    assert _gateway(settings).connection_args == {"uri": "./env/x.db"}


def test_blank_uri_falls_back_to_host_and_port(monkeypatch):
    monkeypatch.setenv("MILVUS_DB_PATH", "   ")

    settings = MilvusSettings.from_env(milvus_host="10.0.0.1", milvus_port=19531)

    assert settings.milvus_uri == ""
    assert _gateway(settings).connection_args == {"host": "10.0.0.1", "port": "19531"}


def test_connect_uses_uri_when_configured(monkeypatch):
    calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        milvus_module.connections, "connect", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    gateway = _gateway(MilvusSettings(milvus_uri="./lite.db"))
    gateway.connect()

    assert calls == [(("default",), {"uri": "./lite.db"})]


def test_connect_uses_host_and_port_without_uri(monkeypatch):
    monkeypatch.delenv("MILVUS_DB_PATH", raising=False)
    calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        milvus_module.connections, "connect", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    gateway = _gateway(MilvusSettings(milvus_host="127.0.0.1", milvus_port="19530"))
    gateway.connect()

    assert calls == [(("default",), {"host": "127.0.0.1", "port": "19530"})]
