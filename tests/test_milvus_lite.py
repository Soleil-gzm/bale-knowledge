"""MILVUS_DB_PATH 连接方式的配置测试（milvus-lite 本地库，无需服务端）。"""

from backend import vector_db_manager as vdm
from backend.vector_db_manager import VectorDatabaseManager


def _make_manager(monkeypatch, **kwargs) -> VectorDatabaseManager:
    """跳过真实 Embedding 与连接，只验证配置解析。"""
    monkeypatch.setattr(
        VectorDatabaseManager, "_init_embeddings", lambda self: setattr(self, "embeddings", object())
    )
    monkeypatch.setattr(VectorDatabaseManager, "_connect_to_milvus", lambda self: None)
    return VectorDatabaseManager(**kwargs)


def test_uri_takes_precedence_over_host_and_port(monkeypatch):
    manager = _make_manager(monkeypatch, milvus_uri="./local/x.db", milvus_host="10.0.0.9")

    assert manager.milvus_uri == "./local/x.db"
    assert manager._connection_args() == {"uri": "./local/x.db"}


def test_uri_can_come_from_env(monkeypatch):
    monkeypatch.setenv("MILVUS_DB_PATH", "./env/x.db")

    manager = _make_manager(monkeypatch)

    assert manager.milvus_uri == "./env/x.db"
    assert manager._connection_args() == {"uri": "./env/x.db"}


def test_blank_uri_falls_back_to_host_and_port(monkeypatch):
    monkeypatch.setenv("MILVUS_DB_PATH", "   ")

    manager = _make_manager(monkeypatch, milvus_host="10.0.0.1", milvus_port=19531)

    assert manager.milvus_uri == ""
    assert manager._connection_args() == {"host": "10.0.0.1", "port": "19531"}


def test_connect_uses_uri_when_configured(monkeypatch):
    monkeypatch.setattr(
        VectorDatabaseManager, "_init_embeddings", lambda self: setattr(self, "embeddings", object())
    )
    calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        vdm.connections, "connect", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    manager = VectorDatabaseManager(milvus_uri="./lite.db")
    calls.clear()  # 构造期已连接一次，只校验显式调用的行为
    manager._connect_to_milvus()

    assert calls == [(("default",), {"uri": "./lite.db"})]


def test_connect_uses_host_and_port_without_uri(monkeypatch):
    monkeypatch.delenv("MILVUS_DB_PATH", raising=False)
    monkeypatch.setattr(
        VectorDatabaseManager, "_init_embeddings", lambda self: setattr(self, "embeddings", object())
    )
    calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        vdm.connections, "connect", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    manager = VectorDatabaseManager(milvus_host="127.0.0.1", milvus_port="19530")
    calls.clear()  # 构造期已连接一次，只校验显式调用的行为
    manager._connect_to_milvus()

    assert calls == [(("default",), {"host": "127.0.0.1", "port": "19530"})]
