"""只读 MCP server 的契约测试：工具面、参数校验、错误归一化与会话行为。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from mcp.shared.memory import create_connected_server_and_client_session

from backend import mcp_server as mod
from backend.domain.models import SearchHit


def hit(
    content: str = "runbook says restart the worker",
    score: float = 0.812,
    namespace: str = "docs",
) -> SearchHit:
    return SearchHit(
        content,
        score,
        namespace,
        {"source": "guide.md", "page": 2},
        source="guide.md",
        chunk_id="c-3",
        document_id="d-1",
    )


class FakeRetrieval:
    def __init__(self, hits=None, error: Exception | None = None):
        self.hits = [hit()] if hits is None else hits
        self.error = error
        self.calls: list[tuple] = []

    def search_sync(self, query, *, namespace, top_k=5, filter_expression=None):
        self.calls.append((query, namespace, top_k, filter_expression))
        if self.error:
            raise self.error
        return self.hits


def list_tool_names(server) -> list[str]:
    return [tool.name for tool in asyncio.run(server.list_tools())]


# --- 只读工具面 -------------------------------------------------------------


def test_server_exposes_only_search_knowledge():
    server = mod.build_server(FakeRetrieval())

    assert list_tool_names(server) == ["search_knowledge"]


@pytest.mark.parametrize("forbidden", ["query", "upload", "clear_collection", "upload_file"])
def test_server_does_not_expose_write_or_generation_tools(forbidden):
    assert forbidden not in list_tool_names(mod.build_server(FakeRetrieval()))


def test_tool_is_declared_read_only_and_non_destructive():
    server = mod.build_server(FakeRetrieval())
    tool = asyncio.run(server.list_tools())[0]

    assert tool.annotations.readOnlyHint is True
    assert tool.annotations.destructiveHint is False
    assert tool.annotations.idempotentHint is True
    assert tool.annotations.openWorldHint is False
    assert "Read-only" in tool.description or "read-only" in tool.description


def test_tool_schema_requires_query_and_bounds_top_k():
    server = mod.build_server(FakeRetrieval())
    schema = asyncio.run(server.list_tools())[0].inputSchema

    assert schema["required"] == ["query"]
    assert schema["properties"]["top_k"]["minimum"] == 1
    assert schema["properties"]["top_k"]["maximum"] == mod.MAX_TOP_K


# --- 输出格式 ---------------------------------------------------------------


def test_format_hits_includes_source_chunk_and_score():
    text = mod.format_hits([hit()])

    assert text.startswith(mod.EVIDENCE_PREAMBLE)
    assert "guide.md#c-3" in text
    assert "score=0.812" in text
    assert "  runbook says restart the worker" in text


def test_format_hits_falls_back_to_metadata_source():
    bare = SearchHit("text", 0.7, "docs", {"source": "a.md"})

    assert "a.md score=0.700" in mod.format_hits([bare])


def test_empty_results_return_explicit_no_matches():
    result = mod.run_search(
        FakeRetrieval(hits=[]), "missing topic", collection="docs", top_k=5
    )

    assert "No matches" in result
    assert "missing topic" in result


# --- 参数校验与服务调用 ------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "collection", "top_k"),
    [
        ("   ", "docs", 5),
        ("q", "  ", 5),
        ("q", "docs", 0),
        ("q", "docs", mod.MAX_TOP_K + 1),
        ("q", "docs", True),
        ("q", "docs", 3.5),
    ],
)
def test_run_search_rejects_invalid_arguments(query, collection, top_k):
    retrieval = FakeRetrieval()

    with pytest.raises(ValueError):
        mod.run_search(retrieval, query, collection=collection, top_k=top_k)

    assert retrieval.calls == []


def test_run_search_strips_inputs_and_uses_default_collection():
    retrieval = FakeRetrieval()

    mod.run_search(retrieval, "  q  ", collection="  docs  ", top_k=3)

    assert retrieval.calls == [("q", "docs", 3, None)]


def test_server_applies_default_collection_when_omitted():
    retrieval = FakeRetrieval()
    server = mod.build_server(retrieval, default_collection="team_docs")

    asyncio.run(server.call_tool("search_knowledge", {"query": "q"}))

    assert retrieval.calls[0][1] == "team_docs"


def test_server_honours_explicit_collection_and_top_k():
    retrieval = FakeRetrieval()
    server = mod.build_server(retrieval, default_collection="team_docs")

    asyncio.run(
        server.call_tool(
            "search_knowledge", {"query": "q", "collection": "other", "top_k": 7}
        )
    )

    assert retrieval.calls == [("q", "other", 7, None)]


def test_backend_failure_is_normalised_without_leaking_details():
    retrieval = FakeRetrieval(error=RuntimeError("milvus password=secret down"))

    with pytest.raises(ToolError) as exc:
        mod.run_search(retrieval, "q", collection="docs", top_k=5)

    assert "RuntimeError" in str(exc.value)
    assert "password" not in str(exc.value)


# --- 真实 MCP 会话（内存传输）------------------------------------------------


def test_mcp_session_lists_one_read_only_tool_and_returns_evidence():
    async def scenario():
        async with create_connected_server_and_client_session(
            mod.build_server(FakeRetrieval(), default_collection="docs")
        ) as client:
            tools = await client.list_tools()
            result = await client.call_tool("search_knowledge", {"query": "restart"})
            return tools.tools, result

    tools, result = asyncio.run(scenario())

    assert [tool.name for tool in tools] == ["search_knowledge"]
    assert tools[0].annotations.readOnlyHint is True
    assert tools[0].annotations.openWorldHint is False
    assert result.isError is False
    assert "guide.md#c-3" in result.content[0].text


def test_mcp_session_marks_invalid_arguments_as_tool_error():
    async def scenario():
        async with create_connected_server_and_client_session(
            mod.build_server(FakeRetrieval())
        ) as client:
            return await client.call_tool("search_knowledge", {"query": "  "})

    result = asyncio.run(scenario())

    assert result.isError is True
    assert "non-empty" in result.content[0].text


def test_mcp_session_marks_backend_failure_as_tool_error():
    async def scenario():
        async with create_connected_server_and_client_session(
            mod.build_server(FakeRetrieval(error=RuntimeError("milvus down")))
        ) as client:
            return await client.call_tool("search_knowledge", {"query": "q"})

    result = asyncio.run(scenario())

    assert result.isError is True
    assert "RuntimeError" in result.content[0].text


# --- 组合根与启动 -----------------------------------------------------------


def test_main_rejects_unknown_transport(monkeypatch):
    monkeypatch.setattr(mod.logging, "basicConfig", lambda **kw: None)

    with pytest.raises(SystemExit, match="Unsupported MCP transport"):
        mod.main(["bogus"], container=SimpleNamespace(retrieval=FakeRetrieval()))


def test_main_runs_configured_transport(monkeypatch):
    captured = {}
    monkeypatch.setattr(mod.logging, "basicConfig", lambda **kw: None)

    class FakeServer:
        def run(self, transport):
            captured["transport"] = transport

    monkeypatch.setattr(mod, "build_server", lambda *a, **kw: FakeServer())

    mod.main(["streamable-http"], container=SimpleNamespace(retrieval=FakeRetrieval()))

    assert captured == {"transport": "streamable-http"}


def test_main_reads_transport_from_environment(monkeypatch):
    captured = {}
    monkeypatch.setattr(mod.logging, "basicConfig", lambda **kw: None)
    monkeypatch.setenv("MCP_TRANSPORT", "sse")

    class FakeServer:
        def run(self, transport):
            captured["transport"] = transport

    monkeypatch.setattr(mod, "build_server", lambda *a, **kw: FakeServer())

    mod.main(container=SimpleNamespace(retrieval=FakeRetrieval()))

    assert captured == {"transport": "sse"}


def test_main_loads_dotenv_before_configuring_log_level(monkeypatch):
    """backend/.env 里的 LOG_LEVEL 必须生效：load_dotenv 要先于 basicConfig。"""
    order = []
    captured = {}
    monkeypatch.setattr(
        mod,
        "load_dotenv",
        lambda **kw: (order.append("dotenv"), monkeypatch.setenv("LOG_LEVEL", "debug")),
    )
    monkeypatch.setattr(
        mod.logging,
        "basicConfig",
        lambda **kw: (order.append("basicConfig"), captured.update(kw)),
    )

    class FakeServer:
        def run(self, transport):
            return None

    monkeypatch.setattr(mod, "build_server", lambda *a, **kw: FakeServer())

    mod.main(["stdio"], container=SimpleNamespace(retrieval=FakeRetrieval()))

    assert order == ["dotenv", "basicConfig"]
    assert captured["level"] == "DEBUG"
    assert captured["stream"] is mod.sys.stderr
