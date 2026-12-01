"""日志配置归属：库模块不碰 root logger，只在进程入口配置一次。"""

from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"


def test_library_modules_do_not_configure_root_logger():
    modules = (
        "api_integration.py",
        "config.py",
        "adapters/milvus.py",
        "adapters/documents.py",
        "adapters/embeddings.py",
        "composition.py",
        "services/retrieval.py",
        "services/generation.py",
        "services/ingestion.py",
        "services/collections.py",
    )
    for relative in modules:
        source = (BACKEND_ROOT / relative).read_text(encoding="utf-8")
        assert "basicConfig" not in source, relative


def test_process_entrypoints_own_logging_configuration():
    for relative in ("server.py", "mcp_server.py"):
        source = (BACKEND_ROOT / relative).read_text(encoding="utf-8")
        assert "basicConfig" in source, relative
