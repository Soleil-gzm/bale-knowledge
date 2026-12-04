from types import SimpleNamespace

from langchain_core.documents import Document

from backend.adapters import documents as documents_module
from backend.adapters.documents import (
    LangChainDocumentProcessor,
    chunk_id_for,
    document_id_for,
)
from backend.adapters.openai_generator import OpenAICompatibleGenerator
from backend.api_integration import serialize_hit
from backend.domain.models import Chunk
from backend.stores.vector import MilvusVectorStore


class FakeGateway:
    """只实现向量链需要的方法；文档链不再与它共享任何依赖。"""

    def __init__(self):
        self.calls = []
        self.search_results = []

    def add_documents(self, documents, collection_name=None):
        self.calls.append(("add", documents, collection_name))

    def search(self, query, **kwargs):
        self.calls.append(("search", {"query": query, **kwargs}))
        return self.search_results

    def info(self, collection_name=None):
        self.calls.append(("info", collection_name))
        return {"collection_name": collection_name, "document_count": 2}

    def clear(self, collection_name=None):
        self.calls.append(("clear", collection_name))
        return True


def _fake_pipeline(monkeypatch, loaded, split):
    calls = []

    def fake_load(path):
        calls.append(("load", path))
        return loaded

    def fake_split(documents, splitter):
        calls.append(("split", documents))
        return split

    monkeypatch.setattr(documents_module, "load_document", fake_load)
    monkeypatch.setattr(documents_module, "split_documents", fake_split)
    return calls


def test_document_processor_loads_splits_and_injects_locators(monkeypatch):
    loaded = [Document(page_content="loaded")]
    split = [Document(page_content="chunk", metadata={"page": 1})]
    calls = _fake_pipeline(monkeypatch, loaded, split)
    processor = LangChainDocumentProcessor()

    chunks = processor.load_and_split("/tmp/document.txt")

    assert len(chunks) == 1
    assert chunks[0].content == "chunk"
    assert chunks[0].metadata["page"] == 1
    assert chunks[0].metadata["source"] == "/tmp/document.txt"
    assert chunks[0].metadata["document_id"]
    assert chunks[0].metadata["chunk_id"].endswith(":0000")
    assert calls == [
        ("load", "/tmp/document.txt"),
        ("split", loaded),
    ]


def test_document_processor_prefers_readable_source_name(monkeypatch):
    loaded = [Document(page_content="loaded")]
    split = [Document(page_content="chunk", metadata={"source": "/tmp/upload-x7/guide.txt"})]
    _fake_pipeline(monkeypatch, loaded, split)
    processor = LangChainDocumentProcessor()

    chunks = processor.load_and_split("/tmp/upload-x7/guide.txt", source_name="guide.txt")

    # 临时路径在请求结束后失效，引用应展示原始文件名。
    assert chunks[0].metadata["source"] == "guide.txt"


def test_document_processor_drops_non_whitelisted_metadata_keys(monkeypatch):
    """各格式加载器自带的杂散键不应写入向量库，否则会固化集合 schema、
    导致后传的格式因字段缺失/多余而入库失败。白名单键（page/file_type）按位保留。"""
    split = [Document(
        page_content="chunk",
        # row/line 来自 CSVLoader 等加载器，属杂散键；page 为 PDF 页码应保留。
        metadata={"page": 3, "row": 2, "line": 5, "file_type": "docx"},
    )]
    _fake_pipeline(monkeypatch, [Document(page_content="loaded")], split)

    chunks = LangChainDocumentProcessor().load_and_split("/tmp/report.docx")

    metadata = chunks[0].metadata
    assert metadata == {
        "source": "/tmp/report.docx",
        "document_id": document_id_for("/tmp/report.docx"),
        "chunk_id": chunk_id_for(document_id_for("/tmp/report.docx"), 0),
        "page": 3,
        "file_type": "docx",
    }


def test_milvus_vector_store_converts_documents_and_delegates_operations():
    gateway = FakeGateway()
    gateway.search_results = [(
        Document(
            page_content="matched",
            metadata={"source": "guide.md", "chunk_id": 7, "document_id": 9},
        ),
        0.8,
    )]
    store = MilvusVectorStore(gateway)

    store.add([Chunk("chunk", {"page": 1})], namespace="docs")
    hits = store.search(
        "query",
        namespace="docs",
        top_k=3,
        filter_expression='kb_id == "docs"',
    )

    added_documents = gateway.calls[0][1]
    assert gateway.calls[0][0] == "add"
    assert gateway.calls[0][2] == "docs"
    assert added_documents[0].page_content == "chunk"
    assert added_documents[0].metadata == {"page": 1}
    assert gateway.calls[1] == ("search", {
        "query": "query",
        "k": 3,
        "filter_expression": 'kb_id == "docs"',
        "collection_name": "docs",
    })
    assert hits[0].content == "matched"
    assert hits[0].score == 0.8
    assert hits[0].namespace == "docs"
    assert hits[0].source == "guide.md"
    assert hits[0].chunk_id == "7"
    assert hits[0].document_id == "9"
    assert store.info("docs") == {"collection_name": "docs", "document_count": 2}
    assert store.clear("docs") is True


def test_chunk_locators_survive_ingestion_store_and_serialization(monkeypatch):
    loaded = [Document(page_content="loaded")]
    split = [Document(page_content="chunk", metadata={"page": 7})]
    _fake_pipeline(monkeypatch, loaded, split)
    processor = LangChainDocumentProcessor()

    chunk = processor.load_and_split("/tmp/guide.pdf")[0]
    gateway = FakeGateway()
    store = MilvusVectorStore(gateway)
    gateway.search_results = [(
        Document(page_content=chunk.content, metadata=chunk.metadata),
        0.9,
    )]

    hit = store.search("query", namespace="docs", top_k=1)[0]
    payload = serialize_hit(hit)

    expected_doc = document_id_for("/tmp/guide.pdf")
    assert chunk.metadata["chunk_id"] == chunk_id_for(expected_doc, 0)
    assert payload["document_id"] == expected_doc
    assert payload["chunk_id"] == chunk_id_for(expected_doc, 0)
    assert payload["page"] == 7
    assert payload["source"] == "/tmp/guide.pdf"


def test_openai_generator_uses_injected_endpoint_and_model(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)

    generator = OpenAICompatibleGenerator(
        api_key="secret",
        base_url="http://llm.local/v1",
        model="test-model",
    )
    answer = generator.generate("question", "evidence")

    assert answer == "answer"
    assert captured["client"] == {"api_key": "secret", "base_url": "http://llm.local/v1"}
    assert captured["model"] == "test-model"
    assert captured["messages"][1]["content"] == "问题：question\n\n【参考资料】：\nevidence"
