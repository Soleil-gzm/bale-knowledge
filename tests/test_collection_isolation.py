"""多集合并发隔离回归测试。"""

import threading
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document

from backend import vector_db_manager as manager_module
from backend.vector_db_manager import VectorDatabaseManager


class FakeVectorStore:
    def __init__(self, collection_name):
        self.collection_name = collection_name
        self.documents = []
        self.kwargs = None

    def add_documents(self, documents):
        self.documents.extend(documents)

    def similarity_search_with_score(self, **kwargs):
        self.kwargs = kwargs
        return [(Document(page_content=self.collection_name), 0.9)]


def make_manager():
    manager = VectorDatabaseManager.__new__(VectorDatabaseManager)
    manager.collection_name = "default"
    manager.milvus_host = "localhost"
    manager.milvus_port = "19530"
    manager.embeddings = object()
    return manager


def test_concurrent_collections_keep_isolated_stores(monkeypatch):
    created = {}
    creation_lock = threading.Lock()

    def has_collection(name):
        with creation_lock:
            return name in created

    def from_documents(**kwargs):
        name = kwargs["collection_name"]
        with creation_lock:
            store = FakeVectorStore(name)
            store.documents.extend(kwargs["documents"])
            created[name] = store
        return store

    monkeypatch.setattr(manager_module.utility, "has_collection", has_collection)
    monkeypatch.setattr(manager_module.Milvus, "from_documents", from_documents)

    manager = make_manager()
    barrier = threading.Barrier(2)

    def worker(collection):
        barrier.wait()
        manager.add_documents_to_db(
            [Document(page_content=f"doc-for-{collection}")],
            collection_name=collection,
        )
        return manager.search(f"query-{collection}", collection_name=collection)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, ["alpha", "beta"]))

    assert set(created) == {"alpha", "beta"}
    assert [doc.page_content for doc in created["alpha"].documents] == ["doc-for-alpha"]
    assert [doc.page_content for doc in created["beta"].documents] == ["doc-for-beta"]
    assert results[0][0][0].page_content == "alpha"
    assert results[1][0][0].page_content == "beta"
    assert manager.collection_name == "default", "默认集合名不应被写入操作改写"


def test_same_collection_concurrent_writes_do_not_lose_documents(monkeypatch):
    created = {}
    creation_lock = threading.Lock()

    def has_collection(name):
        with creation_lock:
            return name in created

    def from_documents(**kwargs):
        name = kwargs["collection_name"]
        with creation_lock:
            store = FakeVectorStore(name)
            store.documents.extend(kwargs["documents"])
            created[name] = store
        return store

    monkeypatch.setattr(manager_module.utility, "has_collection", has_collection)
    monkeypatch.setattr(manager_module.Milvus, "from_documents", from_documents)

    manager = make_manager()
    barrier = threading.Barrier(8)

    def worker(index):
        barrier.wait()
        manager.add_documents_to_db(
            [Document(page_content=str(index))],
            collection_name="shared",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    assert set(created) == {"shared"}
    assert sorted(doc.page_content for doc in created["shared"].documents) == [
        str(i) for i in range(8)
    ]
