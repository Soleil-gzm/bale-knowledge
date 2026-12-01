import os
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.adapters import milvus as milvus_module
from backend.adapters.documents import LangChainDocumentProcessor
from backend.adapters.milvus import MilvusGateway
from backend.config import MilvusSettings


pytestmark = pytest.mark.skipif(
    os.getenv("MILVUS_INTEGRATION") != "1",
    reason="Set MILVUS_INTEGRATION=1 with a local Milvus server to run this smoke test",
)


class ConstantEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self._vector() for _ in texts]

    def embed_query(self, text):
        return self._vector()

    @staticmethod
    def _vector():
        return [1.0] + [0.0] * 15


def test_milvus_txt_lifecycle_smoke(tmp_path):
    collection = f"bale_k0_{uuid4().hex}"
    settings = MilvusSettings(
        milvus_host=os.getenv("MILVUS_HOST", "127.0.0.1"),
        milvus_port=os.getenv("MILVUS_PORT", "19530"),
        collection_name=collection,
    )
    gateway = MilvusGateway(settings, embeddings=ConstantEmbeddings())
    processor = LangChainDocumentProcessor(chunk_size=200, chunk_overlap=20)

    path = tmp_path / "smoke.txt"
    path.write_text("Bale Knowledge Milvus lifecycle smoke test", encoding="utf-8")

    try:
        chunks = processor.load_and_split(str(path))
        documents = [
            Document(page_content=chunk.content, metadata=dict(chunk.metadata))
            for chunk in chunks
        ]
        gateway.add_documents(documents, collection)
        results = gateway.search("Bale Knowledge", collection_name=collection)
        assert results
        assert results[0][0].page_content
        assert gateway.clear(collection) is True
        assert not milvus_module.utility.has_collection(collection)
    finally:
        if milvus_module.utility.has_collection(collection):
            gateway.clear(collection)
