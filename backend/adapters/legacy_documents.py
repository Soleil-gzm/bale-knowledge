"""复用现有文档加载与切分实现的适配器。"""

import hashlib

from backend.domain.models import Chunk
from backend.vector_db_manager import VectorDatabaseManager


def document_id_for(file_path: str) -> str:
    """由文件路径导出的稳定文档标识，同一路径重复入库保持一致。"""
    return hashlib.sha256(file_path.encode("utf-8")).hexdigest()[:16]


def chunk_id_for(document_id: str, index: int) -> str:
    """块标识：文档内序号，便于引用定位到具体块。"""
    return f"{document_id}:{index:04d}"


class LegacyDocumentProcessor:
    def __init__(self, manager: VectorDatabaseManager):
        self.manager = manager

    def load_and_split(self, file_path: str) -> list[Chunk]:
        documents = self.manager.load_document(file_path)
        split_documents = self.manager.split_documents(documents)
        document_id = document_id_for(file_path)
        chunks = []
        for index, document in enumerate(split_documents):
            metadata = dict(document.metadata)
            metadata.setdefault("source", file_path)
            metadata["document_id"] = metadata.get("document_id") or document_id
            metadata["chunk_id"] = chunk_id_for(document_id, index)
            chunks.append(Chunk(content=document.page_content, metadata=metadata))
        return chunks
