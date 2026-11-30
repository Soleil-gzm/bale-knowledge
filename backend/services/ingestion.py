"""文档入库应用服务。"""

from backend.domain.errors import IngestionError, KnowledgeError
from backend.domain.ports import DocumentProcessor, VectorStore


class IngestionService:
    def __init__(self, processor: DocumentProcessor, store: VectorStore):
        self.processor = processor
        self.store = store

    def ingest_file(
        self, file_path: str, *, namespace: str, source_name: str | None = None
    ) -> int:
        """处理一个内部文件并返回写入的 Chunk 数。

        `source_name` 是引用中展示的来源名（通常是上传时的原始文件名）。
        """
        chunks = self.processor.load_and_split(file_path, source_name=source_name)
        if not chunks:
            return 0

        try:
            self.store.add(chunks, namespace=namespace)
        except KnowledgeError:
            # 底层已经给出领域类别码时原样透传，避免二次包装丢失语义。
            raise
        except Exception as exc:
            # 写入阶段内部包含 Embedding 与 Milvus 写入。底层 SDK 抛的是原始
            # 异常，若不归类会落到 internal_error，让最常见的依赖故障（ollama
            # 未启动、Milvus 不可达）与代码缺陷无法区分。
            raise IngestionError(cause=exc) from exc
        return len(chunks)
