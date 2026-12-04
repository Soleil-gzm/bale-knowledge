"""文档加载与切分：纯本地职责，不依赖 Embedding 或 Milvus 连接。

从原 VectorDatabaseManager 抽出 load_document / split_documents 与
LegacyDocumentProcessor 的元数据注入，合并为直接实现 DocumentProcessor 端口
的 LangChainDocumentProcessor。构造它不需要 ollama，也不需要连库。
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.adapters.office_documents import load_docx, load_xlsx
from backend.domain.errors import IngestionError
from backend.domain.models import Chunk

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50

# 允许透传到向量库 metadata 的键白名单。
# Milvus 集合的字段集合由「首次写入」固化：若各格式加载器自带的杂散键
# （如 CSV 的 row、docx2txt 的冗余 source）直接写入，会随首传格式决定
# schema，导致后续格式因字段缺失/多余而入库失败。这里只收敛为所有格式
# 都一致存在的固定键，page（PDF 页码）与 file_type（Office 类型）按位
# 保留、缺失即不写，避免污染集合 schema。
METADATA_KEY_WHITELIST = ("source", "document_id", "chunk_id", "page", "file_type")


def document_id_for(file_path: str) -> str:
    """由文件路径导出的稳定文档标识，同一路径重复入库保持一致。"""
    return hashlib.sha256(file_path.encode("utf-8")).hexdigest()[:16]


def chunk_id_for(document_id: str, index: int) -> str:
    """块标识：文档内序号，便于引用定位到具体块。"""
    return f"{document_id}:{index:04d}"


def text_loader(file_path: str, file_extension: str):
    """纯文本类格式的 LangChain Loader；未知扩展名回退为文本。"""
    if file_extension == ".csv":
        return CSVLoader(file_path, encoding="utf-8")
    if file_extension == ".pdf":
        return PyPDFLoader(file_path)
    if file_extension not in {".txt", ".md"}:
        logger.warning("未识别的文件类型 %s, 使用文本加载器", file_extension)
    return TextLoader(file_path, encoding="utf-8")


def load_document(file_path: str) -> List[Document]:
    """按扩展名选择加载器；Office 走轻量适配器，旧版二进制格式直接拒绝。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    file_extension = Path(file_path).suffix.lower()

    try:
        if file_extension == ".docx":
            documents = load_docx(file_path)
        elif file_extension == ".xlsx":
            documents = load_xlsx(file_path)
        elif file_extension in {".doc", ".xls"}:
            raise ValueError(
                f"不支持旧版二进制格式 {file_extension}，请另存为 {file_extension}x 后上传"
            )
        else:
            documents = text_loader(file_path, file_extension).load()

        logger.info("成功加载文档: %s, 共 %d 个文档块", file_path, len(documents))
        return documents

    except Exception as e:
        logger.error("加载文档失败 %s: %s", file_path, e)
        raise IngestionError(cause=e) from e


def make_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )


def split_documents(documents: List[Document], splitter) -> List[Document]:
    """切分文档；失败抛 IngestionError，不静默返回原文。"""
    try:
        split_docs = splitter.split_documents(documents)
        logger.info("文档切分完成: %d -> %d 个块", len(documents), len(split_docs))
        return split_docs
    except Exception as e:
        logger.error("文档切分失败: %s", e)
        raise IngestionError(cause=e) from e


class LangChainDocumentProcessor:
    """加载 → 切分 → 注入定位元数据，产出领域 Chunk。"""

    def __init__(
        self,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        splitter=None,
    ):
        self.splitter = splitter or make_text_splitter(chunk_size, chunk_overlap)

    def load_and_split(
        self, file_path: str, *, source_name: str | None = None
    ) -> list[Chunk]:
        documents = load_document(file_path)
        split = split_documents(documents, self.splitter)
        document_id = document_id_for(file_path)
        # 上传走临时目录，内部路径在请求结束后即失效；引用展示改用原始文件名。
        source = source_name or file_path
        chunks = []
        for index, document in enumerate(split):
            # 只保留白名单键，避免各加载器自带的杂散键写入后固化集合 schema、
            # 造成后续格式入库失败。page / file_type 仅在原文档携带时写入。
            metadata = {
                key: document.metadata[key]
                for key in METADATA_KEY_WHITELIST
                if key in document.metadata
            }
            metadata["source"] = source
            metadata["document_id"] = document_id
            metadata["chunk_id"] = chunk_id_for(document_id, index)
            chunks.append(Chunk(content=document.page_content, metadata=metadata))
        return chunks
