"""
向量数据库管理模块
基于LangChain和Milvus实现文档切分、向量化存储和检索功能
- 1.
MinIO (对象存储服务) : Milvus 使用 MinIO 来存储数据。它提供了一个网页管理界面。

- 登录页面 : http://localhost:9001
- 账号 (Access Key) : minioadmin
- 密码 (Secret Key) : minioadmin
- 2.
Milvus (向量数据库) : 在我们当前的配置中，Milvus 本身 没有 提供一个用于登录的网页界面。您可以通过代码（例如使用 pymilvus 库）连接到 Milvus 服务来进行操作。

- 连接地址 : localhost:19530
"""

import os
import json
import logging
import threading
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dotenv import load_dotenv

# Load env vars from explicit path
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# LangChain and Milvus imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_milvus import Milvus

from backend.adapters.ollama_embeddings import OllamaEmbeddings
from backend.domain.errors import IngestionError
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, CSVLoader, PyPDFLoader

from backend.adapters.office_documents import load_docx, load_xlsx
from pymilvus import utility, connections, Collection

# 日志级别/输出由进程入口统一配置；库模块只在 import 时取 logger，不改宿主配置。
logger = logging.getLogger(__name__)

MILVUS_INDEX_PARAMS = {
    "metric_type": "COSINE",
    "index_type": "HNSW",
    "params": {"M": 16, "efConstruction": 200},
}

# 集合统计失败时对外只给固定文案，不回显上游异常（可能含 Milvus 地址或本地路径）。
COLLECTION_STATS_ERROR = "集合统计暂时不可用"


class VectorDatabaseManager:
    """向量数据库管理器 (Milvus后端)"""

    def __init__(self,
                 milvus_host: str = None,
                 milvus_port: int = None,
                 collection_name: str = None,
                 embedding_model: str = None,
                 dashscope_api_key: str = None,
                 embedding_provider: str = None,
                 ollama_model: str = None,
                 ollama_base_url: str = None,
                 milvus_uri: str = None,
                 chunk_size: int = 500,
                 chunk_overlap: int = 50):
        """
        初始化向量数据库管理器

        Args:
            milvus_host: Milvus 服务主机
            milvus_port: Milvus 服务端口
            collection_name: Milvus 集合名称
            embedding_model: DashScope嵌入模型名称
            dashscope_api_key: DashScope API密钥
            embedding_provider: Embedding 提供方，ollama（默认）或 dashscope
            ollama_model: 本地 ollama embedding 模型名
            ollama_base_url: 本地 ollama 服务地址
            milvus_uri: 以 URI 方式连接（如 milvus-lite 本地库 `xxx.db`）；设置后忽略 host/port
            chunk_size: 文档切分块大小
            chunk_overlap: 文档切分重叠大小
        """
        self.milvus_host = milvus_host or os.getenv("MILVUS_HOST", "127.0.0.1")
        # Ensure port is a string as pymilvus might expect it, or handle int gracefully
        self.milvus_port = str(milvus_port or os.getenv("MILVUS_PORT", "19530"))
        # milvus-lite 本地库走 uri，无需 Docker；为空时退回 host/port。
        # 注意环境变量必须叫 MILVUS_DB_PATH：MILVUS_URI 是 pymilvus 自己的变量，
        # 它在 import 阶段按 HTTP URL 解析，传本地文件路径会直接抛异常。
        self.milvus_uri = (milvus_uri or os.getenv("MILVUS_DB_PATH", "")).strip()
        self.collection_name = collection_name or os.getenv("COLLECTION_NAME", "agent_rag")
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-v1")
        self.dashscope_api_key = dashscope_api_key or os.getenv("DASHSCOPE_API_KEY", "")
        self.embedding_provider = (
            embedding_provider or os.getenv("EMBEDDING_PROVIDER", "ollama")
        ).lower()
        self.ollama_model = ollama_model or os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b")
        self.ollama_base_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # 初始化嵌入模型
        self._init_embeddings()

        # 初始化文档切分器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
        )

        # 连接到Milvus
        self._connect_to_milvus()

        # 按集合名隔离 store 缓存，避免并发请求互相覆写"当前集合"
        self._stores: Dict[str, Any] = {}
        self._stores_lock = threading.Lock()
        # 延迟加载：不要在 __init__ 中调用 _load_existing_db，避免启动时连接未就绪或报错
        # self._load_existing_db()

    def _connection_args(self) -> Dict[str, Any]:
        """传给 langchain_milvus 的连接参数：uri 优先，否则 host/port。

        使用 getattr 兼容以 __new__ 构造的旧调用方（不经过 __init__）。
        """
        uri = getattr(self, "milvus_uri", "") or ""
        if uri:
            return {"uri": uri}
        host = getattr(self, "milvus_host", os.getenv("MILVUS_HOST", "127.0.0.1"))
        port = getattr(self, "milvus_port", os.getenv("MILVUS_PORT", "19530"))
        return {"host": host, "port": port}

    def _ensure_state(self):
        """惰性初始化缓存，兼容以 __new__ 构造的旧调用方。"""
        if not hasattr(self, "_stores"):
            self._stores = {}
        if not hasattr(self, "_stores_lock"):
            self._stores_lock = threading.Lock()
        return self._stores, self._stores_lock

    def _get_store(self, collection_name: str, *, create: bool = False, documents=None):
        """读取指定集合的 store；仅在持锁时创建，避免并发覆写共享状态。"""
        self._ensure_state()
        with self._stores_lock:
            store = self._stores.get(collection_name)
            if store is not None or not create:
                return store

            if utility.has_collection(collection_name):
                logger.info("加载现有集合: %s", collection_name)
                store = Milvus(
                    embedding_function=self.embeddings,
                    collection_name=collection_name,
                    connection_args=self._connection_args(),
                )
            else:
                store = Milvus.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    collection_name=collection_name,
                    connection_args=self._connection_args(),
                    index_params=MILVUS_INDEX_PARAMS,
                    drop_old=False,
                )
                logger.info("成功创建集合 '%s'", collection_name)
            self._stores[collection_name] = store
            return store

    @property
    def vectorstore(self):
        """兼容旧调用方：暴露默认集合的 store。"""
        stores, lock = self._ensure_state()
        with lock:
            return stores.get(self.collection_name)

    @vectorstore.setter
    def vectorstore(self, value):
        stores, lock = self._ensure_state()
        with lock:
            if value is None:
                stores.pop(self.collection_name, None)
            else:
                stores[self.collection_name] = value

    def _init_embeddings(self):
        """按配置初始化 Embedding；失败直接抛错，不静默回退到外网模型。"""
        if self.embedding_provider == "ollama":
            self.embeddings = OllamaEmbeddings(
                model=self.ollama_model,
                base_url=self.ollama_base_url,
            )
            try:
                vector = self.embeddings.embed_query("test")
            except Exception as exc:
                raise RuntimeError(
                    f"本地 ollama Embedding 不可用（{self.ollama_base_url}, "
                    f"{self.ollama_model}）；请确认 ollama 服务已启动且模型已拉取"
                ) from exc
            logger.info(
                "本地 ollama Embedding 已验证: %s (%d 维)",
                self.ollama_model,
                len(vector),
            )
        elif self.embedding_provider == "dashscope":
            if not self.dashscope_api_key:
                raise RuntimeError("使用 dashscope Embedding 必须提供 DASHSCOPE_API_KEY")
            self.embeddings = DashScopeEmbeddings(
                model=self.embedding_model,
                dashscope_api_key=self.dashscope_api_key,
            )
            try:
                self.embeddings.embed_query("test")
            except Exception as exc:
                raise RuntimeError(
                    f"DashScope Embedding 验证失败（{self.embedding_model}）"
                ) from exc
            logger.info("DashScope Embedding 已验证: %s", self.embedding_model)
        else:
            raise ValueError(
                f"不支持的 EMBEDDING_PROVIDER: {self.embedding_provider!r}；"
                "可选 ollama / dashscope"
            )

    def _connect_to_milvus(self):
        """连接到Milvus服务；配置了 MILVUS_DB_PATH 时连接 milvus-lite 本地库。"""
        try:
            if self.milvus_uri:
                logger.info("Connecting to Milvus Lite: uri=%s", self.milvus_uri)
                connections.connect("default", uri=self.milvus_uri)
                logger.info("成功连接到 Milvus Lite: %s", self.milvus_uri)
                return
            logger.info(f"Connecting to Milvus: host={self.milvus_host}, port={self.milvus_port}")
            connections.connect("default", host=self.milvus_host, port=self.milvus_port)
            logger.info(f"成功连接到Milvus: {self.milvus_host}:{self.milvus_port}")
        except Exception as e:
            logger.error(f"连接Milvus失败: {e}")
            raise

    def _load_existing_db(self):
        """加载已存在的Milvus集合"""
        try:
            if utility.has_collection(self.collection_name):
                try:
                    self.vectorstore = Milvus(
                        embedding_function=self.embeddings,
                        collection_name=self.collection_name,
                        connection_args=self._connection_args()
                    )
                    logger.info(f"成功加载现有Milvus集合: {self.collection_name}")
                except Exception as e:
                    logger.error(f"加载现有集合失败: {e}")
                    # 不再自动删除，防止误删数据。
                    # 如果 Schema 不兼容，将在写入时处理。
                    self.vectorstore = None
            else:
                logger.info(f"未找到集合 {self.collection_name}，将在添加文档时创建")
        except Exception as e:
            logger.error(f"加载Milvus集合失败: {e}")

    def load_document(self, file_path: str) -> List[Document]:
        """按扩展名选择加载器；Office 走轻量适配器，旧版二进制格式直接拒绝。"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        file_extension = Path(file_path).suffix.lower()

        try:
            if file_extension == '.docx':
                documents = load_docx(file_path)
            elif file_extension == '.xlsx':
                documents = load_xlsx(file_path)
            elif file_extension in {'.doc', '.xls'}:
                raise ValueError(
                    f"不支持旧版二进制格式 {file_extension}，请另存为 {file_extension}x 后上传"
                )
            else:
                documents = self._text_loader(file_path, file_extension).load()

            logger.info(f"成功加载文档: {file_path}, 共 {len(documents)} 个文档块")
            return documents

        except Exception as e:
            logger.error(f"加载文档失败 {file_path}: {e}")
            raise IngestionError(cause=e) from e

    @staticmethod
    def _text_loader(file_path: str, file_extension: str):
        """纯文本类格式的 LangChain Loader；未知扩展名回退为文本。"""
        if file_extension == '.csv':
            return CSVLoader(file_path, encoding='utf-8')
        if file_extension == '.pdf':
            return PyPDFLoader(file_path)
        if file_extension not in {'.txt', '.md'}:
            logger.warning(f"未识别的文件类型 {file_extension}, 使用文本加载器")
        return TextLoader(file_path, encoding='utf-8')

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """切分文档"""
        # ... (代码与之前版本相同)
        try:
            split_docs = self.text_splitter.split_documents(documents)
            logger.info(f"文档切分完成: {len(documents)} -> {len(split_docs)} 个块")
            return split_docs
        except Exception as e:
            logger.error(f"文档切分失败: {e}")
            raise IngestionError(cause=e) from e

    def add_documents_to_db(self, documents: List[Document], collection_name: str = None):
        """
        将文档添加到Milvus数据库

        Args:
            documents: 文档列表
            collection_name: 集合名称（可选，覆盖默认）
        """
        if not documents:
            logger.warning("没有文档需要添加")
            return

        target_collection = collection_name or self.collection_name

        try:
            # 每个集合使用独立的 store：新建集合时 from_documents 已完成插入，
            # 已缓存的 store 只做追加。不再覆写 self.collection_name 或共享字段。
            store = self._get_store(target_collection)
            if store is None:
                store = self._get_store(
                    target_collection, create=True, documents=documents
                )
                logger.info(
                    "成功创建集合 '%s' 并插入 %d 条文档",
                    target_collection,
                    len(documents),
                )
            else:
                store.add_documents(documents)
                logger.info(
                    "成功向集合 '%s' 追加 %d 条文档",
                    target_collection,
                    len(documents),
                )

        except Exception:
            logger.exception("向集合 '%s' 添加文档失败", target_collection)
            raise

    def process_file(self, file_path: str, collection_name: str = None) -> bool:
        """
        处理单个文件：加载、切分、存储

        Args:
            file_path: 文件路径
            collection_name: 集合名称

        Returns:
            处理是否成功
        """
        try:
            logger.info(f"开始处理文件: {file_path}")
            documents = self.load_document(file_path)
            if not documents:
                return False

            split_docs = self.split_documents(documents)
            self.add_documents_to_db(split_docs, collection_name)

            logger.info(f"文件处理完成: {file_path}")
            return True

        except Exception as e:
            logger.error(f"处理文件失败 {file_path}: {e}")
            return False

    def process_csv_data(self, csv_path: str,
                         text_columns: List[str] = None,
                         metadata_columns: List[str] = None) -> bool:
        """
        处理CSV数据文件

        Args:
            csv_path: CSV文件路径
            text_columns: 需要向量化的文本列名列表

        Returns:
            处理是否成功
        """
        try:
            import pandas as pd
            df = pd.read_csv(csv_path, encoding='utf-8')
            logger.info(f"读取CSV文件: {csv_path}, 共 {len(df)} 行数据")
            if text_columns is None or not text_columns:
                object_cols = [c for c in df.columns if df[c].dtype == 'object']
                text_columns = [c for c in object_cols if not str(c).startswith('Unnamed')]

            if metadata_columns is None:
                metadata_columns = [c for c in df.columns if c not in text_columns]

            documents = []
            for idx, row in df.iterrows():
                content_parts = []
                metadata = {"source": csv_path, "row_index": idx}

                for col in text_columns:
                    if pd.notna(row[col]):
                        text = str(row[col]).strip()
                        if text:
                            content_parts.append(f"{col}: {text}")

                for col in metadata_columns:
                    val = row.get(col)
                    if pd.notna(val):
                        metadata[str(col)] = str(val)

                if content_parts:
                    content = "\n".join(content_parts)
                    doc = Document(page_content=content, metadata=metadata)
                    documents.append(doc)

            logger.info(f"构建了 {len(documents)} 个文档")
            split_docs = self.split_documents(documents)
            self.add_documents_to_db(split_docs)

            return True

        except Exception as e:
            logger.error(f"处理CSV数据失败: {e}")
            return False

    def get_embedding(self, texts: List[str]) -> List[List[float]]:
        """使用嵌入模型为一组文本生成嵌入向量"""
        try:
            return self.embeddings.embed_documents(texts)
        except Exception as e:
            logger.error(f"生成嵌入向量失败: {e}")
            raise IngestionError(cause=e) from e

    def search(self, query: str, k: int = 5, filter_expression: str = None, collection_name: Optional[str] = None) -> List[Tuple[Document, float]]:
        """
        相似性搜索

        Args:
            query: 查询文本
            k: 返回结果数量
            filter_expression: Milvus 元数据过滤表达式
            collection_name: 指定要搜索的集合名称（可选）

        Returns:
            (文档, 相似度分数) 列表
        """
        target_collection = collection_name or self.collection_name

        store = self._get_store(target_collection)
        if store is None and utility.has_collection(target_collection):
            try:
                store = self._get_store(target_collection, create=True)
                logger.info("加载集合用于搜索: %s", target_collection)
            except Exception as e:
                logger.error("加载Milvus集合失败: %s", e)
                return []
        if store is None:
            logger.warning("向量数据库未初始化: %s", target_collection)
            return []

        try:
            results = store.similarity_search_with_score(
                query=query,
                k=k,
                expr=filter_expression,
            )
            logger.info(f"搜索查询: '{query}', 返回 {len(results)} 个结果")
            return results

        except Exception:
            logger.exception("搜索失败: %s", target_collection)
            raise

    def get_database_info(self, collection_name: str = None) -> Dict[str, Any]:
        """
        获取数据库信息
        """
        target_collection = collection_name or self.collection_name

        store = self._get_store(target_collection)
        info = {
            "milvus_host": self.milvus_host,
            "milvus_port": self.milvus_port,
            "collection_name": target_collection,
            "is_initialized": store is not None
        }

        try:
            if utility.has_collection(target_collection):
                col = Collection(target_collection)
                col.flush()
                info["document_count"] = col.num_entities
                if store is None:
                    self._get_store(target_collection, create=True)
                    info["is_initialized"] = True
            else:
                info["document_count"] = 0
        except Exception as e:
            logger.error(f"获取Milvus集合信息失败: {e}")
            info["error"] = COLLECTION_STATS_ERROR

        return info

    def clear_database(self, collection_name: str = None) -> bool:
        """删除指定集合（含数据与索引配置）；下次上传会按当前 schema 重建。"""
        target_collection = collection_name or self.collection_name

        try:
            if not utility.has_collection(target_collection):
                return False

            utility.drop_collection(target_collection)
            stores, lock = self._ensure_state()
            with lock:
                stores.pop(target_collection, None)
            logger.info(f"Milvus集合 '{target_collection}' 已被删除")
            return True
        except Exception:
            logger.exception("删除Milvus集合失败: %s", target_collection)
            raise

def main():
    """测试函数"""
    # 确保Milvus服务正在运行
    try:
        connections.connect("default", host="127.0.0.1", port=19530)
        utility.get_collection_stats("agent_rag")
        connections.disconnect("default")
    except Exception as e:
        logger.error("无法连接到Milvus服务，请确保您已通过 docker-compose up -d 启动了Milvus。")
        logger.error(f"错误: {e}")
        return

    # 创建向量数据库管理器
    db_manager = VectorDatabaseManager()

    # 清空现有数据
    print("清空现有数据库...")
    db_manager.clear_database()

    # 处理学科数据CSV文件
    csv_path = "../data.csv"
    if os.path.exists(csv_path):
        print("处理CSV数据...")
        success = db_manager.process_csv_data(csv_path)
        if success:
            print("CSV数据处理成功！")

            # 测试搜索
            print("\n测试搜索功能:")
            results = db_manager.search("示例查询", k=3)
            for i, (doc, score) in enumerate(results):
                print(f"\n结果 {i+1} (相似度: {score:.4f}):")
                print(f"内容: {doc.page_content[:200]}...")
                print(f"元数据: {doc.metadata}")
        else:
            print("CSV数据处理失败！")
    else:
        print(f"未找到数据文件: {csv_path}")

    # 显示数据库信息
    print("\n数据库信息:")
    info = db_manager.get_database_info()
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
