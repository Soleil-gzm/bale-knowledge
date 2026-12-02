"""词法检索共享契约：Milvus 原生 BM25 的 analyzer、索引与融合参数。

评测后端与未来的生产网关都从这里读取，避免「评测一套分词、线上一套分词」。

注意：milvus-lite 不支持 ``{"type": "chinese"}`` 快捷写法，也不实现
``run_analyzer``；显式指定 jieba tokenizer 在本地库与 Standalone 上都可用。
"""

BM25_ANALYZER_PARAMS = {"tokenizer": "jieba", "filter": ["lowercase"]}
BM25_INDEX_TYPE = "SPARSE_INVERTED_INDEX"
BM25_METRIC_TYPE = "BM25"
DENSE_METRIC_TYPE = "COSINE"
RRF_K = 60
