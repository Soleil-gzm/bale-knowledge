"""只负责 HTTP 校验与序列化的 Flask Adapter。"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

from .adapters.auth import require_api_key
from .domain.errors import KnowledgeError
from .services.retrieval import DEFAULT_TOP_K, validate_top_k

if TYPE_CHECKING:
    from .composition import ServiceContainer

env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

vector_bp = Blueprint('vector', __name__, url_prefix='/api/vector')
services: ServiceContainer | None = None

ALLOWED_UPLOAD_EXTENSIONS = {'.txt', '.md', '.pdf', '.csv', '.docx', '.xlsx'}
# 旧版二进制 Office 格式：纯 Python 无法可靠解析，上传层直接拒绝并提示另存。
LEGACY_OFFICE_EXTENSIONS = {'.doc', '.xls'}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# 日志级别/输出由进程入口统一配置；库模块只在 import 时取 logger，不改宿主配置。
logger = logging.getLogger(__name__)


def serialize_hit(hit) -> dict:
    """序列化检索证据，显式暴露可定位字段供调用方引用。"""
    metadata = dict(hit.metadata)
    return {
        "content": hit.content,
        "metadata": metadata,
        "score": hit.score,
        "source": getattr(hit, "source", None) or metadata.get("source"),
        "chunk_id": getattr(hit, "chunk_id", None) or metadata.get("chunk_id"),
        "document_id": getattr(hit, "document_id", None) or metadata.get("document_id"),
        "page": metadata.get("page"),
    }


class StartupError(RuntimeError):
    """启动自检失败：依赖不可用时拒绝启动。

    不属于请求链路的错误类型，不参与 HTTP 状态码映射；由进程入口捕获后
    以非零码退出，避免「服务起来了但所有接口 400」的假成功。
    """


def failure_response(exc: Exception, *, context: str):
    """把服务异常归一化为不泄漏内部细节的 500 JSON。

    五个端点共用这一处，避免「有的端点回显 str(exc)、有的不回显」的口径漂移：
    领域异常保留类别码与安全文案；其余异常统一为 internal_error，
    原始异常只经 logger.exception 写服务端日志。
    """
    if isinstance(exc, KnowledgeError):
        logger.error("%s失败 [%s]: %r", context, exc.code, exc.cause)
        return jsonify({
            'success': False,
            'error': exc.code,
            'message': str(exc),
        }), 500

    logger.exception("%s未预期异常", context)
    return jsonify({
        'success': False,
        'error': KnowledgeError.code,
        'message': KnowledgeError.public_message,
    }), 500


def init_vector_system(
    milvus_host: str = None,
    milvus_port: str = None,
):
    """保留旧初始化入口，具体依赖仅在 composition 中组装。

    失败时抛 :class:StartupError，不再返回 False：调用方（create_app）
    没有能力在缺依赖时提供降级服务，静默继续只会把故障推迟到第一次请求。
    """
    global services

    services = None
    try:
        from .composition import create_services

        services = create_services(
            milvus_host=milvus_host,
            milvus_port=milvus_port,
        )
    except Exception as exc:
        logger.error("知识库应用服务初始化失败: %s", exc)
        raise StartupError(
            "知识库应用服务初始化失败，服务终止启动。\n"
            f"原因: {exc}\n"
            "排查: 1) ollama 是否已启动且 embedding 模型已拉取（OLLAMA_BASE_URL / "
            "OLLAMA_EMBEDDING_MODEL）；2) Milvus 是否可达（MILVUS_DB_PATH 或 "
            "MILVUS_HOST/MILVUS_PORT）；3) 生成端点 LLM_BASE_URL / LLM_MODEL / LLM_API_KEY "
            "是否已按实际推理服务配置（/query 需要，/search 不需要）。"
        ) from exc

    logger.info("知识库应用服务初始化成功")
    return services


@vector_bp.route('/upload_file', methods=['POST'])
@require_api_key
def upload_file():
    """异步上传：校验后立即写临时文件 + 落任务，Worker 后台串行处理。

    响应不再等待入库完成，而是返回 task_id；调用方轮询 /task/<id>。
    """

    if not services:
        return jsonify({'success': False, 'message': '向量系统未初始化'}), 400

    if request.content_length is not None and request.content_length > MAX_UPLOAD_BYTES:
        return jsonify({'success': False, 'message': '文件超过 20 MiB 限制'}), 413

    if 'file' not in request.files:
        return jsonify({'success': False, 'message': '未找到文件部分'}), 400

    file = request.files['file']
    collection_name = request.form.get('collection_name', 'agent_rag')

    if not file.filename:
        return jsonify({'success': False, 'message': '未选择文件'}), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix in LEGACY_OFFICE_EXTENSIONS:
        return jsonify({
            'success': False,
            'message': f'不支持旧版 {suffix} 格式，请另存为 {suffix}x 后上传'
        }), 400
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        return jsonify({'success': False, 'message': '不支持的文件类型'}), 400

    stem = secure_filename(Path(file.filename).stem)
    filename = f"{stem or 'document'}{suffix}"

    try:
        # 临时目录保留：Worker 读盘后自行清理。不再用 with 立即删除。
        upload_dir = tempfile.mkdtemp(prefix='bale_knowledge_')
        file_path = Path(upload_dir) / filename
        file.save(file_path)

        task = services.metadata.create_task(
            namespace=collection_name, file_name=str(file_path)
        )

        return jsonify({
            'success': True,
            'message': f'文件已接收，入库任务排队中: {filename}',
            'task_id': task.id,
            'status': task.status,
        })
    except Exception as exc:
        return failure_response(exc, context="文件入库")


@vector_bp.route('/task/<task_id>', methods=['GET'])
def get_task_status(task_id):
    """查询入库任务状态：pending / processing / completed / failed。"""
    if not services:
        return jsonify({'success': False, 'message': '向量系统未初始化'}), 400

    task = services.metadata.get_task(task_id)
    if task is None:
        return jsonify({'success': False, 'message': f'任务 {task_id} 不存在'}), 404

    return jsonify({
        'success': True,
        'task_id': task.id,
        'status': task.status,
        'chunk_count': task.chunk_count,
        'namespace': task.namespace,
        'error': task.error,
    })


@vector_bp.route('/documents', methods=['GET'])
def list_documents():
    """列出指定命名空间下的文档档案。"""
    if not services:
        return jsonify({'success': False, 'message': '向量系统未初始化'}), 400

    collection_name = request.args.get('collection_name')
    if not collection_name:
        return jsonify({'success': False, 'message': '请提供 collection_name 参数'}), 400

    docs = services.metadata.list_documents(namespace=collection_name)
    return jsonify({
        'success': True,
        'documents': [
            {
                'id': d.id,
                'file_name': d.file_name,
                'chunk_count': d.chunk_count,
                'uploaded_at': d.uploaded_at,
            }
            for d in docs
        ],
    })


@vector_bp.route('/documents/<doc_id>', methods=['DELETE'])
@require_api_key
def delete_document(doc_id):
    """单文档删除：仅标记元数据为 deleted，向量由 Milvus 物理清理另行处理。

    当前 MVP：Milvus 侧暂不按 document_id 精确删向量（需要 schema 支持），
    这里只更新档案状态；集合级 clear 仍走 /clear_collection。
    """
    if not services:
        return jsonify({'success': False, 'message': '向量系统未初始化'}), 400

    deleted = services.metadata.mark_document_deleted(doc_id)
    if not deleted:
        return jsonify({'success': False, 'message': f'文档 {doc_id} 不存在或已删除'}), 404

    return jsonify({
        'success': True,
        'message': f'文档 {doc_id} 已标记删除（向量物理清理待后续 Milvus schema 升级）',
    })


@vector_bp.route('/query', methods=['POST'])
def query_documents():
    """检索并生成回答；失败返回显式错误，不伪装成成功答案。"""

    if not services:
        return jsonify({
            'success': False,
            'message': '向量系统未初始化'
        }), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or 'question' not in data or 'collection_name' not in data:
        return jsonify({
            'success': False,
            'message': '请提供 question 和 collection_name 参数'
        }), 400

    question = data['question']
    collection_name = data['collection_name']
    try:
        k = validate_top_k(data.get('k', DEFAULT_TOP_K))
    except ValueError as exc:
        return jsonify({'success': False, 'message': str(exc)}), 400

    try:
        result = services.generation.answer(
            question,
            top_k=k,
            namespace=collection_name,
            filter_expression=data.get('filter_expression'),
        )
    except Exception as exc:
        return failure_response(exc, context="查询")

    return jsonify({
        'success': True,
        'question': question,
        'answer': result.answer,
        'question_type': result.question_type,
        'sources': [serialize_hit(hit) for hit in result.sources]
    })


@vector_bp.route('/search', methods=['POST'])
def search_similar():
    """相似性搜索"""

    if not services:
        return jsonify({
            'success': False,
            'message': '向量系统未初始化'
        }), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or 'query' not in data or 'collection_name' not in data:
        return jsonify({
            'success': False,
            'message': '请提供 query 和 collection_name 参数'
        }), 400

    query = data['query']
    collection_name = data['collection_name']
    try:
        k = validate_top_k(data.get('k', DEFAULT_TOP_K))
    except ValueError as exc:
        return jsonify({'success': False, 'message': str(exc)}), 400

    try:
        results = services.retrieval.search_sync(
            query,
            top_k=k,
            namespace=collection_name,
            filter_expression=data.get('filter_expression'),
        )
    except Exception as exc:
        return failure_response(exc, context="搜索")

    return jsonify({
        'success': True,
        'query': query,
        'results': [serialize_hit(hit) for hit in results]
    })


@vector_bp.route('/collection_info', methods=['GET'])
def get_collection_info():
    """获取集合信息"""

    if not services:
        return jsonify({
            'success': False,
            'message': '向量系统未初始化'
        }), 400

    collection_name = request.args.get('collection_name')
    if not collection_name:
        return jsonify({
            'success': False,
            'message': '请提供 collection_name 参数'
        }), 400

    try:
        db_info = services.collections.info(collection_name)
    except Exception as exc:
        return failure_response(exc, context="获取集合信息")

    return jsonify({
        'success': True,
        'database_info': db_info
    })


@vector_bp.route('/clear_collection', methods=['POST'])
@require_api_key
def clear_collection():
    """删除指定集合（含数据与索引配置）；下次上传会按当前 schema 重建。"""

    if not services:
        return jsonify({
            'success': False,
            'message': '向量系统未初始化'
        }), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or 'collection_name' not in data:
        return jsonify({
            'success': False,
            'message': '请提供 collection_name 参数'
        }), 400

    collection_name = data['collection_name']

    try:
        cleared = services.collections.clear(collection_name)
    except Exception as exc:
        return failure_response(exc, context="删除集合")

    if not cleared:
        return jsonify({
            'success': False,
            'message': f"集合 '{collection_name}' 不存在"
        }), 404

    return jsonify({
        'success': True,
        'message': f"集合 '{collection_name}' 已删除（下次上传会重建）"
    })


# 错误处理
@vector_bp.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'message': '接口不存在'
    }), 404


@vector_bp.errorhandler(500)
def internal_error(error):
    return jsonify({
        'success': False,
        'error': KnowledgeError.code,
        'message': '服务器内部错误'
    }), 500


def register_vector_routes(app, service_container: ServiceContainer | None = None):
    """注册 Flask 路由，并支持从组合根注入应用服务。

    未注入容器时在此初始化；初始化失败会抛 :class:StartupError，
    由 create_app 的调用方终止进程。
    """
    global services

    if service_container is not None:
        services = service_container
    else:
        with app.app_context():
            init_vector_system()

    app.register_blueprint(vector_bp)
    logger.info("知识库 API 路由已注册")
