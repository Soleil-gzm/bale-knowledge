"""可选 API 密钥认证：默认关闭，显式启用。

设计选择：
- 不引入 Session/JWT/数据库。当前项目定位是本地知识库实验，
  共享密钥头（X-API-Key）足够防止裸奔。
- 默认行为不变：未设置 API_KEY 时装饰器直接放行，本地开发无感。
- 只保护写操作（upload / clear / delete）；读操作（search / query）不拦。
"""

from __future__ import annotations

import logging
import os
from functools import wraps

from flask import jsonify, request

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"


def require_api_key(view):
    """写操作装饰器：配置了 API_KEY 时校验请求头，未配置时放行。"""

    @wraps(view)
    def wrapper(*args, **kwargs):
        expected = os.getenv("API_KEY", "").strip()
        if not expected:
            # 未配置：保持原有行为，避免本地开发被阻断。
            return view(*args, **kwargs)

        provided = request.headers.get(API_KEY_HEADER, "").strip()
        if not provided:
            logger.warning("缺少 %s 头，路径 %s", API_KEY_HEADER, request.path)
            return jsonify({"success": False, "message": "unauthorized: missing API key"}), 401
        if provided != expected:
            logger.warning("API key 不匹配，路径 %s", request.path)
            return jsonify({"success": False, "message": "unauthorized: invalid API key"}), 401

        return view(*args, **kwargs)

    return wrapper
