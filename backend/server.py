import logging
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask
from flask_cors import CORS

from .api_integration import StartupError, register_vector_routes

# Load environment variables
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

def create_app():
    app = Flask(__name__)
    CORS(app)  # 启用跨域支持，允许前端访问

    # 注册向量数据库路由；依赖不可用时抛 StartupError，不启动半可用服务
    register_vector_routes(app)

    @app.route('/')
    def index():
        return "RAG Backend Service is Running!"

    return app

if __name__ == '__main__':
    # 日志只在进程入口配置一次；load_dotenv 已在模块顶部执行，
    # 因此 backend/.env 里的 LOG_LEVEL 与进程环境变量都按预期生效。
    logging.basicConfig(
        level=os.getenv('LOG_LEVEL', 'INFO').upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )
    try:
        app = create_app()
    except StartupError as exc:
        print(f"启动失败:\n{exc}", file=sys.stderr)
        raise SystemExit(1)

    host = os.getenv('FLASK_HOST', '0.0.0.0')
    port = int(os.getenv('FLASK_PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'

    print("启动 RAG 后端服务...")
    print(f"API 地址: http://{host if host != '0.0.0.0' else 'localhost'}:{port}/api/vector/")
    app.run(host=host, port=port, debug=debug)
