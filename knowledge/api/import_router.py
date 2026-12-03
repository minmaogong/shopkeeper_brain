import os

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware # 跨域中间件
from starlette.staticfiles import StaticFiles

from knowledge.core.paths import get_front_page_dir

# 1. 创建fastapi实例
# 2. 注册路由（将上传请求以及查询导入任务的请求注册到fastapi实例上）
# 3. 利用uvicorn服务器启动fastapi

def create_app() -> FastAPI:
    """
    创建FastAPI实例

    Returns:
        FastAPI实例

    """
    # 1. 实例化
    app = FastAPI(description="掌柜智库导入的应用", version="1.0.0")

    # 2. 跨域配置
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], # <- 和 credentials=True 冲突
        allow_credentials=False, # <- 默认值，可以省略 自定义cookies Authentication tsl客户端证书信息
        allow_methods=["*"], # <- 和 credentials=True 冲突 GET, POST, PUT, DELETE, OPTIONS
        allow_headers=["*"], # <- 和 credentials=True 冲突 自定义的头字段 token content-type:application/json
    )

    # 3. 挂载静态文件（import.html）
    page_dir = get_front_page_dir()

    if page_dir and os.path.exists(page_dir):
        app.mount("/front", StaticFiles(directory=page_dir)) # 挂载静态文件目录到 /front 路径下 StaticFiles: 用于提供静态文件服务

    # 4. 注册路由
    register_router(app)

    # 5. 返回fastapi实例
    return app

def register_router(app: FastAPI):

    @app.get("/")
    def hello_world():
        return {"flag": "success"}

    # 1. 上传请求
    @app.post("/upload")
    def upload_endpoint():
        """
        处理文件的上传
        Returns:

        """

    # 2. 查询上传任务状态的请求
    @app.get("/status")
    def get_task_status_endpoint():
        """
        查询上传任务的状态
        Returns:

        """


if __name__ == '__main__':
    # app: FastAPI实例
    # host: 启动的服务器地址
    # port: 启动的服务器端口
    uvicorn.run(app=create_app(), host="0.0.0.0", port=8000, log_level="info")
