import os

import uvicorn
from fastapi import FastAPI, UploadFile, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware # 跨域中间件
from starlette.staticfiles import StaticFiles

from knowledge.core.paths import get_front_page_dir
from knowledge.schema.upload_schema import UploadResponse, TaskStatusResponse
from knowledge.service.upload_service import UploadService
from knowledge.core.deps import get_upload_file_service
from knowledge.utils.task_util import get_task_info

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
    @app.post("/upload", response_model=UploadResponse)
    def upload_endpoint(
            file: UploadFile,
            background_tasks: BackgroundTasks, # 后台任务管理器
            upload_service: UploadService = Depends(get_upload_file_service) # 依赖注入：获取UploadService实例
    ):
        """
        处理文件的上传
        上传文件的原始名字：万用表的使用.pdf
        Returns:

        """
        # 1. 将床上的文件写入本地临时目录以及远程MinIO中
        task_id, import_file_path, file_dir = upload_service.process_upload_file(file)

        # 2. 运行整个导入的图谱（耗时：节点多【pdf解析很慢】）后台任务慢慢做
        background_tasks.add_task(upload_service.run_import_graph, task_id, import_file_path, file_dir)

        # 3. 返回上传后的响应（数据模型）
        return UploadResponse(task_id=task_id, message=f"{file.filename} 上传成功")

    # 2. 查询上传任务状态的请求
    @app.get("/status/{task_id}")
    def get_task_status_endpoint(task_id: str):
        """
        查询上传任务: 前端会轮询的调用查询上传任务状态的接口。（1.5s轮询一次）
        # 轮询： 1.性能 2.实时性
        # 1.5s--->实时性一般、性能相比极短的时间内轮询高很多。（节点很耗时）
        #
        Returns:

        """

        task_info = get_task_info(task_id=task_id)

        return TaskStatusResponse(**task_info)


if __name__ == '__main__':
    # app: FastAPI实例
    # host: 启动的服务器地址
    # port: 启动的服务器端口
    uvicorn.run(app=create_app(), host="0.0.0.0", port=8000, log_level="info")
