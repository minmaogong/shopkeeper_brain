import os.path
import shutil
import time
import uuid
from typing import Tuple
import os
from datetime import datetime
import logging

from fastapi import UploadFile

from knowledge.core.paths import get_local_base_dir
from knowledge.processor.import_processor.exceptions import FileProcessingError
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.processor.import_processor.main_graph import import_app
from knowledge.utils.task_util import update_task_status, TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, add_running_task, add_done_task, add_node_duration

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UploadService:

    def get_base_dir(self) -> str:
        return os.path.join(get_local_base_dir(), datetime.now().strftime("%Y%m%d"))

    """
    处理文件上传相关的逻辑
    """

    def run_import_graph(self, task_id: str, import_file_path: str, file_dir: str):
        """
        运行整个图谱的流程
        Args:
            task_id:
            import_file_path:
            file_dir:

        Returns:

        """

        # 1. 更新任务状态为processing
        update_task_status(task_id, TASK_STATUS_PROCESSING)

        # 2. 定义运行graph流程的状态
        graph_state = {
            "task_id": task_id,
            "import_file_path": import_file_path,
            "file_dir": file_dir,
        }

        # 3. stream: 迭代整个graph图状态可以得到每一个节点的事件（节点的名字以及节点操作完state之后的新状态）
        try:
            for event in import_app.stream(graph_state):
                for key, value in event.items():
                    logger.info(f"当前正在执行的节点--->{key}")

            update_task_status(task_id, TASK_STATUS_COMPLETED)
        except Exception as e:
            update_task_status(task_id, TASK_STATUS_FAILED)
            logger.error(f"任务 {task_id} 执行失败: {e}")



    def process_upload_file(self, file: UploadFile) -> Tuple[str, str, str]:
        """
        处理文件上传

        1. 将上传的文件存储到本地临时目录（主要为了做中转）
        2. 将上传的文件存储到远程minio（主要持久化）
        3. 将file_dir/ import_file_path /task_id 返回
        Args:
            file:

        Returns:

        """

        # 1. 生成任务id
        task_id = str(uuid.uuid4().hex[:8]) # 真正的随机 获得一个8位的随机字符串
        add_running_task(task_id, "upload_file")

        start_time = time.time()

        # 2. 生成日期目录并且将日期目录和临时目录拼接到一起
        base_file_dir = self.get_base_dir()

        # 3. 构建文档归属目录
        file_dir = os.path.join(base_file_dir, task_id)

        # 4. 保存文件到临时目录
        import_file_path = self.save_upload_file_to_local(file_dir, file)

        # 5. 保存文件到minio中
        self.save_upload_file_to_minio(import_file_path, file.filename)

        add_done_task(task_id, "upload_file")

        end_time = time.time()
        add_node_duration(task_id, "upload_file", end_time - start_time)
        # 6. 返回任务id、导入文件的路径、文件归属目录 图谱的信息
        return task_id, import_file_path, file_dir

    def save_upload_file_to_local(self, file_dir: str, file: UploadFile) -> str:
        """
        保存文件到临时目录
        Args:
            file_dir: 保存文件的本地目录
            file: 文件上传对象

        Returns:

        """
        # 1. 创建文件的归属目录
        os.makedirs(file_dir, exist_ok=True)

        # 2. 构建导入文件的路径
        import_file_path= os.path.join(file_dir, file.filename)

        try:
            # 3. 写入
            with open(import_file_path, "wb") as f:
                shutil.copyfileobj(file.file, f) # shutil.copyfileobj: 将文件对象的内容复制到另一个文件对象中，不同的操作系统以及不同python版本都可以分批次的写入
        except IOError as e:
            logger.info(f"{file.filename} 文件写入临时目录失败: {e}")
            raise FileProcessingError(message=f"{file.filename} 文件写入临时目录失败: {e}")

        # 4. 返回导入文件的路径
        return import_file_path

    def save_upload_file_to_minio(self, import_file_path: str, filename: str):
        """

        Args:
            import_file_path: 上传文件的本地路径
            filename: 上传文件的原始名字

        Returns:

        """

        # 1. 获取minio客户端
        try:
            minio_client = StorageClients.get_minio_client()
        except ConnectionError as e:
            logger.error(f"获取MinIO客户端失败: {e}")
            return


        # 2. 获取minio相关信息
        bucket_name = os.getenv("MINIO_BUCKET_NAME")
        object_name = f"origin_files/{datetime.now().strftime('%Y%m%d')}/{filename}"  # 将文件存储在MinIO中的路径，按日期归档

        # 2. 上传
        try:
            minio_client.fput_object(bucket_name=bucket_name, object_name=object_name, file_path=import_file_path)
        except Exception as e:
            logger.error(f"{filename} 文件上传到minio失败 : {e}")
