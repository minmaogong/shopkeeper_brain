from typing import List, Dict
from pydantic import BaseModel, Field

class UploadResponse(BaseModel):
    """文件上传响应 -- Post /upload 返回"""
    message: str = Field(..., description="响应消息")
    task_id: str = Field(..., description="任务ID")

class TaskStatusResponse(BaseModel):
    """状态任务响应 -- Get /status/{task_id} 返回"""
    status: str = Field(..., description="任务状态")
    done_list: List[str] = Field(..., description="已完成节点列表")
    running_list: List[str] = Field(..., description="正在运行节点列表")
    durations: Dict[str, float] = Field(default={}, description="各节点耗时，单位秒")
