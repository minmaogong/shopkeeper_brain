from dotenv import load_dotenv
import os

from modelscope import snapshot_download

load_dotenv()


local_dir = snapshot_download(model_id="BAAI/bge-m3", local_dir=os.getenv("BGE_M3_PATH"))

print(local_dir)

"""

bge-m3 原生的嵌入模型【使用起来麻烦一点】计算---存储到其他向量数据库中
milvus 集成了特别多的模型（bge-m3嵌入模型），使用更简单
"""
