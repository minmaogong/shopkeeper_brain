from pymilvus.model.hybrid import BGEM3EmbeddingFunction

# bge-m3 嵌入模型默认输出的稠密向量维度是1024
bge_m3_embedding_function = BGEM3EmbeddingFunction(
    model_name="/Users/gongmaomin/Desktop/docs/ai_models/modelscope_cache/models/BAAI/bge-m3",  # 本地输入模型路径，远端模型使用模型ID（如：BAAI/bge-m3）
    device="mps",  # 运行设备 如果是GPU设备，使用cuda:0、cuda:1等；如果是CPU设备，使用cpu；如果是苹果M系列芯片，使用mps
    use_fp16=True # 是否使用半精度 如果是GPU设备，建议使用半精度（True），如果是CPU设备，建议使用单精度（False）；如果是苹果M系列芯片，建议使用半精度（True）半精度会减少显存占用，提升推理速度，但可能会略微影响精度
)


# 嵌入对象 （query or document）

vector_result = bge_m3_embedding_function.encode_queries(queries=["我是中国人"]) # 用户问题嵌入

# 1. 稠密向量
print(vector_result.get("dense")[0].tolist())

# 2. 稀疏向量(token_id: 权重) ----> {"token_id": "权重", "token_id": "权重", "token_id": "权重"} ----> Milvus用的稀疏向量的结构必须是一个字典且key:必须是token_id，value:必须是权重
sparse_array = vector_result.get("sparse")
print(sparse_array)

# bge_m3_embedding_function.encode_documents(documents=["如何申请退货？"]) # 文档内容嵌入
