from typing import List

from pymilvus.model.hybrid import BGEM3EmbeddingFunction

def generate_bge_m3_hybrid_vectors(model: BGEM3EmbeddingFunction, embedding_documents: List[str]):
    """
    为文本生成混合向量嵌入（稠密+稀疏）
    Args:
        model: BGE-M3嵌入模型
        embedding_documents: 要生成嵌入的文本列表

    Returns:
        {"dense": [...], "sparse": [...]}
    Raise:
        ValueError: 输入参数无效
        RuntimeError: 嵌入生成失败

    """
    # 1. 参数校验
    if not embedding_documents:
        raise ValueError(f"embedding_documents 不能为空")

    if not all(isinstance(doc, str) and doc.strip() for doc in embedding_documents):
        raise ValueError(f"embedding_documents 中存在无效元素（空字符串或非字符串类型）")

    # 2. 生成嵌入
    try:
        embedding_result = model.encode_documents(embedding_documents)
    except Exception as e:
        raise RuntimeError(f"BGE-M3 嵌入生成失败: {e}") from e # from e 保留原始异常上下文

    # 3. 校验嵌入结果
    if 'dense' not in embedding_result or 'sparse' not in embedding_result:
        raise RuntimeError(f"嵌入结果缺少必要字段，实际返回：{list(embedding_result.keys())}")

    # 5. 解析稀疏向量（CSR 矩阵 -> dict）
    try:
        processed_sparse = []
        csr_array = embedding_result['sparse']  # 稀疏矩阵的CSR表示

        for index in range(len(embedding_documents)):
            start_index = csr_array.indptr[index]
            end_index = csr_array.indices[index+1]
            token_ids = csr_array.indices[start_index:end_index].tolist()
            weights = csr_array.data[start_index:end_index].tolist()
            processed_sparse.append(dict(zip(token_ids, weights)))  # 将token_ids和weights打包成元组，然后转换为字典
    except (IndexError, AttributeError) as e:
        raise RuntimeError(f"稀疏向量解析失败（CSR 矩阵结构异常）： {e}") from e

    # 6. 返回
    return {
        "dense": [den.tolist() for den in embedding_result['dense']],
        "sparse": processed_sparse
    }
