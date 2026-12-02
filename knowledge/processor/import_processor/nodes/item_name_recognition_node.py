from typing import List, Tuple, Dict, Any, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import MilvusClient, DataType, CollectionSchema
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from knowledge.processor.import_processor.base import BaseNode, setup_logging, T
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.processor.import_processor.exceptions import ValidationError, StateFieldError, LLMError
from knowledge.processor.import_processor.config import get_config, ImportConfig
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.prompts.import_prompt import ITEM_NAME_SYSTEM_PROMPT, ITEM_NAME_USER_PROMPT_TEMPLATE

class ItemNameRecognitionNode(BaseNode):
    name = "item_name_recognition_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        主要职责：
        1. 负责利用LLM提取商品名的具体型号（名）
        2. 嵌入商品具体型号（名）
        3. 存储到Milvus中(MySQL: 模糊查询的时候不会考虑语义)
        Args:
            state:

        Returns:

        """

        # 1. 参数校验
        file_title, chunks, item_name_chunk_k, item_name_chunk_size = self._invalidate_state(state)

        # 2. 构建上下文
        item_name_context = self._prepare_llm_context(chunks, item_name_chunk_k)

        # 3. 调用LLM模型 提取商品名
        item_name = self._recognition_item_name(item_name_context, file_title)

        # 4. 向量化（嵌入模型：1.OpenAIEmbedding(OpenAI) 2.文本嵌入模型（text-embedding-v(x)）(灵积服务平台：dashscope，由阿里云百炼提供，属于Qwen3-Embedding系列) 3.bge(bge-m3, 支持混合向量【稠密（适合语义、相似性匹配）、稀疏（适合精确匹配）】)）
        dense_vector, sparse_vector = self._embedding_item_name(item_name)

        # 5. 入库
        self._insert_milvus(dense_vector, sparse_vector, file_title, item_name)

        # 6. 回填(更新LLM提取到的item_name)
        self._fill_item_name(state, chunks, item_name)

        return state

    def _invalidate_state(self, state: ImportGraphState) -> Tuple[str, List[Dict[str, Any]], int ,int]:
        """

        Args:
            state:

        Returns:

        """

        # 1. 获取文档标题(商品具体型号（名）兜底)
        file_title = state.get("file_title")

        # 2. 判断文档标题
        if not file_title:
            raise StateFieldError(node_name=self.name, expected_type=str, field_name="file_title")

        # 3. 获取chunks（供LLM作为上下文信息）
        chunks = state.get("chunks")

        # 4. 判断chunks
        if not chunks or not isinstance(chunks, list):
            raise StateFieldError(node_name=self.name, expected_type=list, field_name="chunks")

        # 5. 获取item_name_chunk_k 以及 item_name_chunk_size
        item_name_chunk_k = get_config().item_name_chunk_k
        item_name_chunk_size = get_config().item_name_chunk_size

        if not item_name_chunk_k or item_name_chunk_k <= 0:
            raise ValidationError(message="商品名识别的辅助切片数不合法")

        if not item_name_chunk_size or item_name_chunk_size <= 0:
            raise ValidationError(message="商品名识别的辅助切片长度不合法")

        # 6. 返回
        return file_title, chunks, item_name_chunk_k, item_name_chunk_size

    def _prepare_llm_context(self, chunks: List[Dict[str, Any]], item_name_chunk_k: int) -> str:
        """
        准备商品名识别的上下文
        Args:
            chunks: 改文档的所有切块
            item_name_chunk_k:准备使用的块数

        Returns:
            上下文信息
        """
        # 1. 遍历
        final_context = []
        for index, chunk in enumerate(chunks[:item_name_chunk_k]): # 只取前k个切片，一般来说，前k个切片的内容是能包含商品的基本信息
            # 1.1 不是字典类型， 直接过滤掉该块
            if not isinstance(chunk, dict):
                continue

            # 1.2 获取chunk的content
            content = chunk.get("content")

            splice_context = f"【切片】- {index} - {content}"

            final_context.append(splice_context)

        return "\n".join(final_context)

    def _recognition_item_name(self, item_name_context: str, file_title: str) -> str:
        # 1. 调用LLM客户端
        try:
            llm_client: ChatOpenAI = AIClients.get_llm_client(response_format=False)
        except ConnectionError as e:
            self.logger.error(f"LLM客户端获取失败: {e}")
            raise LLMError(message=f"LLM客户端获取失败: {e}")

        # 2.1 获取商品名识别的llm系统提示词
        system_prompt = ITEM_NAME_SYSTEM_PROMPT

        #2.2 获取商品名识别的llm用户提示词
        user_prompt = ITEM_NAME_USER_PROMPT_TEMPLATE.format(file_title=file_title, context=item_name_context)

        try:
            # 3. 调用LLM模型 返回的是AIMessage对象
            llm_response = llm_client.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])

            # 4. 获取AI回复的具体内容
            llm_result = llm_response.content.strip("") # 去掉首尾的空格和换行符
            if not llm_result or llm_result == "UNKNOWN":
                self.logger.error(f"LLM提取商品名失败，返回结果为空或UNKNOWN，降级使用文档标题作为商品名: {file_title}")
                return file_title
            self.logger.info(f"LLM为文档：{file_title} 提取的商品名为: {llm_result}")
            return llm_result
        except Exception as e:
            self.logger.error(f"LLM提取商品名失败: {e}，降级使用文档标题作为商品名: {file_title}")
            return file_title

    def _embedding_item_name(self, item_name: str)-> Tuple[Optional[List], Optional[Dict[str, Any]]]:
        """
        商品名嵌入
        Args:
            item_name:

        Returns:
            返回稠密向量和稀疏向量
            稀疏向量是一个字典，{token_id: 权重}
        """

        # 1. 获取到嵌入模型
        try:
            bge_m3_client:BGEM3EmbeddingFunction = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f"嵌入模型客户端获取失败: {e}")
            return None, None

        try:
            # 2. 计算稠密和稀疏向量
            vector_result = bge_m3_client.encode_documents(documents=[item_name])

            # 3. 解析稠密向量和稀疏向量
            # 3.1 获取稠密向量
            dense_vector = vector_result.get("dense")[0].tolist()
            # 3.2 获取稀疏向量矩阵csr(解开)
            sparse_csr = vector_result.get("sparse")
            # 3.2.1 获取行索引
            start_index = sparse_csr.indptr[0]
            end_index = sparse_csr.indptr[1]
            # 3.2.2 获取token_id
            token_id = sparse_csr.indices[start_index:end_index].tolist()
            # 3.2.3 获取权重weight
            weight = sparse_csr.data[start_index:end_index].tolist()
            # 3.2.4 构建稀疏向量字典{token_id: 权重}
            sparse_vector = dict(zip(token_id, weight))

            self.logger.info(f"计算出来的稠密向量的维度是: {len(dense_vector)}")

            return dense_vector, sparse_vector
        except Exception as e:
            self.logger.error(f"BGE-M3嵌入模型计算{item_name}向量失败，原因: {e}")
            return None, None

    def _insert_milvus(self, dense_vector: List, sparse_vector: Dict[str, Any], file_title: str, item_name: str):
        """
        将LLM提取的商品名的稠密向量和稀疏向量插入到Milvus中
        row行记录{"dense_vector": [], "sparse_vector": {}, "file_title: "", "item_name": ""}
        Args:
            dense_vector: 商品名的稠密向量
            sparse_vector: 商品名的稀疏向量
            file_title: 文档标题
            item_name: 商品名

        Returns:

        """
        # 1. 判断稠密向量和稀疏向量是否都存在
        if not dense_vector or not sparse_vector:
            return

        # 2. 获取Milvus客户端
        try:
            milvus_client: MilvusClient = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f"Milvus客户端获取失败: {e}")
            return

        # 3. Milvus三大核心概念（集合：Collection[1.集合名 2.约束：schema 3.索引]）
        # 3.1 集合名：表名，类似于归纳数据的容器
        # 3.2 约束：字段的长度、字段的类型、字段是否唯一、字段是否可以为空等
        # 3.3 索引：类似于数据库的索引，方便快速检索数据，Milvus支持多种索引类型，如IVF_FLAT、IVF_SQ8、HNSW等
        # 索引：本质就是算法（图，树，hash..），目的：提高检索【查询】效率。milvus中不管稠密向量索引还是稀疏向量索引都是为了能够快速找到和问题相似的向量。
        # 使用Milvus的流程：1:创建集合（约束、索引） 2：插入数据 3:查询/检索

        # 4. 获取集合名字
        item_name_collection_name = self.config.item_name_collection

        try:
            # 5.创建Milvus集合(幂等性校验)
            if not milvus_client.has_collection(item_name_collection_name):
                self._create_item_name_collection(item_name_collection_name, milvus_client)

            # 6. 构建数据行
            item_name_data_row = {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector
            }

            # 7. 插入数据
            inserted_result = milvus_client.insert(collection_name=item_name_collection_name, data=[item_name_data_row])
            self.logger.info(f"插入的结果：{inserted_result}, 主键值：{inserted_result.get("ids")}")
        except Exception as e:
            self.logger.error(f"Milvus插入{item_name}向量失败，原因: {e}")
            return


    def _create_item_name_collection(self, item_name_collection_name: str, milvus_client: MilvusClient):
        """
        创建商品名集合
        Args:
            item_name_collection_name: 集合的名字
            milvus_client: milvus客户端

        Returns:

        """

        # 1. 创建schema约束
        schema: CollectionSchema = milvus_client.create_schema()
        # 1.1 创建主键字段的约束
        schema.add_field(field_name="pk", datatype=DataType.VARCHAR, is_primary=True, auto_id=True, max_length=10)
        # 1.2 创建标量字段的约束
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
        # 1.3 创建向量字段的约束
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # 2. 创建索引(标量字段建立索引 向量字段建立索引)
        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX", # 稠密向量索引类型一般使用HNSW或者IVF，AUTOINDEX是Milvus的自动索引类型，会根据数据量和向量维度自动选择最合适的索引类型。如果数据量大，内存充足，可以使用HNSW索引类型；如果数据量小，比如小于100w条，就可以使用IVF。IVF是暴力遍历，所以精度高，速度慢；HNSW是近似最近邻搜索，速度快，精度略低。HNSW分层可导航小世界，利用了分层和图机构的特性，在大数据量的情况下，搜索速度快
            metric_type="COSINE" # 度量类型，COSINE是余弦相似度，L2是欧几里得距离，IP是内积。一般来说，稠密向量使用COSINE或者L2，稀疏向量使用IP。因为Milvus计算出来的稠密向量已经进行了归一化，所以度量类型选择COSINE或者IP效果以牙膏，但是如果使用别的方式计算出来的稠密向量没有经过归一化处理，那么COSINE和IP就不相等
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX", # 稀疏向量一般使用稀疏倒排索引类型
            metric_type="IP" # 稀疏向量度量类型优先选择IP，因为稀疏向量的特点是大部分维度都是0，只有少数维度有值，所以使用IP可以更好地衡量向量之间的相似性
        )


        # 3. 创建集合
        milvus_client.create_collection(
            collection_name=item_name_collection_name,
            schema=schema,
            index_params=index_params
        )

        self.logger.info(f"创建{item_name_collection_name}集合成功")

    def _fill_item_name(self, state: ImportGraphState, chunks: List[Dict], item_name: str):
        """
        回填item_name
        位置一：回填chunk 方便下游模型使用
        位置二：回填state 方便其他节点使用
        Args:
            chunks:
            item_name:

        Returns:

        """

        # 1. 更新chunk的item_name
        for chunk in chunks:
            chunk["item_name"] = item_name

        # 2. 更新state的item_name
        state["item_name"] = item_name

if __name__ == '__main__':
    import json
    setup_logging()

    # 1. 读取chunks.json
    chunks_json_path = r"../temp_dir/chunks.json"
    with open(chunks_json_path, 'r', encoding='utf-8') as f:
        chunk_content = json.load(f)

    # 2. 构建state
    state = {
        "file_title": "万用表的使用",
        "chunks": chunk_content
    }

    # 3. 实例化节点
    node = ItemNameRecognitionNode()

    # 4. 调用process
    result = node.process(state)

    # 5. 输出结果
    print("提取的商品名:", result.get("item_name"))
    print(f"chunks数量：{len(result.get('chunks', []))}")
    print(f"首个chunk是否含item_name：{'item_name' in result["chunks"][0]}")


    with open(chunks_json_path, "w", encoding="utf-8") as f:
        json.dump(result["chunks"], f, ensure_ascii=False, indent=4)

    print(f"chunks已更新，结果已保存至: {chunks_json_path}")
