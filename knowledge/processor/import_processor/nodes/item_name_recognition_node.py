from typing import List, Tuple, Dict, Any

from knowledge.processor.import_processor.base import BaseNode, setup_logging, T
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.processor.import_processor.exceptions import ValidationError, StateFieldError
from knowledge.processor.import_processor.config import get_config, ImportConfig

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

        # 3. 调用LLM模型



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







