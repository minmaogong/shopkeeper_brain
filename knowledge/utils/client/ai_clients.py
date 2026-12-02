import threading
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv
from langchain_openai import  ChatOpenAI
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from knowledge.utils.client.base import BaseClientManager, logger

load_dotenv()


class AIClients(BaseClientManager):
    """AI 模型类客户端：OpenAI(VLM)"""

    _openai_client: Optional[OpenAI] = None # Optional[OpenAI] = None # 类属性，存储OpenAI客户端实例
    _openai_lock = threading.Lock()

    _openai_llm_client: Optional[ChatOpenAI] = None
    _openai_llm_lock = threading.Lock()

    _bge_m3_client: Optional[BGEM3EmbeddingFunction] = None
    _bge_m3_lock = threading.Lock()

    # ── OpenAI / VLM ──

    @classmethod
    def get_openai(cls) -> OpenAI:
        return cls._get_or_create("_openai_client", cls._openai_lock, cls._create_openai)

    @classmethod
    def _create_openai(cls) -> OpenAI:
        try:
            api_key = cls._require_env("OPENAI_API_KEY")
            base_url = cls._require_env("OPENAI_API_BASE")

            client = OpenAI(api_key=api_key, base_url=base_url)
            logger.info(f"OpenAI 客户端初始化成功 (base_url={base_url})")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"OpenAI 客户端创建失败: {e}")
            raise ConnectionError(f"OpenAI 连接失败: {e}") from e

    # ── OpenAI / LLM ──
    @classmethod
    def get_llm_client(cls, response_format: bool = True) -> ChatOpenAI:
        return cls._get_or_create("_openai_llm_client", cls._openai_llm_lock, lambda: cls._create_llm_client(response_format)) # lambda函数用于延迟传递参数response_format给_create_llm_client方法

    @classmethod
    def _create_llm_client(cls, response_format) -> ChatOpenAI:
        try:
            api_key = cls._require_env("OPENAI_API_KEY")
            base_url = cls._require_env("OPENAI_API_BASE")
            model_name = cls._require_env("LLM_DEFAULT_MODEL")
            temperature = float(cls._require_env("LLM_DEFAULT_TEMPERATURE"))

            model_kwargs = {}
            if response_format:
                model_kwargs["response_format"] = {"type": "json_object"} # 设置响应格式为JSON对象

            llm_client = ChatOpenAI(
                model=model_name,
                temperature=temperature, # 温度参数，控制生成文本的随机性，范围为0到1，值越高，生成的文本越随机
                api_key=api_key,
                base_url=base_url,
                model_kwargs=model_kwargs
            )

            logger.info(f"ChatOpenAI 客户端初始化成功 (base_url={base_url})")
            return llm_client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"ChatOpenAI 客户端创建失败: {e}")
            raise ConnectionError(f"ChatOpenAI 连接失败: {e}") from e

    # ── BAAI / BGE ──

    @classmethod
    def get_bge_m3_client(cls) -> BGEM3EmbeddingFunction:
        return cls._get_or_create("_bge_m3_client", cls._bge_m3_lock, cls._create_bge_m3_client)

    @classmethod
    def _create_bge_m3_client(cls) -> BGEM3EmbeddingFunction:
        try:
            model_name = cls._require_env("BGE_M3_PATH")
            device = cls._require_env("BGE_DEVICE")
            use_fp16_str = cls._require_env("BGE_FP16")
            use_fp16 = use_fp16_str.lower() in ("true", "1")
            bge_m3_ef = BGEM3EmbeddingFunction(model_name=model_name, device=device, use_fp16=use_fp16)
            logger.info(f"BGE_M3嵌入模型客户端初始化成功 ")
            return bge_m3_ef

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"BGE_M3嵌入模型客户端创建失败: {e}")
            raise ConnectionError(f"BGE_M3嵌入模型客户端创建失败: {e}") from e


if __name__ == '__main__':
    llm_client: ChatOpenAI = AIClients.get_llm_client(response_format=True)

    llm_response = llm_client.invoke("请你给我讲一个笑话，要求输出格式是一个json")

    llm_result = llm_response.content

    import json

    result = json.loads(llm_result)

    print(result)
