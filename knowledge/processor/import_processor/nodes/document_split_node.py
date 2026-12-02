import json
import logging
import os
import re
from typing import Tuple, List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from knowledge.processor.import_processor.base import BaseNode, setup_logging, T
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.processor.import_processor.exceptions import StateFieldError, ValidationError
from knowledge.processor.import_processor.config import ImportConfig, get_config
from knowledge.utils.markdown_util import MarkdownTableLinearizer

class DocumentSplitNode(BaseNode):
    name = 'document_split_node'

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        文档切分的核心逻辑入口
        Args:
            state:

        Returns:

        """
        # 1. 参数校验
        md_content, file_title, max_content_length, min_content_length = self._validate_state(state, get_config())

        # 2. 切分（一级策略：根据md文档中的标题来切分）多个章节（章节：标题之间的内容）
        sections: List[Dict[str, Any]] = self._split_by_headings(md_content, file_title)

        # 3. 二次切分或者合并
        final_sections = self._split_and_merge(sections, max_content_length, min_content_length)

        # 4. 组装成chunk对象
        final_chunks = self._assemble_chunks(final_sections)

        # 5. 备份（观察）
        self._backup_chunks(state, final_chunks)

        # 6. 更新state (chunks)
        state["chunks"] = final_chunks

        # 7. 返回state
        return state

    def _validate_state(self, state: ImportGraphState, config: ImportConfig) -> Tuple[str, str, int, int]:
        self.log_step("step1", "切分文档的参数校验以及获取...")

        # 1. 获取md_content
        md_content = state.get("md_content")

        # 2. 统一换行符
        if md_content:
            md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        # 3. 获取文件标题
        file_title = state.get("file_title")

        # 4. 校验最大最小值
        if config.max_content_length <= 0 or config.min_content_length <= 0 or config.max_content_length < config.min_content_length:
            raise ValidationError(node_name=self.name, message=f"切片长度参数校验失败")

        return md_content, file_title, config.max_content_length, config.min_content_length

    def _split_by_headings(self, md_content: str, file_title: str) -> List[Dict[str, Any]]:
        """
        parent_title: 封装的原因主要是为了后面短section在合并的时候有一个判断标准（同源：同一个父标题）
        根据标题来切分（# {1,6}都有可能）
        Args:
            md_content: 切分的md
            file_title: 上传文档标题

        Returns:
            List[Dict[str, Any]]: 切分后的多个章节
        """
        in_fence = False # 是否在代码块内
        body_lines = []
        sections: List[Dict[str, Any]] = [] # 最终收集到的章节列表
        current_title = ""
        hierarchy = [""] * 7 # 标题层级栈，用于追踪当前标题的层级关系 长度为7，第一个（0）不用
        current_level = 0

        def _flush() -> List[Dict[str, Any]]:
            """
            打包section
            {
            "body": "收集到的所有行",
            "title": "当前内容的标题",
            "parent_title": "当前内容的父标题（最麻烦）",
            "file_title": "文档的标题（最简单）"
            }
            Returns:

            """

            # 1. 处理内容行
            body="\n".join(body_lines).strip()
            if current_title or body:
                parent_title = ""
                for i in range(current_level-1, 0, -1):
                    if hierarchy[i]:
                        parent_title = hierarchy[i]
                        break

                if not parent_title:
                    parent_title = current_title if current_title else file_title

                sections.append({
                    "body": body,
                    "title": current_title if current_title else file_title, # 当前内容的标题
                    "parent_title": parent_title,  # 需要根据标题层级来确定父标题
                    "file_title": file_title
                })


        # 1. 根据\n切分md_content
        md_lines = md_content.split("\n")
        # 2. 定义正则（正则的规则是从MD中找标题#{1,6 }） . 表示任意字符； * 表示匹配零个或多个前面的字符； + 表示匹配至少一个前面的字符； ():捕获组：两个() 意味着产生3个groups，group(0)是整个匹配的字符串，group(1)是第一个()匹配的内容 #(1)#(6)，group(2)是第二个()匹配的内容 标题的内容。
        heading_re = re.compile(r'^\s*(#{1,6})\s+(.+)') # ^\s 表示匹配行首的空白字符，即要求标题前面可以有空格，但必须在行首。 ^\s* 表示匹配行首的零个或多个空白字符。 (#{1,6}) 表示匹配一个到六个连续的 # 字符，表示 Markdown 中的标题级别。 \s+ 表示匹配一个或多个空白字符，确保标题文本与 # 之间有至少一个空格。 (.+) 表示匹配标题文本，即标题内容，可以是任意字符，至少一个字符。

        # 3. 遍历切分后的md_lines
        for md_line in md_lines:
            # 3.1 检测代码块围栏边界（``` 或 ~~~）
            if md_line.strip().startswith("```") or md_line.strip().startswith("~~~"):
                in_fence = not in_fence

            # 3.2 判断是否为标题（不在代码块内时）
            match = heading_re.match(md_line) if not in_fence else None

            # 3.3 判断是否匹配到标题
            if match: # 匹配到标题
                # 将body_lines中收集到的行封装到section中
                _flush()

                current_title = md_line # md_line = match.group(2) # 当前标题的内容
                level = len(match.group(1)) # 当前标题的层级 （# {1,6}）
                current_level = level
                hierarchy[level] = current_title # 更新当前层级的标题

                for i in range(level+1, 7): # 清空当前层级以下的标题
                    hierarchy[i] = ""

                body_lines = [] # 清空body_lines，准备收集新的内容

            else: # 非标题或者代码块的内容
                body_lines.append(md_line)

        _flush()

        return sections

    def _split_and_merge(self, sections: List[Dict[str, Any]], max_content_length: int, min_content_length: int) -> List[Dict[str, Any]]:
        """
        切分较大章节（section）以及合并较小章节（section）
        Args:
            sections: 所有经过一级切分后的章节
            max_content_length: 最大内容长度（content：title+\n\n+body）如果section中的内容长度超过阈值max_content_length，就需要进行切割，反之不需要切割（）尽量保证不要太多的section进行二次切割
            min_content_length: 最小内容长度：如果section中的内容长度不足阈值min_content_length，就需要对该section进行合并，同源机制合并（section相同的父标题菜合。尽量保证确实比较小的内容才合并，不要把大多数的section都合并了）

        Returns:
            先切后合

        """

        # 1. 切分
        current_sections = []
        for section in sections:
            current_sections.extend(self._split_long_section(section, max_content_length)) # extend() 方法用于在列表末尾一次性追加另一个序列中的多个值（用新列表扩展原来的列表）。与 append() 方法不同，append() 方法只能添加一个元素，而 extend() 方法可以添加多个元素。

        # 2. 合并
        final_sections = self._merge_short_section(current_sections, min_content_length)

        return final_sections

    def _split_long_section(self, section: Dict[str, Any], max_content_length: int) -> List[Dict[str, Any]]:
        """
        切分长的章节内容
        Args:
            section: 当前章节
            max_content_length: 最大长度阈值

        Returns:
            List[Dict[str, Any]]: 切分后的章节列表

        """

        # 1. 获取section对象的属性
        body = section.get("body") # 行内容
        title = section.get("title") # 标题
        parent_title = section.get("parent_title") # 父标题
        file_title = section.get("file_title") # 文件标题

        if "<table>" in body:
            self.logger.info("检测到section中有表格")
            body = MarkdownTableLinearizer.process(body)
            section["body"] = body


        # 2. 判断当前section的内容长度是否超过阈值
        title_prefix = f"{title}\n\n"
        total_length = len(title_prefix) + len(body)
        if total_length <= max_content_length: # 如果当前section的内容长度没有超过阈值，就不需要切分，直接返回当前section
            return [section]

        # 3. 计算 body 可用空间
        body_length = max_content_length - len(title_prefix)
        if body_length <= 0:
            return [section] # 防御性编程：title 本身就超长的极端情况

        # 4. 使用递归切分器切分body内容 pip install langchain_text_splitters
        # 4.1 切分器对象 # chunk_size: chunk块的大小 chunk_overlap: 块与块之间的重叠部分的大小 separators: 分割符列表 【"\n\n", "\n", " ", ""】keep_separator: 是否保留分隔符
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=body_length, # 如果正文内容长度len(body) > body_length，就会被切分成多个块，每个块的长度不超过body_length
            chunk_overlap=0,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " ", ""],
            keep_separator=True
        )

        # 4.2 切分器对象切分
        chunks = text_splitter.split_text(body)

        # 4.3 判断切分后的块数
        if len(chunks) == 1:
            return [section]

        # 4.4 遍历
        sub_sections = []
        for index, chunk in enumerate(chunks):
            sub_sections.append({
                "body": chunk,
                "title": f'{title}_{index+1}',
                "parent_title": parent_title,
                "file_title": file_title
            })

        return sub_sections

    def _merge_short_section(self, current_sections: List[Dict[str, Any]], min_content_length: int) -> List[Dict[str, Any]]:
        """
        合并短的章节内容：
        短章节来源：
        来源1:原本根据一级标题切分之后的内容可能就很短
        来源2:（Langchain递归切分器）二次切分之后可能有很短的内容
        合并策略：
        条件1: section很短，比最小阈值小
        条件2: 同源（父标题相同）
        Args:
            current_sections: Langchain递归切分器切分之后的章节列表
            min_content_length: 最小内容长度阈值

        Returns:
            List[Dict[str, Any]]: 合并后的章节列表

            贪心累加算法
        """

        # 1. 初始化
        current_section = current_sections[0]
        final_sections = []

        # 2. 遍历合并
        for next_section in current_sections[1:]:
            same_parent = (current_section['parent_title'] == next_section['parent_title'])

            if same_parent and len(current_section.get('body')) < min_content_length:
                # 合并body
                current_section['body'] = (
                    current_section.get("body").rstrip() + "\n\n" + next_section.get("body").lstrip() # rstrip()去掉右边的空白字符，lstrip()去掉左边的空白字符
                )
                # 标题回退为父标题
                current_section["title"] = current_section["parent_title"]
            else:
                # 封箱
                final_sections.append(current_section)
                current_section = next_section

        # 最后一个封箱
        final_sections.append(current_section)

        return final_sections

    def _assemble_chunks(self, final_sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        组装最后的chunks
        Args:
            final_sections:

        Returns:

        """
        final_chunks = []
        for section in final_sections:
            title = section.get("title")
            file_title = section.get("file_title")
            parent_title = section.get("parent_title")
            body = section.get("body")
            content = f"{title}\n\n{body}" # 标题注入到内容中

            final_chunks.append({
                "title": title, # 用于检索结果展示
                "file_title": file_title, # 用于溯源：来自哪个文档
                "parent_title": parent_title, # 用于溯源：来自哪个章节
                "content": content # 用于向量嵌入和 LLM 上下文
            })

        self.logger.info(f"最终切割后能够进入到嵌入节点的chunk个数：{len(final_chunks)}")
        return final_chunks

    def _backup_chunks(self, state: ImportGraphState, final_chunks: List[Dict[str, Any]]):
        """
        将切分结果备份到 JSON 文件
        Args:
            state:
            final_chunks:

        Returns:

        """
        local_dir = state.get("file_dir", "")
        if not local_dir:
            return

        try:
            os.makedirs(local_dir, exist_ok=True) # exist_ok=True: 如果目录已经存在，则不会抛出异常
            output_path = os.path.join(local_dir, "chunks.json") # os.path.join() 方法用于将多个路径组合后返回
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(final_chunks, f, ensure_ascii=False, indent=4) # ensure_ascii=False: 保留中文字符，indent=4: 缩进4个空格 json.dump() 方法将 Python 对象编码成 JSON 字符串，并写入文件。json.dumps() 方法将 Python 对象编码成 JSON 字符串，并返回字符串。
        except Exception as e:
            self.logger.error(f"备份失败：{e}")


if __name__ == '__main__':
    setup_logging(level=logging.INFO)

    document_split_node = DocumentSplitNode()

    md_path = r"../temp_dir/万用表的使用/markdown_new.md"

    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()

    init_state = {
        "file_title": "万用表的使用",
        "md_content": md_content,
        "file_dir": r"../temp_dir"
    }
    document_split_node.process(init_state)




