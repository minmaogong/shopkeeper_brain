from dotenv import load_dotenv

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.processor.query_processor.nodes.item_name_confirmed_node import ItemNameConfirmedNode

# 加载环境变量
load_dotenv()

def route_after_item_confirm(state: QueryGraphState) -> bool:
    """商品名称确认后的路由逻辑。

        根据是否已有答案决定是否跳过搜索直接输出。

        Args:
            state: 查询图状态。

        Returns:
            True 表示已有答案需要跳过搜索，False 表示继续搜索流程。
    """
    if state.get("answer"):
        return True

    return False

def create_query_graph() -> CompiledStateGraph:
    """创建查询流程图。

        Returns:
            编译后的 StateGraph 实例。

        流程结构::

            item_name_confirm
                  │
                  ├── (有答案) ──────────────────────────> answer_output
                  │                                            │
                  └── (无答案)                                  │
                       │                                       │
                       v                                       │
                  multi_search                                 │
                       │                                       │
                 ┌─────┼──────────┐                            │
                 │     │          │                            │
                 v     v          v                            │
            embedding  hyde    web_mcp                         │
                 │     │          │                            │
                 └─────┼──────────┘                            │
                       │                                       │
                       v                                       │
                     join                                      │
                       │                                       │
                       v                                       │
                      rrf                                      │
                       │                                       │
                       v                                       │
                    rerank                                     │
                       │                                       │
                       v                                       │
                 answer_output <───────────────────────────────┘
                       │
                       v
                      END
    """

    # 1. 定义LangGraph工作六
    workflow = StateGraph(QueryGraphState)

    # 2. 实例化节点
    nodes = {
        "item_name_confirmed_node": ItemNameConfirmedNode(),
    }

    # 3. 添加节点
    for name, node in nodes.items():
        workflow.add_node(name, node)

    # 4. 设置入口
    workflow.set_entry_point("item_name_confirmed_node")

    # 5. 添加条件边：商品名确认后根据是否有答案路由
    workflow.add_conditional_edges(
        "item_name_confirmed_node",
        route_after_item_confirm,
        path_map={
            False: "multi_search",
            True: "answer_output_node"
        }
    )

    # 6. 多路搜索分发（并行执行）
    # TODO

    # 7. 多路搜索汇合
    # TODO

    # 8. 顺序边
    # TODO

    # 9. 返回可运行的状态
    return workflow.compile()

# 创建全局图实例
query_app = create_query_graph()

if __name__ == '__main__':
    print("=" * 60)
    print("开始测试: 查询流程主图 (main_graph)")
    print("=" * 60)

    # ---- 测试场景 1：商品名明确，走完整 pipeline ----
    print("\n【场景 1】: 商品名明确，走完整 pipeline")
    print("-" * 60)

    mock_state_1 = {
        "original_query": "RS-12 数字万用表如何测量直流电压？",
        "session_id": "test_session_main_graph",
        "task_id": "test_task_001",
        "is_stream": False
    }

    result_1 = query_app.invoke(mock_state_1)

    print(f"\n  【结果】:")
    print(f"  商品名: {result_1.get('item_names')}")
    print(f"  重写查询: {result_1.get('rewritten_query')}")
    answer_1 = result_1.get("answer")
    print(f"  答案: {answer_1[:200]}..." if len(answer_1) > 200 else f"  答案: {answer_1}")

    # ---- 测试场景 2：商品名模糊，被拦截 ----
    print("\n\n【场景 2】: 商品名模糊，被拦截返回选项")
    # print("-" * 60)
    #
    # mock_state_2 = {
    #     "original_query": "万用表怎么测电压？",
    #     "session_id": "test_session_main_graph",
    #     "task_id": "test_task_002",
    #     "is_stream": False,
    # }
    #
    # print(f"  查询: {mock_state_2['original_query']}")
    #
    # result_2 = query_app.invoke(mock_state_2)
    #
    # print(f"\n  【结果】:")
    # print(f"  商品名: {result_2.get('item_names')}")
    # answer_2 = result_2.get("answer", "")
    # print(f"  答案: {answer_2}")
    #
    # print("\n" + "=" * 60)
    # print("全部测试完成")

