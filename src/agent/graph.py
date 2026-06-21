"""
Agent 状态图定义

使用 LangGraph 构建 ResearchFlow Agent 的工作流：
START -> Planner -> Retriever -> Reader -> Writer -> Evaluator -> Memory -> END
"""

import logging
from typing import Any

from langgraph.graph import StateGraph, END

from src.agent.state import ResearchState
from src.agent.nodes import (
    planner_node,
    retriever_node,
    reader_node,
    writer_node,
    evaluator_node,
    memory_node,
)

logger = logging.getLogger(__name__)


def build_research_graph():
    """构建 ResearchFlow Agent 的状态图。

    工作流：
        START → Planner → Retriever → Reader → Writer → Evaluator → Memory → END

    Returns:
        编译后的 StateGraph，可调用 .invoke(state) 执行
    """
    graph = StateGraph(ResearchState)

    # 注册节点
    graph.add_node("planner", planner_node)       # type: ignore[arg-type]
    graph.add_node("retriever", retriever_node)    # type: ignore[arg-type]
    graph.add_node("reader", reader_node)          # type: ignore[arg-type]
    graph.add_node("writer", writer_node)          # type: ignore[arg-type]
    graph.add_node("evaluator", evaluator_node)    # type: ignore[arg-type]
    graph.add_node("memory", memory_node)          # type: ignore[arg-type]

    # 设置入口
    graph.set_entry_point("planner")

    # 设置边：链式工作流
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "reader")
    graph.add_edge("reader", "writer")
    graph.add_edge("writer", "evaluator")
    graph.add_edge("evaluator", "memory")
    graph.add_edge("memory", END)

    logger.info("ResearchGraph 构建完成")
    return graph.compile()


def run_agent(user_query: str) -> dict[str, Any]:
    """运行 ResearchFlow Agent 处理用户查询。

    Args:
        user_query: 用户输入的问题或指令

    Returns:
        包含 final_answer, citations, evaluation, memory, task_type 等字段的字典

    Raises:
        ValueError: 如果 API Key 未配置
    """
    logger.info(f"运行 Agent: {user_query[:100]}...")
    graph = build_research_graph()

    initial_state: ResearchState = {
        "user_query": user_query,
        "task_type": "",
        "retrieved_docs": [],
        "memory": {},
        "draft_answer": "",
        "final_answer": "",
        "citations": [],
        "evaluation": {},
        "messages": [],
        "error": "",
    }

    result = graph.invoke(initial_state)  # type: ignore[arg-type]

    return {
        "final_answer": result.get("final_answer", ""),
        "citations": result.get("citations", []),
        "evaluation": result.get("evaluation", {}),
        "memory": result.get("memory", {}),
        "task_type": result.get("task_type", "qa"),
        "error": result.get("error", ""),
    }
