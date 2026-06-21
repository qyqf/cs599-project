"""
Agent 状态定义

使用 TypedDict 定义 LangGraph 中 ResearchState 的字段，
确保类型安全且与 LangGraph 兼容。
"""

from typing import TypedDict, Annotated, Sequence
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class Citation(TypedDict, total=False):
    """引用来源结构"""
    source_file: str
    chunk_id: int
    content_preview: str


class ResearchState(TypedDict, total=False):
    """
    ResearchFlow Agent 全局状态

    字段说明：
        user_query (str): 用户输入的原始问题
        task_type (str): Planner 节点判定的任务类型
            - qa: 知识库问答
            - summarize: 单篇论文精读
            - compare: 多论文对比
            - report: 生成研究报告
            - memory_update: 更新用户研究偏好
        retrieved_docs (list[dict]): Retriever 节点检索到的文档列表
        memory (dict): 用户研究偏好记忆
        draft_answer (str): Writer 节点生成的草稿回答
        final_answer (str): 最终回答（格式化为 Markdown）
        citations (list[Citation]): 引用来源列表
        evaluation (dict): Evaluator 节点的评估结果
        messages (list): LangGraph 消息历史
        error (str): 错误信息（如果有）
    """
    user_query: str
    task_type: str
    retrieved_docs: list[dict]
    memory: dict
    draft_answer: str
    final_answer: str
    citations: list[Citation]
    evaluation: dict
    messages: Annotated[Sequence[BaseMessage], add_messages]
    error: str
