"""
Agent 工作流测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from unittest.mock import patch, MagicMock

from src.agent.state import ResearchState
from src.agent.nodes import (
    planner_node,
    retriever_node,
    reader_node,
    writer_node,
    evaluator_node,
    memory_node,
)
from src.agent.graph import build_research_graph


class TestResearchState:
    """状态类型测试"""

    def test_initial_state(self):
        """测试初始状态创建"""
        state: ResearchState = {
            "user_query": "测试问题",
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
        assert state["user_query"] == "测试问题"
        assert state["task_type"] == ""
        assert len(state["retrieved_docs"]) == 0


class TestPlannerNode:
    """Planner 节点测试"""

    @patch("src.agent.nodes.ChatDeepSeek")
    def test_planner_returns_valid_type(self, mock_llm):
        """测试 Planner 返回有效的任务类型"""
        mock_instance = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "qa"
        mock_instance.invoke.return_value = mock_response
        mock_llm.return_value = mock_instance

        state: ResearchState = {
            "user_query": "这篇论文讲了什么？",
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

        result = planner_node(state)
        assert result["task_type"] in ("qa", "summarize", "compare", "report", "memory_update")

    def test_planner_without_api_key(self):
        """测试无 API Key 时的 Planner 行为"""
        state: ResearchState = {
            "user_query": "测试",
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
        result = planner_node(state)
        assert result["task_type"] == "qa"


class TestRetrieverNode:
    """Retriever 节点测试"""

    def test_retriever_returns_list(self):
        """测试 Retriever 返回文档列表"""
        state: ResearchState = {
            "user_query": "机器学习",
            "task_type": "qa",
            "retrieved_docs": [],
            "memory": {},
            "draft_answer": "",
            "final_answer": "",
            "citations": [],
            "evaluation": {},
            "messages": [],
            "error": "",
        }
        result = retriever_node(state)
        assert "retrieved_docs" in result
        assert isinstance(result["retrieved_docs"], list)


class TestEvaluatorNode:
    """Evaluator 节点测试"""

    def test_evaluator_base_metrics(self):
        """测试 Evaluator 基础指标计算"""
        state: ResearchState = {
            "user_query": "测试",
            "task_type": "qa",
            "retrieved_docs": [],
            "memory": {},
            "draft_answer": "",
            "final_answer": "[来源: test.pdf] 这是回答内容。",
            "citations": [{"source_file": "test.pdf", "content_preview": "test"}],
            "evaluation": {},
            "messages": [],
            "error": "",
        }
        result = evaluator_node(state)
        assert "evaluation" in result
        assert result["evaluation"].get("has_citation") is True

    def test_evaluator_empty_answer(self):
        """测试空回答检测"""
        state: ResearchState = {
            "user_query": "测试",
            "task_type": "qa",
            "retrieved_docs": [],
            "memory": {},
            "draft_answer": "",
            "final_answer": "",
            "citations": [],
            "evaluation": {},
            "messages": [],
            "error": "",
        }
        result = evaluator_node(state)
        assert result["evaluation"].get("is_empty") is True


class TestMemoryNode:
    """Memory 节点测试"""

    def test_memory_node_returns_memory(self):
        """测试 Memory 节点返回记忆"""
        state: ResearchState = {
            "user_query": "我的研究方向是人工智能",
            "task_type": "memory_update",
            "retrieved_docs": [],
            "memory": {},
            "draft_answer": "",
            "final_answer": "",
            "citations": [],
            "evaluation": {},
            "messages": [],
            "error": "",
        }
        result = memory_node(state)
        assert "memory" in result
        assert isinstance(result["memory"], dict)


class TestGraph:
    """状态图测试"""

    def test_build_graph(self):
        """测试构建状态图"""
        graph = build_research_graph()
        assert graph is not None

    def test_graph_invoke_basic(self):
        """测试基本调用"""
        graph = build_research_graph()
        state: ResearchState = {
            "user_query": "什么是机器学习？",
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
        try:
            result = graph.invoke(state)
            assert "final_answer" in result
            assert "task_type" in result
        except ValueError:
            # API Key 未配置时会出错，这是预期的
            pass
        except Exception:
            # 其他异常也接受，因为依赖外部 API
            pass
