"""
Agent 节点实现

实现 LangGraph 工作流中的六个核心节点：
Planner → Retriever → Reader → Writer → Evaluator → Memory
"""

import json
import logging
from typing import Any

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL
from src.agent.state import ResearchState
from src.agent.prompts import (
    PLANNER_SYSTEM, PLANNER_USER,
    READER_SYSTEM, READER_USER,
    WRITER_SYSTEM, WRITER_USER_QA, WRITER_USER_SUMMARIZE, WRITER_USER_COMPARE,
    EVALUATOR_SYSTEM, EVALUATOR_USER,
    MEMORY_SYSTEM, MEMORY_USER,
)
from src.tools.retriever import retrieve_documents
from src.tools.paper_summarizer import summarize_paper
from src.tools.memory_store import load_memory, save_memory

logger = logging.getLogger(__name__)


def _get_llm(temperature: float = 0.3) -> ChatDeepSeek:
    """获取 DeepSeek LLM 实例。

    Args:
        temperature: 生成温度，默认 0.3

    Returns:
        ChatDeepSeek 实例

    Raises:
        ValueError: 如果 API Key 未配置
    """
    if not DEEPSEEK_API_KEY:
        raise ValueError("DEEPSEEK_API_KEY 未配置，请检查 .env 文件")
    return ChatDeepSeek(
        api_key=DEEPSEEK_API_KEY,
        model=DEEPSEEK_MODEL,
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
    )


# ── Planner Node ────────────────────────────────────────────

def planner_node(state: ResearchState) -> dict[str, Any]:
    """Planner 节点：判断用户任务类型。

    根据用户输入判断任务类型为 qa / summarize / compare / report / memory_update。

    Args:
        state: 当前 Agent 状态

    Returns:
        包含 task_type 的状态更新字典
    """
    logger.info(f"[Planner] 分析用户查询: {state.get('user_query', '')[:80]}...")
    try:
        llm = _get_llm(temperature=0.1)
        messages = [
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(content=PLANNER_USER.format(
                user_query=state.get("user_query", "")
            )),
        ]
        response = llm.invoke(messages)
        task_type = response.content.strip().lower() if response.content else "qa"
        # 规范化任务类型
        valid_types = {"qa", "summarize", "compare", "report", "memory_update"}
        if task_type not in valid_types:
            logger.warning(f"Planner 返回未知类型 '{task_type}'，回退为 'qa'")
            task_type = "qa"
        logger.info(f"[Planner] 任务类型: {task_type}")
        return {"task_type": task_type}
    except ValueError as e:
        logger.error(f"[Planner] 配置错误: {e}")
        return {"task_type": "qa", "error": str(e)}
    except Exception as e:
        logger.error(f"[Planner] LLM 调用失败: {e}")
        return {"task_type": "qa", "error": str(e)}


# ── Retriever Node ──────────────────────────────────────────

def retriever_node(state: ResearchState) -> dict[str, Any]:
    """Retriever 节点：从 Chroma 向量库检索相关文档。

    根据 user_query 和 task_type 执行检索。

    Args:
        state: 当前 Agent 状态

    Returns:
        包含 retrieved_docs 的状态更新字典
    """
    query = state.get("user_query", "")
    task_type = state.get("task_type", "qa")
    logger.info(f"[Retriever] 检索相关文档 (task={task_type}): {query[:80]}...")
    try:
        docs = retrieve_documents(query, top_k=5)
        logger.info(f"[Retriever] 检索到 {len(docs)} 个文档片段")
        return {"retrieved_docs": docs}
    except Exception as e:
        logger.error(f"[Retriever] 检索失败: {e}")
        return {"retrieved_docs": [], "error": str(e)}


# ── Reader Node ─────────────────────────────────────────────

def reader_node(state: ResearchState) -> dict[str, Any]:
    """Reader 节点：整理检索结果，提取与问题相关的信息。

    对于 summarize 和 compare 任务，直接读取完整文档内容。

    Args:
        state: 当前 Agent 状态

    Returns:
        包含 draft_answer 字段的整理结果
    """
    task_type = state.get("task_type", "qa")
    query = state.get("user_query", "")
    retrieved = state.get("retrieved_docs", [])

    logger.info(f"[Reader] 整理检索结果 (task={task_type})")

    # summarize / compare 任务直接读取完整论文
    if task_type == "summarize":
        return _reader_summarize(state)
    elif task_type == "compare":
        return _reader_compare(state)

    # qa / report 任务：整理检索片段
    if not retrieved:
        return {"draft_answer": "未检索到相关文档。请先上传文献并构建知识库。"}

    # 格式化检索结果
    docs_text = ""
    for i, doc in enumerate(retrieved, 1):
        source = doc.get("metadata", {}).get("source_file", "未知")
        content = doc.get("content", "")[:300]
        docs_text += f"\n---\n[{i}] 来源: {source}\n{content}\n"

    try:
        llm = _get_llm(temperature=0.2)
        messages = [
            SystemMessage(content=READER_SYSTEM),
            HumanMessage(content=READER_USER.format(
                user_query=query,
                retrieved_docs=docs_text,
            )),
        ]
        response = llm.invoke(messages)
        return {"draft_answer": response.content or ""}
    except Exception as e:
        logger.error(f"[Reader] LLM 调用失败: {e}")
        return {"draft_answer": docs_text, "error": str(e)}


def _reader_summarize(state: ResearchState) -> dict[str, Any]:
    """处理精读任务：获取指定论文的完整内容。"""
    query = state.get("user_query", "")
    retrieved = state.get("retrieved_docs", [])

    # 收集指定论文的所有 chunk
    all_content = []
    for doc in retrieved:
        all_content.append(doc.get("content", ""))

    content = "\n\n".join(all_content)
    if not content:
        content = "未找到指定论文的内容，请确认论文已上传并索引。"

    return {"draft_answer": content}


def _reader_compare(state: ResearchState) -> dict[str, Any]:
    """处理对比任务：获取多篇论文的内容。"""
    retrieved = state.get("retrieved_docs", [])
    papers = {}
    for doc in retrieved:
        source = doc.get("metadata", {}).get("source_file", "未知")
        if source not in papers:
            papers[source] = []
        papers[source].append(doc.get("content", ""))

    output = ""
    for name, chunks in papers.items():
        output += f"\n### {name}\n\n" + "\n".join(chunks) + "\n"

    if not output:
        output = "未找到指定论文的内容。"

    return {"draft_answer": output}


# ── Writer Node ─────────────────────────────────────────────

def writer_node(state: ResearchState) -> dict[str, Any]:
    """Writer 节点：生成最终回答。

    根据 task_type 选择不同的生成策略。

    Args:
        state: 当前 Agent 状态

    Returns:
        包含 final_answer 和 citations 的状态更新
    """
    task_type = state.get("task_type", "qa")
    query = state.get("user_query", "")
    draft = state.get("draft_answer", "")
    memory = state.get("memory", {})

    logger.info(f"[Writer] 生成回答 (task={task_type})")

    # 根据用户偏好调整输出风格
    output_style = memory.get("output_style", "中文，结构化，适合交给老师看")

    try:
        llm = _get_llm(temperature=0.3)

        if task_type == "summarize":
            user_prompt = WRITER_USER_SUMMARIZE.format(
                paper_name=query,
                paper_content=draft,
            )
        elif task_type == "compare":
            user_prompt = WRITER_USER_COMPARE.format(papers_content=draft)
        else:
            user_prompt = WRITER_USER_QA.format(
                user_query=query,
                reader_output=draft,
            )

        system_msg = WRITER_SYSTEM + f"\n\n注意：用户偏好输出风格为「{output_style}」。"

        messages = [
            SystemMessage(content=system_msg),
            HumanMessage(content=user_prompt),
        ]
        response = llm.invoke(messages)
        final_answer = response.content or ""

        # 提取引用
        citations = _extract_citations(final_answer, state.get("retrieved_docs", []))

        return {
            "final_answer": final_answer,
            "citations": citations,
        }
    except Exception as e:
        logger.error(f"[Writer] 生成失败: {e}")
        return {
            "final_answer": f"生成回答时出错: {e}",
            "citations": [],
            "error": str(e),
        }


def _extract_citations(answer: str, docs: list[dict]) -> list[dict]:
    """从回答中提取引用来源。

    Args:
        answer: 生成的回答文本
        docs: 检索到的文档列表

    Returns:
        引用来源列表
    """
    citations = []
    seen = set()
    for doc in docs:
        source = doc.get("metadata", {}).get("source_file", "未知")
        if source in seen:
            continue
        seen.add(source)
        content = doc.get("content", "")
        citations.append({
            "source_file": source,
            "content_preview": content[:200],
        })
    return citations


# ── Evaluator Node ──────────────────────────────────────────

def evaluator_node(state: ResearchState) -> dict[str, Any]:
    """Evaluator 节点：评估回答质量。

    检查引用完整性、是否为空、相关性。

    Args:
        state: 当前 Agent 状态

    Returns:
        包含 evaluation 的状态更新
    """
    query = state.get("user_query", "")
    answer = state.get("final_answer", "")

    logger.info("[Evaluator] 评估回答质量")

    # 基础指标计算（不依赖 LLM）
    has_citation = "[来源:" in answer or "[来源：" in answer
    is_empty = len(answer.strip()) < 10
    citation_count = len(state.get("citations", []))

    # 使用 LLM 评估
    try:
        llm = _get_llm(temperature=0.1)
        messages = [
            SystemMessage(content=EVALUATOR_SYSTEM),
            HumanMessage(content=EVALUATOR_USER.format(
                user_query=query,
                answer=answer[:2000],
            )),
        ]
        response = llm.invoke(messages)
        try:
            eval_result = json.loads(response.content or "{}")
        except json.JSONDecodeError:
            eval_result = {}
    except Exception as e:
        logger.warning(f"[Evaluator] LLM 评估失败: {e}")
        eval_result = {}

    evaluation = {
        "has_citation": eval_result.get("has_citation", has_citation),
        "is_empty": eval_result.get("is_empty", is_empty),
        "is_relevant": eval_result.get("is_relevant", not is_empty),
        "has_unsupported_claims": eval_result.get("has_unsupported_claims", False),
        "citation_count": citation_count,
        "score": eval_result.get("score", 70 if has_citation and not is_empty else 30),
        "feedback": eval_result.get("feedback", "基础评估完成"),
    }

    logger.info(f"[Evaluator] 评估得分: {evaluation['score']}")
    return {"evaluation": evaluation}


# ── Memory Node ─────────────────────────────────────────────

def memory_node(state: ResearchState) -> dict[str, Any]:
    """Memory 节点：管理用户研究偏好。

    自动提取并保存用户偏好。

    Args:
        state: 当前 Agent 状态

    Returns:
        包含 memory 的状态更新
    """
    query = state.get("user_query", "")
    current_memory = state.get("memory", {})

    logger.info("[Memory] 更新用户偏好")

    # 加载持久化记忆
    if not current_memory:
        current_memory = load_memory()

    # 使用 LLM 提取偏好
    try:
        llm = _get_llm(temperature=0.1)
        messages = [
            SystemMessage(content=MEMORY_SYSTEM),
            HumanMessage(content=MEMORY_USER.format(
                user_query=query,
                current_memory=json.dumps(current_memory, ensure_ascii=False),
            )),
        ]
        response = llm.invoke(messages)
        try:
            extracted = json.loads(response.content or "{}")
        except json.JSONDecodeError:
            extracted = {}
    except Exception as e:
        logger.warning(f"[Memory] LLM 提取失败: {e}")
        extracted = {}

    # 合并非空字段
    for key in ("research_topic", "paper_filter_preference", "output_style"):
        if extracted.get(key):
            current_memory[key] = extracted[key]

    # 持久化
    save_memory(current_memory)

    logger.info(f"[Memory] 当前偏好: {current_memory}")
    return {"memory": current_memory}
