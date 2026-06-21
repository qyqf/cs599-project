"""
论文精读与对比工具

提供单篇论文精读摘要和多论文对比功能。
"""

import logging
from typing import Optional

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL
from src.tools.retriever import retrieve_documents

logger = logging.getLogger(__name__)


def _get_llm(temperature: float = 0.3) -> ChatDeepSeek:
    """获取 DeepSeek LLM 实例。"""
    if not DEEPSEEK_API_KEY:
        raise ValueError("DEEPSEEK_API_KEY 未配置")
    return ChatDeepSeek(
        api_key=DEEPSEEK_API_KEY,
        model=DEEPSEEK_MODEL,
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
    )


SUMMARIZE_SYSTEM = """你是一个学术论文分析专家。请对提供的论文进行精读，输出结构化的摘要。

请严格按照以下 Markdown 格式输出：

## 研究问题
（一句话概括论文要解决的核心问题）

## 方法框架
（论文提出的方法或框架概述，包括关键技术）

## 实验设置
（实验环境、数据集、对比方法等）

## 主要结果
（关键实验结果和数据）

## 创新点
（论文的主要贡献和创新之处）

## 局限性
（论文方法或实验的不足之处）

## 与用户研究方向的关系
（根据用户的研究偏好，分析该论文与用户研究方向的关联度）"""

COMPARE_SYSTEM = """你是一个学术文献对比分析专家。请对多篇论文进行系统对比分析。

要求：
1. 输出 Markdown 表格，表头为：论文标题 | 研究场景 | 核心问题 | 方法 | 实验 | 结果 | 是否适合继续保留
2. 每篇论文占一行
3. "是否适合继续保留"列根据论文质量和用户研究方向给出建议（推荐保留/可参考/可排除）
4. 表格后附一段综合对比分析文字"""


def summarize_paper(file_name: str) -> str:
    """对单篇论文进行精读摘要。

    从向量库中检索指定论文的全部内容，然后用 LLM 生成结构化摘要。

    Args:
        file_name: 论文文件名

    Returns:
        Markdown 格式的结构化摘要
    """
    logger.info(f"[Summarize] 精读论文: {file_name}")

    # 检索该论文的全部内容
    docs = retrieve_documents(file_name, top_k=20)
    if not docs:
        return f"未在知识库中找到论文 **{file_name}**，请先上传并索引该论文。"

    # 合并内容
    content = "\n\n".join([d["content"] for d in docs])
    if len(content) > 12000:
        content = content[:12000]  # 限制上下文长度

    try:
        llm = _get_llm(temperature=0.3)
        messages = [
            SystemMessage(content=SUMMARIZE_SYSTEM),
            HumanMessage(content=f"论文文件名：{file_name}\n\n论文内容：\n{content}"),
        ]
        response = llm.invoke(messages)
        return response.content or "生成摘要失败。"
    except Exception as e:
        logger.error(f"[Summarize] 生成失败: {e}")
        return f"生成摘要时出错: {e}"


def compare_papers(file_names: list[str]) -> str:
    """对多篇论文进行对比分析。

    Args:
        file_names: 论文文件名列表

    Returns:
        Markdown 格式的对比分析结果（包含表格和综合分析）
    """
    logger.info(f"[Compare] 对比论文: {file_names}")

    if len(file_names) < 2:
        return "请至少选择 2 篇论文进行对比。"

    papers_content = []
    for fname in file_names:
        docs = retrieve_documents(fname, top_k=10)
        content = "\n".join([d["content"] for d in docs])
        if len(content) > 4000:
            content = content[:4000]
        papers_content.append(f"### {fname}\n{content}")

    all_content = "\n\n---\n\n".join(papers_content)

    try:
        llm = _get_llm(temperature=0.3)
        messages = [
            SystemMessage(content=COMPARE_SYSTEM),
            HumanMessage(content=f"待对比论文：\n\n{all_content}"),
        ]
        response = llm.invoke(messages)
        return response.content or "生成对比分析失败。"
    except Exception as e:
        logger.error(f"[Compare] 生成失败: {e}")
        return f"生成对比分析时出错: {e}"
