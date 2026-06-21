"""
研究报告生成器

基于知识库中的文献生成综合性的 Markdown 研究报告。
"""

import logging
from datetime import datetime
from pathlib import Path

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL, MEMORY_DIR
from src.tools.retriever import retrieve_documents, list_indexed_files
from src.tools.memory_store import load_memory

logger = logging.getLogger(__name__)


REPORT_SYSTEM = """你是一个学术研究报告撰写助手。请基于提供的文献信息，生成一份综合性的 Markdown 格式研究报告。

报告结构要求：
# 研究报告：{topic}

## 1. 研究背景与现状
（概述该领域的研究背景和当前进展）

## 2. 关键方法与技术
（整理文献中提到的主要方法和技术路线）

## 3. 代表性工作对比
（以表格形式对比文献中的代表性工作）

## 4. 研究趋势与展望
（分析该领域的发展趋势和未来方向）

## 5. 推荐阅读
（按重要度推荐 3-5 篇论文）

## 参考文献
（列出所有引用的文献）"""


def generate_markdown_report(topic: str = "") -> str:
    """基于知识库生成综合研究报告。

    Args:
        topic: 报告主题，为空则从用户偏好中获取

    Returns:
        Markdown 格式的研究报告
    """
    memory = load_memory()
    if not topic:
        topic = memory.get("research_topic", "文献综述")

    logger.info(f"[Report] 生成研究报告: {topic}")

    # 检索相关文献
    docs = retrieve_documents(topic, top_k=15)
    if not docs:
        return f"知识库中没有与 **{topic}** 相关的文献，请先上传相关论文。\n\n已索引文件：{list_indexed_files()}"

    # 整理文献内容
    literature = ""
    sources = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("metadata", {}).get("source_file", "未知")
        sources.append(source)
        literature += f"\n[{i}] **{source}**\n{doc.get('content', '')[:500]}\n"

    try:
        llm = ChatDeepSeek(
            api_key=DEEPSEEK_API_KEY,
            model=DEEPSEEK_MODEL,
            base_url=DEEPSEEK_BASE_URL,
            temperature=0.4,
        )

        messages = [
            SystemMessage(content=REPORT_SYSTEM.format(topic=topic)),
            HumanMessage(
                content=f"文献来源：{', '.join(set(sources))}\n\n文献内容：\n{literature}"
            ),
        ]
        response = llm.invoke(messages)
        report = response.content or "报告生成失败。"

        # 保存报告
        report_dir = MEMORY_DIR / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = report_dir / f"report_{timestamp}.md"
        report_path.write_text(report, encoding="utf-8")

        logger.info(f"[Report] 报告已保存: {report_path}")
        return report

    except Exception as e:
        logger.error(f"[Report] 生成失败: {e}")
        return f"生成报告时出错: {e}"
