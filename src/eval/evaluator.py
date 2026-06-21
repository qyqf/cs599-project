"""
评估器模块

实现 Benchmark 自动化评估，计算以下指标：
- citation_rate: 引用率
- keyword_hit_rate: 关键词命中率
- task_success_rate: 任务成功率
- empty_answer_rate: 空回答率
"""

import json
import logging
from pathlib import Path
from typing import Any

from src.agent.graph import run_agent

logger = logging.getLogger(__name__)

BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmark.json"


def load_benchmark() -> list[dict[str, Any]]:
    """加载 benchmark 测试用例。

    Returns:
        测试用例列表

    Raises:
        FileNotFoundError: benchmark 文件不存在
        json.JSONDecodeError: JSON 格式错误
    """
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(f"Benchmark 文件不存在: {BENCHMARK_PATH}")
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]


def evaluate_single(query_item: dict[str, Any]) -> dict[str, Any]:
    """评估单个测试问题。

    运行 Agent 处理问题，然后计算各项指标。

    Args:
        query_item: 测试用例，包含 id, query, expected_task_type, keywords 等字段

    Returns:
        包含评估结果的字典
    """
    query = query_item.get("query", "")
    expected_task = query_item.get("expected_task_type", "qa")
    keywords = query_item.get("keywords", [])
    min_citations = query_item.get("min_citation_count", 1)

    try:
        result = run_agent(query)
    except Exception as e:
        logger.error(f"Benchmark [{query_item['id']}] 运行失败: {e}")
        return {
            "id": query_item.get("id", ""),
            "query": query,
            "task_type": "error",
            "answer": "",
            "has_citation": False,
            "keyword_hit": False,
            "task_type_match": False,
            "success": False,
            "error": str(e),
        }

    answer = result.get("final_answer", "")
    task_type = result.get("task_type", "")
    citations = result.get("citations", [])
    evaluation = result.get("evaluation", {})

    # 计算指标
    has_citation = len(citations) >= min_citations or evaluation.get("has_citation", False)
    keyword_hit = any(kw.lower() in answer.lower() for kw in keywords) if keywords else True
    task_type_match = (task_type == expected_task)
    is_empty = len(answer.strip()) < 10

    success = has_citation and keyword_hit and not is_empty

    return {
        "id": query_item.get("id", ""),
        "query": query,
        "task_type": task_type,
        "expected_task_type": expected_task,
        "task_type_match": task_type_match,
        "answer": answer,
        "has_citation": has_citation,
        "citation_count": len(citations),
        "keyword_hit": keyword_hit,
        "keywords_checked": keywords,
        "is_empty": is_empty,
        "success": success,
    }


def run_benchmark() -> dict[str, Any]:
    """运行全部 benchmark。

    Returns:
        包含 metrics（汇总指标）和 details（各题详情）的字典
    """
    logger.info("开始运行 Benchmark...")
    items = load_benchmark()

    details = []
    for item in items:
        logger.info(f"评估 [{item['id']}]: {item['query'][:60]}...")
        detail = evaluate_single(item)
        details.append(detail)

    # 汇总指标
    total = len(details)
    citation_count = sum(1 for d in details if d.get("has_citation"))
    keyword_count = sum(1 for d in details if d.get("keyword_hit"))
    task_match_count = sum(1 for d in details if d.get("task_type_match"))
    empty_count = sum(1 for d in details if d.get("is_empty"))
    success_count = sum(1 for d in details if d.get("success"))

    metrics = {
        "citation_rate": citation_count / total if total > 0 else 0,
        "keyword_hit_rate": keyword_count / total if total > 0 else 0,
        "task_success_rate": task_match_count / total if total > 0 else 0,
        "empty_answer_rate": empty_count / total if total > 0 else 0,
        "overall_success_rate": success_count / total if total > 0 else 0,
    }

    logger.info(f"Benchmark 完成: {metrics}")

    return {
        "metrics": metrics,
        "details": details,
        "total_questions": total,
    }


def get_eval_results() -> dict[str, Any]:
    """获取最近的评估结果摘要。

    Returns:
        评估结果摘要字典
    """
    return {
        "benchmark_available": BENCHMARK_PATH.exists(),
        "benchmark_questions": len(load_benchmark()) if BENCHMARK_PATH.exists() else 0,
    }
