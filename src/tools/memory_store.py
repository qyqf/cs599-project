"""
用户记忆存储

实现基于 JSON 文件的简单长期记忆机制。
支持读取和保存用户研究偏好。
"""

import json
import logging
from pathlib import Path
from typing import Optional

from src.config import MEMORY_DIR

logger = logging.getLogger(__name__)

MEMORY_FILE = MEMORY_DIR / "user_memory.json"

DEFAULT_MEMORY = {
    "research_topic": "",
    "paper_filter_preference": "",
    "output_style": "中文，结构化，适合交给老师看",
}


def load_memory() -> dict:
    """加载用户研究偏好记忆。

    Returns:
        记忆字典，包含 research_topic, paper_filter_preference, output_style 等字段。
        如果文件不存在，返回默认值。
    """
    try:
        if MEMORY_FILE.exists():
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                memory = json.load(f)
            # 合并默认值，确保所有字段存在
            merged = {**DEFAULT_MEMORY, **memory}
            logger.debug(f"加载记忆: {merged}")
            return merged
        else:
            logger.info("记忆文件不存在，返回默认值")
            return DEFAULT_MEMORY.copy()
    except Exception as e:
        logger.error(f"加载记忆失败: {e}")
        return DEFAULT_MEMORY.copy()


def save_memory(memory: dict) -> bool:
    """保存用户研究偏好记忆。

    Args:
        memory: 包含研究偏好的字典

    Returns:
        保存成功返回 True，失败返回 False
    """
    try:
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        merged = {**DEFAULT_MEMORY, **memory}
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
        logger.info(f"记忆已保存: {merged}")
        return True
    except Exception as e:
        logger.error(f"保存记忆失败: {e}")
        return False


def get_memory_value(key: str) -> Optional[str]:
    """获取记忆中的特定字段值。

    Args:
        key: 记忆字段名

    Returns:
        字段值，如果不存在返回 None
    """
    memory = load_memory()
    return memory.get(key)


def set_memory_value(key: str, value: str) -> bool:
    """设置记忆中的特定字段值。

    Args:
        key: 记忆字段名
        value: 字段值

    Returns:
        设置成功返回 True
    """
    memory = load_memory()
    memory[key] = value
    return save_memory(memory)


def reset_memory() -> bool:
    """重置记忆为默认值。

    Returns:
        重置成功返回 True
    """
    return save_memory(DEFAULT_MEMORY.copy())
