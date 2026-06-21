"""
文本切分器

将长文本切分为适合向量检索的 chunk 片段。
使用自定义递归分割器，避免依赖 langchain_text_splitters
（后者会间接导入 sentence_transformers → torch）。
"""

import logging
from typing import Optional

from src.config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    separators: Optional[list[str]] = None,
) -> list[str]:
    """将文本切分为固定大小的 chunk。

    递归地按分隔符优先级分割：先尝试用最大分隔符在 chunk_size 附近切分，
    如果分不开则用下一级分隔符。

    Args:
        text: 待切分的文本
        chunk_size: 每个 chunk 的最大字符数
        chunk_overlap: 相邻 chunk 之间的重叠字符数
        separators: 自定义分隔符，默认使用 ["\n\n", "\n", "。", ".", " "]

    Returns:
        切分后的文本片段列表
    """
    if separators is None:
        separators = ["\n\n", "\n", "。", ".", " ", ""]

    if not text or len(text.strip()) == 0:
        logger.warning("输入文本为空，跳过切分")
        return []

    # 使用递归分割
    chunks = _split_recursive(text, separators, chunk_size, chunk_overlap)
    logger.info(f"文本切分完成: {len(chunks)} 个 chunk (chunk_size={chunk_size})")
    return chunks


def _split_recursive(
    text: str,
    separators: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """递归分割文本。"""
    if not separators:
        # 最后一层：直接按 chunk_size 硬切
        return _split_by_size(text, chunk_size, chunk_overlap)

    separator = separators[0]
    remaining_separators = separators[1:]

    # 如果当前分隔符不在文本中，跳到下一个
    if separator and separator not in text:
        return _split_recursive(text, remaining_separators, chunk_size, chunk_overlap)

    # 如果 separator 为空（最后一级），直接按大小切割
    if not separator:
        return _split_by_size(text, chunk_size, chunk_overlap)

    # 按分隔符切分
    splits = text.split(separator)
    chunks = []
    current_chunk = ""

    for split in splits:
        piece = split
        if piece == splits[0]:
            pass  # 第一段
        else:
            piece = separator + piece

        if len(current_chunk) + len(piece) <= chunk_size:
            current_chunk += piece
        else:
            # 当前 chunk 已满
            if current_chunk:
                chunks.append(current_chunk)
            # 如果 piece 本身太长，递归处理
            if len(piece) > chunk_size:
                sub_chunks = _split_recursive(
                    piece, remaining_separators, chunk_size, chunk_overlap
                )
                chunks.extend(sub_chunks)
            else:
                current_chunk = piece

    if current_chunk:
        chunks.append(current_chunk)

    # 合并短 chunk
    chunks = _merge_short_chunks(chunks, chunk_size)

    return chunks


def _split_by_size(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """按固定大小切分，带重叠。"""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
        if start >= len(text):
            break
    return chunks


def _merge_short_chunks(chunks: list[str], chunk_size: int) -> list[str]:
    """合并太短的 chunk。"""
    if not chunks:
        return chunks
    merged = []
    buffer = ""
    for c in chunks:
        if len(buffer) + len(c) <= chunk_size * 1.2:
            buffer += c
        else:
            if buffer:
                merged.append(buffer)
            buffer = c
    if buffer:
        merged.append(buffer)
    return merged if merged else chunks


def split_document(
    text: str,
    source_file: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """切分文档并附加 metadata。

    Args:
        text: 文档文本内容
        source_file: 源文件名
        chunk_size: chunk 大小
        chunk_overlap: chunk 重叠量

    Returns:
        [{"content": str, "metadata": dict}, ...] 格式的列表
    """
    chunks = split_text(text, chunk_size, chunk_overlap)
    return [
        {
            "content": chunk,
            "metadata": {
                "source_file": source_file,
                "chunk_id": i,
                "chunk_count": len(chunks),
            },
        }
        for i, chunk in enumerate(chunks)
    ]
