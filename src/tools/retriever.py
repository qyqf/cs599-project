"""
检索工具

封装 Chroma 向量检索，提供便捷的检索接口。
"""

import logging
from typing import Optional

from src.rag.vector_store import get_vector_store
from src.rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)


def retrieve_documents(
    query: str,
    top_k: int = 5,
    collection_name: str = "researchflow_docs",
) -> list[dict]:
    """从向量库检索与查询相关的文档片段。

    Args:
        query: 查询文本
        top_k: 返回的最相关文档数
        collection_name: Chroma collection 名称

    Returns:
        文档片段列表，每个元素为 {"content": str, "metadata": dict, "score": float}
    """
    try:
        store = get_vector_store(collection_name)
        if store is None:
            logger.warning("向量存储未初始化，返回空列表")
            return []

        results = store.similarity_search_with_score(query, k=top_k)

        docs = []
        for doc, score in results:
            docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
            })
        logger.info(f"检索完成: 查询='{query[:50]}...', 命中={len(docs)}")
        return docs

    except Exception as e:
        logger.error(f"检索失败: {e}")
        return []


def get_document_count(collection_name: str = "researchflow_docs") -> int:
    """获取已索引的文档片段数量。

    Args:
        collection_name: Chroma collection 名称

    Returns:
        文档片段总数
    """
    try:
        store = get_vector_store(collection_name)
        if store is None:
            return 0
        collection = store._collection
        return collection.count()
    except Exception as e:
        logger.error(f"获取文档数量失败: {e}")
        return 0


def list_indexed_files(collection_name: str = "researchflow_docs") -> list[str]:
    """列出所有已索引的源文件。

    Args:
        collection_name: Chroma collection 名称

    Returns:
        已索引的源文件名列表（去重）
    """
    try:
        store = get_vector_store(collection_name)
        if store is None:
            return []
        collection = store._collection
        results = collection.get()
        sources = set()
        for metadata in results.get("metadatas", []):
            source = metadata.get("source_file", "")
            if source:
                sources.add(source)
        return sorted(sources)
    except Exception as e:
        logger.error(f"获取已索引文件列表失败: {e}")
        return []
