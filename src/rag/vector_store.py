"""
向量存储模块

使用 Chroma 作为本地向量数据库，提供增删查等操作。
"""

import logging
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma

from src.config import CHROMA_PERSIST_DIR
from src.rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)

# 全局向量存储实例缓存
_stores: dict[str, Chroma] = {}


def get_vector_store(collection_name: str = "researchflow_docs") -> Optional[Chroma]:
    """获取或创建 Chroma 向量存储实例。

    使用单例模式缓存已创建的实例。

    Args:
        collection_name: Collection 名称

    Returns:
        Chroma 向量存储实例，如果初始化失败返回 None
    """
    global _stores

    if collection_name in _stores:
        return _stores[collection_name]

    try:
        embeddings = get_embeddings()
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

        store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_PERSIST_DIR),
        )
        _stores[collection_name] = store
        logger.info(f"向量存储初始化成功: collection='{collection_name}'")
        return store
    except Exception as e:
        logger.error(f"向量存储初始化失败: {e}")
        return None


def add_documents_to_vector_store(
    chunks: list[dict],
    collection_name: str = "researchflow_docs",
) -> int:
    """将文档 chunk 添加到向量存储。

    Args:
        chunks: 文档片段列表，每个元素包含 content 和 metadata
        collection_name: Collection 名称

    Returns:
        成功添加的 chunk 数量
    """
    if not chunks:
        logger.warning("无文档片段可添加")
        return 0

    store = get_vector_store(collection_name)
    if store is None:
        logger.error("向量存储不可用，无法添加文档")
        return 0

    try:
        texts = [c["content"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = [
            f"{c['metadata'].get('source_file', 'unknown')}_chunk_{c['metadata'].get('chunk_id', i)}"
            for i, c in enumerate(chunks)
        ]

        store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        logger.info(f"成功添加 {len(chunks)} 个文档片段到向量存储")
        return len(chunks)
    except Exception as e:
        logger.error(f"添加文档到向量存储失败: {e}")
        return 0


def clear_vector_store(collection_name: str = "researchflow_docs") -> bool:
    """清空指定 collection 的所有文档。

    Args:
        collection_name: Collection 名称

    Returns:
        清空成功返回 True
    """
    global _stores
    try:
        store = get_vector_store(collection_name)
        if store is not None:
            collection = store._collection
            ids = collection.get().get("ids", [])
            if ids:
                collection.delete(ids=ids)
            logger.info(f"向量存储已清空: '{collection_name}'")
        # 清除缓存
        _stores.pop(collection_name, None)
        return True
    except Exception as e:
        logger.error(f"清空向量存储失败: {e}")
        return False


def get_vector_store_stats(collection_name: str = "researchflow_docs") -> dict:
    """获取向量存储的统计信息。

    Args:
        collection_name: Collection 名称

    Returns:
        包含 document_count, collection_name 等字段的字典
    """
    try:
        store = get_vector_store(collection_name)
        if store is None:
            return {"collection_name": collection_name, "document_count": 0, "status": "未初始化"}
        collection = store._collection
        return {
            "collection_name": collection_name,
            "document_count": collection.count(),
            "status": "正常",
        }
    except Exception as e:
        return {"collection_name": collection_name, "document_count": 0, "status": f"异常: {e}"}
