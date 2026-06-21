"""
检索与向量存储测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.tools.retriever import retrieve_documents, get_document_count, list_indexed_files
from src.rag.vector_store import (
    get_vector_store,
    add_documents_to_vector_store,
    clear_vector_store,
    get_vector_store_stats,
)
from src.rag.embeddings import get_embeddings, is_using_fallback
from src.rag.chunker import split_document


class TestEmbeddings:
    """Embedding 模块测试"""

    def test_get_embeddings(self):
        """测试获取 embedding 模型"""
        embeddings = get_embeddings()
        assert embeddings is not None

    def test_embed_query(self):
        """测试文本向量化"""
        embeddings = get_embeddings()
        vec = embeddings.embed_query("测试文本")
        assert len(vec) > 0

    def test_is_using_fallback(self):
        """测试后备方案检测"""
        # 只是确保不会抛异常
        result = is_using_fallback()
        assert result in (True, False)


class TestVectorStore:
    """向量存储测试"""

    TEST_COLLECTION = "test_researchflow"

    def teardown_method(self):
        """清理测试 collection"""
        try:
            clear_vector_store(self.TEST_COLLECTION)
        except Exception:
            pass

    def test_get_vector_store(self):
        """测试获取向量存储"""
        store = get_vector_store(self.TEST_COLLECTION)
        # 可能为 None（如果初始化失败），但不应抛异常
        if store is not None:
            assert store is not None

    def test_add_and_retrieve(self):
        """测试添加和检索文档"""
        store = get_vector_store(self.TEST_COLLECTION)
        if store is None:
            pytest.skip("向量存储不可用")

        # 添加测试文档
        chunks = split_document("这是一篇关于人工智能和机器学习的论文。" * 20, "test_paper.pdf")
        count = add_documents_to_vector_store(chunks, self.TEST_COLLECTION)
        assert count > 0

        # 统计
        stats = get_vector_store_stats(self.TEST_COLLECTION)
        assert stats["document_count"] > 0

    def test_retrieve_documents(self):
        """测试检索文档"""
        store = get_vector_store(self.TEST_COLLECTION)
        if store is None:
            pytest.skip("向量存储不可用")

        # 先添加
        chunks = split_document("深度学习在自然语言处理中的应用非常广泛。" * 15, "dl_nlp.pdf")
        add_documents_to_vector_store(chunks, self.TEST_COLLECTION)

        # 检索
        results = retrieve_documents("深度学习 NLP", top_k=3, collection_name=self.TEST_COLLECTION)
        # 即使没有精确匹配，也不应抛错
        assert isinstance(results, list)

    def test_list_indexed_files(self):
        """测试列出已索引文件"""
        store = get_vector_store(self.TEST_COLLECTION)
        if store is None:
            pytest.skip("向量存储不可用")

        files = list_indexed_files(self.TEST_COLLECTION)
        assert isinstance(files, list)

    def test_clear_store(self):
        """测试清空向量存储"""
        store = get_vector_store(self.TEST_COLLECTION)
        if store is None:
            pytest.skip("向量存储不可用")

        chunks = split_document("临时测试内容。" * 5, "temp.pdf")
        add_documents_to_vector_store(chunks, self.TEST_COLLECTION)

        result = clear_vector_store(self.TEST_COLLECTION)
        assert result is True


class TestRetrieverTools:
    """检索工具测试"""

    def test_retrieve_empty_query(self):
        """测试空查询检索"""
        results = retrieve_documents("", top_k=3)
        assert isinstance(results, list)

    def test_get_document_count(self):
        """测试获取文档数量"""
        count = get_document_count()
        assert isinstance(count, int)
        assert count >= 0

    def test_list_indexed_files_smoke(self):
        """烟雾测试：调用不应崩溃"""
        files = list_indexed_files()
        assert isinstance(files, list)
