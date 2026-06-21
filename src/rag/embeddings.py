"""
Embeddings 模块

提供向量嵌入的生成功能。

四级回退策略：
1. sentence-transformers（需要 torch）
2. Chroma 内置 ONNX 模型（需要 onnxruntime）
3. sklearn TF-IDF（纯 CPU，无需额外 DLL）
4. FakeEmbeddings（极端后备）
"""

import logging

from src.config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

_embedding_model = None
_fallback_level: int = 0


def get_embeddings():
    """获取 Embedding 模型实例。"""
    global _embedding_model, _fallback_level

    if _embedding_model is not None:
        return _embedding_model

    # Level 1: sentence-transformers
    model = _try_sentence_transformers()
    if model is not None:
        _embedding_model = model
        _fallback_level = 1
        return _embedding_model

    # Level 2: ONNX
    model = _try_onnx_embeddings()
    if model is not None:
        _embedding_model = model
        _fallback_level = 2
        return _embedding_model

    # Level 3: sklearn TF-IDF
    model = _try_tfidf_embeddings()
    if model is not None:
        _embedding_model = model
        _fallback_level = 3
        return _embedding_model

    # Level 4: FakeEmbeddings
    _fallback_level = 4
    from langchain_community.embeddings import FakeEmbeddings
    logger.warning("ALL embedding backends failed, using FakeEmbeddings")
    _embedding_model = FakeEmbeddings(size=384)
    return _embedding_model


def _try_sentence_transformers():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        model.embed_query("test")
        logger.info(f"Embedding: sentence-transformers/{EMBEDDING_MODEL} (Level 1)")
        return model
    except Exception as e:
        logger.warning(f"Level 1 (sentence-transformers) failed: {e}")
        return None


def _try_onnx_embeddings():
    try:
        import chromadb.utils.embedding_functions as ef
        onnx_ef = ef.ONNXMiniLM_L6_V2()
        test_vec = onnx_ef(["test"])
        if test_vec and len(test_vec[0]) > 0:
            logger.info(f"Embedding: ONNX MiniLM-L6-v2/{len(test_vec[0])}d (Level 2)")

            class _ONNXWrapper:
                def __init__(self, ef):
                    self._ef = ef

                def embed_documents(self, texts):
                    return self._ef(texts)

                def embed_query(self, text):
                    return self._ef([text])[0]

            return _ONNXWrapper(onnx_ef)
    except Exception as e:
        logger.warning(f"Level 2 (ONNX) failed: {e}")
    return None


def _try_tfidf_embeddings():
    """使用 sklearn HashingVectorizer + TfidfTransformer 作为 embedding。

    HashingVectorizer 固定输出 256 维，无需预先构建词汇表，
    且不需要 PyTorch/ONNX 等依赖外部 DLL 的库。
    检索效果不如语义 embedding，但远优于随机 FakeEmbeddings。
    """
    try:
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
        from sklearn.pipeline import Pipeline

        logger.info("Embedding: sklearn HashingVectorizer/TF-IDF 256d (Level 3)")

        class _TfidfEmbeddings:
            """基于 sklearn HashingVectorizer 的 LangChain 兼容 Embeddings。

            使用 Feature Hashing 将文本映射到固定 256 维向量，
            然后通过 TF-IDF 加权。无需 GPU，无需额外 DLL。
            """

            def __init__(self):
                self._pipeline = Pipeline([
                    ("hash", HashingVectorizer(
                        n_features=256,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        alternate_sign=False,
                    )),
                    ("tfidf", TfidfTransformer()),
                ])
                self._fitted = False

            def _transform(self, texts):
                if not self._fitted:
                    result = self._pipeline.fit_transform(texts)
                    self._fitted = True
                    return result
                return self._pipeline.transform(texts)

            def embed_documents(self, texts):
                result = self._transform(texts)
                return [row.toarray()[0].tolist() for row in result]

            def embed_query(self, text):
                vec = self._transform([text])
                return vec.toarray()[0].tolist()

        model = _TfidfEmbeddings()
        v = model.embed_query("test query for embedding")
        logger.info(f"TF-IDF embedding 测试通过: dim={len(v)}")
        return model

    except Exception as e:
        logger.warning(f"Level 3 (sklearn Hashing/TF-IDF) failed: {e}")
        return None


def is_using_fallback() -> bool:
    return _fallback_level >= 3


def get_embedding_dimension() -> int:
    try:
        model = get_embeddings()
        return len(model.embed_query("test"))
    except Exception:
        return 256
