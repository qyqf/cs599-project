"""
文档加载器

支持加载 PDF、TXT、Markdown 文件，提取文本内容并返回。
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def load_document(file_path: str) -> Optional[str]:
    """加载文档并提取文本内容。

    支持的文件格式：
        - .txt: 直接读取
        - .md / .markdown: 直接读取
        - .pdf: 使用 pypdf 或 pymupdf 解析

    Args:
        file_path: 文档的绝对或相对路径

    Returns:
        提取的文本内容，如果文件不存在或格式不支持则返回 None
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"文件不存在: {file_path}")
        return None

    suffix = path.suffix.lower()

    try:
        if suffix in (".txt", ".md", ".markdown"):
            return _load_text(path)
        elif suffix == ".pdf":
            return _load_pdf(path)
        else:
            logger.warning(f"不支持的文件格式: {suffix}")
            return None
    except Exception as e:
        logger.error(f"加载文档失败 ({file_path}): {e}")
        return None


def _load_text(path: Path) -> str:
    """加载纯文本文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _load_pdf(path: Path) -> str:
    """加载 PDF 文件。

    优先使用 pymupdf（更快的解析），回退到 pypdf。

    Args:
        path: PDF 文件路径

    Returns:
        提取的文本内容
    """
    # 尝试 pymupdf
    try:
        import fitz  # pymupdf
        doc = fitz.open(str(path))
        text_parts = []
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()
        return "\n".join(text_parts)
    except ImportError:
        logger.debug("pymupdf 未安装，尝试 pypdf")
    except Exception as e:
        logger.warning(f"pymupdf 解析失败: {e}，尝试 pypdf")

    # 回退到 pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n".join(text_parts)
    except Exception as e:
        logger.error(f"pypdf 解析失败: {e}")
        raise RuntimeError(f"无法解析 PDF 文件: {e}")


def get_document_info(file_path: str) -> dict:
    """获取文档基本信息。

    Args:
        file_path: 文档路径

    Returns:
        包含 filename, type, size_bytes, exists 的字典
    """
    path = Path(file_path)
    return {
        "filename": path.name,
        "type": path.suffix.lower(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "exists": path.exists(),
    }
