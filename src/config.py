"""
全局配置模块

从环境变量读取所有配置项，提供合理的默认值。
禁止在代码中硬编码 API Key。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# ── 项目根目录 ────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── DeepSeek API 配置 ──────────────────────────────────────
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# ── Embedding 模型 ─────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

# ── 数据目录 ───────────────────────────────────────────────
DATA_DIR: Path = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
UPLOAD_DIR: Path = Path(os.getenv("UPLOAD_DIR", DATA_DIR / "uploads"))
CHROMA_PERSIST_DIR: Path = Path(os.getenv("CHROMA_PERSIST_DIR", DATA_DIR / "chroma_db"))
MEMORY_DIR: Path = Path(os.getenv("MEMORY_DIR", DATA_DIR / "memory"))

# ── 服务配置 ───────────────────────────────────────────────
STREAMLIT_HOST: str = os.getenv("STREAMLIT_HOST", "0.0.0.0")
STREAMLIT_PORT: int = int(os.getenv("STREAMLIT_PORT", "8501"))
FASTAPI_HOST: str = os.getenv("FASTAPI_HOST", "0.0.0.0")
FASTAPI_PORT: int = int(os.getenv("FASTAPI_PORT", "8000"))

# ── 检索配置 ───────────────────────────────────────────────
RETRIEVE_TOP_K: int = int(os.getenv("RETRIEVE_TOP_K", "5"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# ── 日志 ───────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


def ensure_directories() -> None:
    """确保所有数据目录存在。"""
    for d in [UPLOAD_DIR, CHROMA_PERSIST_DIR, MEMORY_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def validate_config() -> list[str]:
    """验证关键配置项，返回缺失配置的列表。"""
    issues = []
    if not DEEPSEEK_API_KEY:
        issues.append("DEEPSEEK_API_KEY 未设置，请在 .env 文件中配置")
    return issues
