"""
FastAPI 后端接口

提供文档上传、知识库索引、Agent 问答、论文精读、对比分析、
记忆管理和评估等 RESTful API 接口。
"""

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.config import UPLOAD_DIR, ensure_directories, validate_config
from src.tools.document_loader import load_document
from src.rag.chunker import split_document
from src.rag.vector_store import add_documents_to_vector_store, clear_vector_store, get_vector_store_stats
from src.agent.graph import run_agent
from src.tools.paper_summarizer import summarize_paper, compare_papers
from src.tools.memory_store import load_memory, save_memory, set_memory_value
from src.eval.evaluator import run_benchmark, get_eval_results
from src.tools.retriever import list_indexed_files, get_document_count

logger = logging.getLogger(__name__)

# 初始化
ensure_directories()

app = FastAPI(
    title="ResearchFlow Agent API",
    description="面向研究生的文献调研与精读智能体 API",
    version="0.1.0",
)


# ── Request / Response Models ────────────────────────────────

class ChatRequest(BaseModel):
    query: str


class SummarizeRequest(BaseModel):
    file_name: str


class CompareRequest(BaseModel):
    file_names: list[str]


class MemoryRequest(BaseModel):
    research_topic: Optional[str] = None
    paper_filter_preference: Optional[str] = None
    output_style: Optional[str] = None


class IngestRequest(BaseModel):
    file_path: str


# ── Health Check ─────────────────────────────────────────────

@app.get("/")
async def root():
    """健康检查接口。"""
    issues = validate_config()
    return {
        "service": "ResearchFlow Agent API",
        "version": "0.1.0",
        "status": "ok" if not issues else "degraded",
        "config_issues": issues,
    }


# ── 文档上传 ─────────────────────────────────────────────────

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """上传文档文件。

    支持 PDF、TXT、Markdown 格式。
    文件保存到 data/uploads/ 目录。
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")

    suffix = Path(file.filename).suffix.lower()
    allowed_types = {".pdf", ".txt", ".md", ".markdown"}
    if suffix not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {suffix}，仅支持 {allowed_types}",
        )

    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        file_path = UPLOAD_DIR / file.filename
        content = await file.read()
        file_path.write_bytes(content)

        logger.info(f"文件上传成功: {file.filename} ({len(content)} bytes)")
        return {
            "status": "success",
            "filename": file.filename,
            "file_path": str(file_path),
            "size_bytes": len(content),
        }
    except Exception as e:
        logger.error(f"文件上传失败: {e}")
        raise HTTPException(status_code=500, detail=f"上传失败: {e}")


# ── 文档索引 ─────────────────────────────────────────────────

@app.post("/ingest")
async def ingest_document(request: IngestRequest):
    """将已上传的文档索引入向量数据库。

    会执行：加载 → 切分 → 向量化 → 存入 Chroma
    """
    file_path = request.file_path
    if not Path(file_path).exists():
        raise HTTPException(status_code=404, detail=f"文件不存在: {file_path}")

    try:
        # 加载
        text = load_document(file_path)
        if text is None:
            raise HTTPException(status_code=400, detail="文档加载失败，可能格式不支持")

        # 切分
        source_file = Path(file_path).name
        chunks = split_document(text, source_file)

        # 向量化并存储
        count = add_documents_to_vector_store(chunks)

        return {
            "status": "success",
            "filename": source_file,
            "chunks_created": len(chunks),
            "chunks_stored": count,
            "text_length": len(text),
        }
    except Exception as e:
        logger.error(f"文档索引失败: {e}")
        raise HTTPException(status_code=500, detail=f"索引失败: {e}")


# ── Agent 问答 ───────────────────────────────────────────────

@app.post("/chat")
async def chat(request: ChatRequest):
    """Agent 问答接口。

    完整的 Agent 工作流：Planner → Retriever → Reader → Writer → Evaluator → Memory
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="查询不能为空")

    try:
        result = run_agent(request.query)
        return {
            "status": "success",
            "task_type": result.get("task_type", "qa"),
            "answer": result.get("final_answer", ""),
            "citations": result.get("citations", []),
            "evaluation": result.get("evaluation", {}),
            "error": result.get("error", ""),
        }
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Agent 运行失败: {e}")
        raise HTTPException(status_code=500, detail=f"Agent 运行失败: {e}")


# ── 论文精读 ─────────────────────────────────────────────────

@app.post("/summarize")
async def summarize(request: SummarizeRequest):
    """单篇论文精读摘要接口。"""
    try:
        result = summarize_paper(request.file_name)
        return {"status": "success", "summary": result}
    except Exception as e:
        logger.error(f"摘要生成失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 多论文对比 ───────────────────────────────────────────────

@app.post("/compare")
async def compare(request: CompareRequest):
    """多论文对比分析接口。"""
    if len(request.file_names) < 2:
        raise HTTPException(status_code=400, detail="至少需要 2 篇论文进行对比")
    try:
        result = compare_papers(request.file_names)
        return {"status": "success", "comparison": result}
    except Exception as e:
        logger.error(f"对比分析失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 记忆管理 ─────────────────────────────────────────────────

@app.get("/memory")
async def get_memory():
    """获取用户研究偏好。"""
    memory = load_memory()
    return {"status": "success", "memory": memory}


@app.post("/memory")
async def update_memory(request: MemoryRequest):
    """更新用户研究偏好。"""
    updates = {k: v for k, v in request.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="至少需要提供一个更新字段")
    memory = load_memory()
    memory.update(updates)
    save_memory(memory)
    return {"status": "success", "memory": memory}


# ── 评估 ─────────────────────────────────────────────────────

@app.post("/eval/run")
async def eval_run():
    """运行评估 benchmark。"""
    try:
        results = run_benchmark()
        return {"status": "success", "results": results}
    except Exception as e:
        logger.error(f"评估运行失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 系统状态 ─────────────────────────────────────────────────

@app.get("/stats")
async def stats():
    """获取系统统计信息。"""
    config_issues = validate_config()
    store_stats = get_vector_store_stats()
    return {
        "config_valid": len(config_issues) == 0,
        "config_issues": config_issues,
        "vector_store": store_stats,
        "indexed_files": list_indexed_files(),
        "document_count": get_document_count(),
        "memory": load_memory(),
    }
