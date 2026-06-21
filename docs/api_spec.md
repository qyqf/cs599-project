# API Spec：ResearchFlow Agent

> **版本**：v0.1
> **日期**：2026-06-21

---

## 1. 概述

ResearchFlow Agent 提供 RESTful API 接口，基于 FastAPI 框架。所有接口返回 JSON 格式。

- **Base URL**：`http://localhost:8000`
- **Content-Type**：`application/json`（除文件上传使用 `multipart/form-data`）

---

## 2. 接口列表

### 2.1 健康检查

```
GET /
```

**响应**：`{ "service": "ResearchFlow Agent API", "version": "0.1.0", "status": "ok" }`

---

### 2.2 文档上传

```
POST /upload
Content-Type: multipart/form-data
```

**参数**：`file` (File, 必填) — PDF / TXT / MD 文件

**响应**：`{ "status": "success", "filename": "...", "file_path": "...", "size_bytes": ... }`

---

### 2.3 文档索引

```
POST /ingest
Content-Type: application/json
```

**请求体**：`{ "file_path": "data/uploads/paper.pdf" }`

**响应**：`{ "status": "success", "filename": "...", "chunks_created": 15, "chunks_stored": 15, "text_length": 8542 }`

---

### 2.4 Agent 问答

```
POST /chat
Content-Type: application/json
```

**请求体**：`{ "query": "这篇论文的主要贡献是什么？" }`

**响应**：
```json
{
  "status": "success",
  "task_type": "qa",
  "answer": "根据文献分析... [来源: paper.pdf]",
  "citations": [{ "source_file": "paper.pdf", "content_preview": "..." }],
  "evaluation": { "has_citation": true, "is_empty": false, "score": 85 },
  "error": ""
}
```

**任务类型**：`qa` | `summarize` | `compare` | `report` | `memory_update`

---

### 2.5 单篇精读

```
POST /summarize
{ "file_name": "paper.pdf" }
```

**响应**：`{ "status": "success", "summary": "## 研究问题\n...\n## 方法框架\n..." }`

---

### 2.6 多论文对比

```
POST /compare
{ "file_names": ["paper_a.pdf", "paper_b.pdf"] }
```

**响应**：`{ "status": "success", "comparison": "| 论文标题 | 研究场景 | ..." }`

---

### 2.7 用户偏好

```
GET /memory
→ { "status": "success", "memory": { "research_topic": "...", ... } }

POST /memory
← { "research_topic": "Multi-Agent Systems", ... }
→ { "status": "success", "memory": { ... } }
```

---

### 2.8 评估

```
POST /eval/run
→ { "status": "success", "results": { "metrics": { "citation_rate": 0.85, ... }, "details": [...] } }
```

---

### 2.9 系统状态

```
GET /stats
→ { "config_valid": true, "vector_store": { "document_count": 45 }, "indexed_files": [...], ... }
```

---

## 3. 错误码

| 状态码 | 含义 |
|--------|------|
| 200 | 成功 |
| 400 | 请求参数错误 |
| 404 | 资源不存在 |
| 500 | 服务器内部错误 |

---

## 4. 环境变量

| 变量 | 必填 | 默认值 |
|------|:--:|------|
| `DEEPSEEK_API_KEY` | 是 | — |
| `DEEPSEEK_MODEL` | 否 | `deepseek-v4-flash` |
| `DEEPSEEK_BASE_URL` | 否 | `https://api.deepseek.com` |
| `EMBEDDING_MODEL` | 否 | `BAAI/bge-small-zh-v1.5` |
