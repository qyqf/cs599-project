# Architecture Spec：ResearchFlow Agent

> **版本**：v0.1
> **日期**：2026-06-21

---

## 1. 架构概览

### 1.1 分层架构

```
┌─────────────────────────────────────────────────────────────┐
│                    表现层 (Presentation)                     │
│   Streamlit UI (src/app.py)                                 │
│   4 个 Tab：上传 | 问答 | 精读 | 评估                          │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP / 直接调用
┌──────────────────────────┴──────────────────────────────────┐
│                    服务层 (Service)                          │
│   FastAPI (src/api/main.py)                                  │
│   RESTful Endpoints：/upload /chat /summarize /compare ...   │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────┴──────────────────────────────────┐
│                    智能体层 (Agent)                          │
│   LangGraph StateGraph (src/agent/)                          │
│   Planner → Retriever → Reader → Writer → Evaluator → Memory│
└───────┬──────────────────┬──────────────────┬───────────────┘
        │                  │                  │
┌───────┴───────┐  ┌───────┴───────┐  ┌───────┴───────────────┐
│   工具层 (Tools)│  │   RAG 层 (RAG) │  │   评估层 (Eval)        │
│  document_loader│  │  chunker      │  │  evaluator.py         │
│  retriever     │  │  embeddings   │  │  benchmark.json       │
│  paper_summarizer│ │  vector_store │  │                       │
│  report_generator│ │               │  │                       │
│  memory_store  │  │               │  │                       │
└───────────────┘  └───────────────┘  └───────────────────────┘
        │                  │
┌───────┴──────────────────┴──────────────────────────────────┐
│                    数据层 (Data)                             │
│   data/uploads/    data/chroma_db/    data/memory/          │
│   (原始文件)        (向量存储)          (用户偏好)             │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 设计原则

| 原则 | 说明 |
|------|------|
| **关注点分离** | 表现层、服务层、智能体层、数据层严格分层 |
| **模块化** | 每个工具和节点独立封装，可替换 |
| **容错降级** | Embedding 失败时自动回退（sentence-transformers → ONNX → TF-IDF → FakeEmbeddings） |
| **配置外部化** | 所有配置通过环境变量管理 |

---

## 2. Agent 交互流程

### 2.1 LangGraph 工作流

```
                        ┌─────────┐
                        │  START  │
                        └────┬────┘
                             │
                        ┌────▼────┐
                        │ Planner │  判断任务类型
                        │  Node   │  (qa / summarize / compare / report / memory_update)
                        └────┬────┘
                             │
                        ┌────▼────┐
                        │Retriever│  从 Chroma 检索相关文档片段
                        │  Node   │
                        └────┬────┘
                             │
                        ┌────▼────┐
                        │ Reader  │  整理检索结果 / 提取完整论文内容
                        │  Node   │
                        └────┬────┘
                             │
                        ┌────▼────┐
                        │ Writer  │  生成最终回答（含引用标注）
                        │  Node   │
                        └────┬────┘
                             │
                        ┌────▼────┐
                        │Evaluator│  检查引用完整性、是否为空、相关性
                        │  Node   │
                        └────┬────┘
                             │
                        ┌────▼────┐
                        │ Memory  │  提取并保存用户研究偏好
                        │  Node   │
                        └────┬────┘
                             │
                        ┌────▼────┐
                        │   END   │
                        └─────────┘
```

### 2.2 状态定义（ResearchState）

```python
class ResearchState(TypedDict):
    user_query: str           # 用户原始问题
    task_type: str            # Planner 判定的任务类型
    retrieved_docs: list      # Retriever 检索到的文档
    memory: dict              # 用户研究偏好
    draft_answer: str         # Reader 输出的中间结果
    final_answer: str         # Writer 输出的最终回答
    citations: list           # 引用来源列表
    evaluation: dict          # Evaluator 评估结果
    messages: list            # LangGraph 消息历史
    error: str                # 错误信息
```

### 2.3 各节点职责

| 节点 | 输入 | 输出 | LLM 调用 |
|------|------|------|---------|
| **Planner** | user_query | task_type | ✅（温度 0.1） |
| **Retriever** | user_query + task_type | retrieved_docs | ❌（Chroma 检索） |
| **Reader** | retrieved_docs + user_query | draft_answer | ✅（qa/report 任务） |
| **Writer** | draft_answer + memory | final_answer + citations | ✅（温度 0.3） |
| **Evaluator** | final_answer + user_query | evaluation | ✅（温度 0.1） |
| **Memory** | user_query + current_memory | memory | ✅（温度 0.1） |

---

## 3. 数据流设计

### 3.1 文档索引流程

```
用户上传文件
    │
    ▼
保存到 data/uploads/
    │
    ▼
load_document(file_path)
    ├── .txt/.md → 直接读取
    └── .pdf → pymupdf 解析（回退 pypdf）
    │
    ▼
split_document(text, source_file)
    → 递归分割 (chunk_size=500, overlap=50)
    │
    ▼
get_embeddings() → sentence-transformers / TF-IDF 后备
    │
    ▼
add_documents_to_vector_store(chunks)
    → Chroma.add_texts()
```

### 3.2 问答流程

```
用户问题
    │
    ▼
run_agent(user_query)
    │
    ├── 1. Planner Node: LLM 判断任务类型
    ├── 2. Retriever Node: Chroma.similarity_search_with_score(query, k=5)
    ├── 3. Reader Node: LLM 整理检索结果
    ├── 4. Writer Node: LLM 生成回答 + 提取引用
    ├── 5. Evaluator Node: LLM + 规则检查质量
    └── 6. Memory Node: LLM 提取偏好 + JSON 持久化
    │
    ▼
返回 {final_answer, citations, evaluation, memory, task_type}
```

---

## 4. 技术选型理由

| 技术 | 选型理由 |
|------|---------|
| **LangGraph** | 课程推荐，支持 ReAct 模式，状态管理天然适合多步推理 |
| **DeepSeek API** | 课程推荐 LLM，中文能力强，性价比高 |
| **Chroma** | 轻量级本地向量数据库，无需额外部署 |
| **sentence-transformers** | 免费开源 Embedding，本地运行，离线可用 |
| **Streamlit** | 快速构建 Demo UI，适合课程展示 |
| **FastAPI** | 保留 API 接口，展示完整工程架构 |
| **JSON 记忆** | 轻量合理，适合 Demo 阶段，可平滑升级到向量记忆 |
