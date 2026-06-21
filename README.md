# ResearchFlow Agent：面向研究生的文献调研与精读智能体

## 项目简介

ResearchFlow Agent 是一个基于 Agentic RAG 技术的文献调研与精读智能体系统。研究生可以上传论文（PDF/TXT/Markdown），构建个人知识库，通过 AI Agent 进行文献问答、单篇精读摘要、多论文对比分析，系统还会自动保存用户的研究偏好，提供个性化辅助。

## 方向

**方向一：Agentic AI 原生开发**

从零构建具备实际价值的 AI Agent 系统，运用 SDD（规格驱动开发）方法论完成完整工程闭环。

## 技术栈

| 类别 | 技术 |
|------|------|
| **AI IDE** | Trae CN |
| **LLM** | DeepSeek API (deepseek-v4-flash) |
| **Agent 框架** | LangGraph |
| **LLM 集成** | LangChain / langchain-deepseek |
| **向量数据库** | Chroma |
| **Embedding** | sentence-transformers (BAAI/bge-small-zh-v1.5) |
| **前端** | Streamlit |
| **后端 API** | FastAPI |
| **文档解析** | pypdf / pymupdf |
| **记忆存储** | JSON 文件 |
| **测试** | pytest |
| **容器** | Docker |

## 目录结构

```
cs599-project/
├── docs/                          # 项目文档
│   ├── product_spec.md            # 产品规格文档
│   ├── architecture_spec.md       # 架构规格文档
│   ├── api_spec.md                # API 规格文档
│   ├── test_report.md             # 测试报告
│   └── demo_screenshots/          # Demo 截图（可选）
├── src/                           # 项目源代码
│   ├── app.py                     # Streamlit 前端入口
│   ├── config.py                  # 全局配置（环境变量）
│   ├── api/                       # FastAPI 后端
│   │   └── main.py                # API 接口定义
│   ├── agent/                     # LangGraph Agent
│   │   ├── graph.py               # 状态图定义
│   │   ├── state.py               # 状态类型
│   │   ├── nodes.py               # 六个节点实现
│   │   └── prompts.py             # LLM Prompt 模板
│   ├── tools/                     # 工具函数
│   │   ├── document_loader.py     # 文档加载（PDF/TXT/MD）
│   │   ├── retriever.py           # 检索封装
│   │   ├── paper_summarizer.py    # 论文精读与对比
│   │   ├── report_generator.py    # 研究报告生成
│   │   └── memory_store.py        # 用户偏好记忆
│   ├── rag/                       # RAG 管道
│   │   ├── chunker.py             # 文本切分
│   │   ├── embeddings.py          # Embedding 模型管理
│   │   └── vector_store.py        # Chroma 向量存储
│   └── eval/                      # 评估模块
│       ├── benchmark.json         # Benchmark 测试用例
│       └── evaluator.py           # 评估器
├── tests/                         # 测试文件
│   ├── test_upload.py             # 上传与切分测试
│   ├── test_retrieval.py          # 检索与向量存储测试
│   └── test_agent.py              # Agent 节点测试
├── data/                          # 数据目录
│   ├── uploads/                   # 上传文件
│   ├── chroma_db/                 # Chroma 持久化
│   └── memory/                    # 用户记忆
├── README.md                      # 本文件
├── requirements.txt               # Python 依赖
├── .env.example                   # 环境变量模板
├── .gitignore                     # Git 忽略规则
├── Dockerfile                     # Docker 构建文件
└── LICENSE                        # MIT 开源协议
```

## 环境搭建

### 1. 前置要求

- Python 3.11+
- pip
- Git

### 2. 克隆仓库

```bash
git clone <your-repo-url>
cd cs599-project
```

### 3. 创建虚拟环境

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. 安装依赖

```bash
pip install -r requirements.txt
```

> **注意**：首次安装 `sentence-transformers` 时会自动下载 Embedding 模型（约 100MB），请保持网络畅通。

## 环境变量配置

1. 复制环境变量模板：

```bash
cp .env.example .env
```

2. 编辑 `.env` 文件，填入你的 DeepSeek API Key：

```env
DEEPSEEK_API_KEY=sk-your-deepseek-api-key-here
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

> ⚠️ **安全提醒**：`.env` 已加入 `.gitignore`，**请勿将 API Key 提交到 Git 仓库**。

## 启动步骤

### 方式一：Streamlit 前端（推荐 Demo 使用）

```bash
streamlit run src/app.py
```

访问 [http://localhost:8501](http://localhost:8501)

### 方式二：FastAPI 后端

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

访问 [http://localhost:8000/docs](http://localhost:8000/docs) 查看 Swagger 文档

### 方式三：Docker

```bash
docker build -t researchflow-agent .
docker run -p 8501:8501 -p 8000:8000 --env-file .env researchflow-agent
```

## Demo 使用流程

### Step 1：配置

确保 `.env` 文件中的 `DEEPSEEK_API_KEY` 已正确配置。

### Step 2：启动

```bash
streamlit run src/app.py
```

### Step 3：上传文献

1. 进入 **「📤 文档上传」** Tab
2. 上传你的论文文件（PDF / TXT / Markdown）
3. 系统自动解析、切分、索引

### Step 4：文献问答

1. 进入 **「💬 文献问答」** Tab
2. 输入问题（如"这篇论文的创新点是什么？"）
3. 查看 Agent 回答（含引用来源、任务类型、评估得分）

### Step 5：论文精读

1. 进入 **「🔬 论文精读与对比」** Tab
2. 选择一篇论文 → 点击「生成精读摘要」
3. 查看结构化摘要（7 个维度）

### Step 6：多论文对比

1. 在「论文精读与对比」Tab 切换至「多论文对比」
2. 选择 2 篇以上论文 → 点击「生成对比分析」
3. 查看 Markdown 对比表格

### Step 7：配置偏好

1. 在侧边栏设置研究方向、论文筛选偏好、输出风格
2. 点击「保存偏好」

### Step 8：运行评估

1. 进入 **「📊 评估与状态」** Tab
2. 点击「运行 Benchmark」
3. 查看四项评估指标

## 测试命令

```bash
# 运行全部测试
pytest tests/ -v

# 运行特定测试文件
pytest tests/test_upload.py -v
pytest tests/test_retrieval.py -v
pytest tests/test_agent.py -v

# 运行带覆盖率
pytest tests/ -v --tb=short
```

## 项目状态

- [x] Proposal（设计文档、架构图、GitHub 仓库初始化）
- [x] MVP（核心闭环 Demo，tag: v0.1）
- [ ] Final（最终提交，含完整文档和代码）

## 学术诚信说明

- 本项目为 CS599「企业级应用软件设计与开发」课程期末大作业
- 所有代码由作者独立编写，关键逻辑附有注释
- 引用的开源工具在下方明确标注
- API Key 使用环境变量管理，未硬编码

## 引用的开源工具

| 工具 | 用途 | 许可证 |
|------|------|--------|
| [LangChain](https://github.com/langchain-ai/langchain) | LLM 应用框架 | MIT |
| [LangGraph](https://github.com/langchain-ai/langgraph) | Agent 状态机 | MIT |
| [Chroma](https://github.com/chroma-core/chroma) | 向量数据库 | Apache 2.0 |
| [Streamlit](https://github.com/streamlit/streamlit) | Web 前端 | Apache 2.0 |
| [FastAPI](https://github.com/tiangolo/fastapi) | API 框架 | MIT |
| [sentence-transformers](https://github.com/UKPLab/sentence-transformers) | Embedding 模型 | Apache 2.0 |
| [pypdf](https://github.com/py-pdf/pypdf) | PDF 解析 | BSD-3 |
| [pymupdf](https://github.com/pymupdf/PyMuPDF) | PDF 解析 | AGPL |

---

> **课程**：CS599 企业级应用软件设计与开发（AI 驱动的软件开发与 Agentic AI）
> **指导教师**：戚欣
> **学期**：2025-2026 春季
