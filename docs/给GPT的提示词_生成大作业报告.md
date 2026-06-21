# 提示词：请帮我生成 CS599 期末大作业报告

> 将此文档全文发送给 GPT-4 / Claude，要求输出完整的报告 Markdown 文档。

---

## 一、任务说明

你是一位计算机专业硕士研究生，正在完成「企业级应用软件设计与开发（AI 驱动的软件开发与 Agentic AI）」课程的期末大作业。请根据下方提供的项目资料，生成一份完整、正式、学术风格的大作业报告。

**输出要求：**

1. 语言：**中文**，风格正式，适合交给大学老师评阅
2. 格式：**Markdown**，直接输出全文，不要省略
3. 结构：严格按下方要求的七大章节组织
4. 图文并茂：在需要的位置标注 `[图X-1: xxx]` 占位符（后续学生会替换为实际截图）
5. 字数：每章不少于 300 字，总计不少于 3000 字
6. 章节必须包含书签/导航信息（Markdown 标题层级）

---

## 二、封面页信息

```
课程名称：企业级应用软件设计与开发
项目名称：ResearchFlow Agent：面向研究生的文献调研与精读智能体
方向：方向一——Agentic AI 原生开发
学号：[请填写]
姓名：[请填写]
专业：计算机技术 / 软件工程 [选其一]
指导教师：戚欣
提交日期：2026 年 6 月 22 日
```

---

## 三、报告章节要求（来自老师）

必须严格按照以下七章组织，每章对应分值标注：

### 一、选题背景与设计思想（20 分）
内容要求：问题定义、现有方案不足（或原始系统分析）、项目价值、技术路线

### 二、Specs 规格文档（20 分）
内容要求：Product Spec / Architecture Spec / API Spec（SDD 核心）
> 下方已提供完整的产品规格、架构规格、API 规格文档，请据此总结提炼。

### 三、系统架构与设计（15 分）
内容要求：核心架构图、Agent 交互流程、数据流设计。少量文字，图文并茂
> 下方已提供完整的架构规格文档，请提炼核心内容。

### 四、关键实现与代码展示（15 分）
内容要求：Agent 核心循环、工具定义、配置文件、AI IDE 使用截图
> 下方提供了关键代码片段和模块说明，请整理并标注截图占位符。

### 五、测试与评估（10 分）
内容要求：功能测试、Agent 行为评估、Benchmark、Demo 截图/录屏
> 下方已提供完整测试报告，请总结提炼。

### 六、系统升级与扩展（10 分）
内容要求：可扩展架构、下一阶段计划、AI 能力演进路径
> 你需要在现有架构基础上，合理展望 3-5 个扩展方向。

### 七、课程总结（10 分）
内容要求：个人收获、工程思维转变、对课程的建议
> 以第一人称撰写，体现从"代码编写者"到"智能体编排者"的思维转变。

---

## 四、项目资料

### 4.1 项目概述

**项目名称**：ResearchFlow Agent：面向研究生的文献调研与精读智能体

**项目方向**：方向一——Agentic AI 原生开发

**项目目标**：实现一个轻量级 Agentic RAG 系统，支持研究生上传论文或课程资料，构建本地知识库，并通过 Agent 完成文献问答、单篇精读摘要、多论文对比、研究偏好记忆和简单评估。

**技术栈**：DeepSeek API (deepseek-v4-flash) | LangGraph | LangChain/langchain-deepseek | Chroma | sentence-transformers / TF-IDF 后备 | Streamlit | FastAPI | pypdf/pymupdf | pytest | Docker

### 4.2 核心功能

1. **文档上传与知识库构建**：上传 PDF/TXT/Markdown → 文本解析 → Chunk 切分 → Embedding → Chroma
2. **Agent 文献问答**：Planner → Retriever → Reader → Writer → Evaluator → Memory 六阶段处理
3. **单篇论文精读**：七维结构化摘要（研究问题、方法框架、实验设置、主要结果、创新点、局限性、与研究方向的关系）
4. **多论文对比**：Markdown 对比表格（论文标题、研究场景、核心问题、方法、实验、结果、保留建议）
5. **用户偏好记忆**：JSON 持久化 research_topic / paper_filter_preference / output_style
6. **Benchmark 评估**：7 题 + citation_rate / keyword_hit_rate / task_success_rate / empty_answer_rate

### 4.3 架构设计

分层架构：表现层(Streamlit) → 服务层(FastAPI) → 智能体层(LangGraph 6节点) → 工具层+RAG层 → 数据层(Chroma+JSON)

Agent 工作流：START → Planner → Retriever → Reader → Writer → Evaluator → Memory → END

四级 Embedding 容错：sentence-transformers → ONNX → TF-IDF → FakeEmbeddings

### 4.4 关键代码模块

```
src/
├── app.py              # Streamlit 4 Tab 前端
├── config.py           # 环境变量全局配置
├── api/main.py         # FastAPI 10 接口
├── agent/              # LangGraph Agent
│   ├── graph.py        # 状态图定义
│   ├── state.py        # ResearchState (8字段)
│   ├── nodes.py        # 六节点实现
│   └── prompts.py      # Prompt 模板
├── tools/              # 工具函数
│   ├── document_loader.py
│   ├── retriever.py
│   ├── paper_summarizer.py
│   ├── report_generator.py
│   └── memory_store.py
├── rag/                # RAG 管道
│   ├── chunker.py
│   ├── embeddings.py
│   └── vector_store.py
└── eval/               # 评估
    ├── benchmark.json
    └── evaluator.py
```

### 4.5 测试结果

17 个单元测试全部通过。Benchmark 含 7 个问题，自动化评估 4 项指标。

### 4.6 核心技术要素覆盖

课程要求至少 4 项，本项目实现 5 项：
1. SDD 规格驱动开发（Product/Architecture/API 三份 Spec）
2. 工具使用/Function Calling（9 个工具函数）
3. 记忆机制（JSON + Memory Node）
4. 状态管理与多步骤推理（LangGraph 六节点链式工作流）
5. 可观测性与评估（Benchmark + 日志）

### 4.7 加分项

- ✅ 融合 Agentic RAG 前沿技术
- ✅ 生产级水平（四级容错 + 日志 + Benchmark + 安全防护）

---

## 五、请开始生成报告

请以 Markdown 格式输出完整的七大章节内容。

**重要提醒：**
- 不要输出"略"、"此处省略"等字样，每章必须完整撰写
- 使用 `[图X-1: 描述]` 标注需要插入截图的位置
- 封面页和目录页也要包含
- 第六、第七章请你基于合理的推测自由发挥，站在计算机专业研究生的视角撰写
- 总字数不少于 3000 字
