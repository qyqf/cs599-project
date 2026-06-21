"""
Streamlit 前端页面

ResearchFlow Agent 的 Web 界面，提供四个主要功能 Tab：
1. 文档上传与知识库构建
2. 文献问答
3. 论文精读 / 多论文对比
4. 评估与系统状态
"""

import logging
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.config import ensure_directories, validate_config, UPLOAD_DIR
from src.tools.document_loader import load_document
from src.rag.chunker import split_document
from src.rag.vector_store import add_documents_to_vector_store, clear_vector_store, get_vector_store_stats
from src.rag.embeddings import is_using_fallback, get_embedding_dimension
from src.agent.graph import run_agent
from src.tools.paper_summarizer import summarize_paper, compare_papers
from src.tools.memory_store import load_memory, save_memory, set_memory_value, reset_memory
from src.tools.retriever import list_indexed_files, get_document_count
from src.eval.evaluator import run_benchmark
from src.tools.report_generator import generate_markdown_report

# ── 页面配置 ─────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchFlow Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 初始化 ───────────────────────────────────────────────────
ensure_directories()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# ── 侧边栏 ───────────────────────────────────────────────────
def render_sidebar():
    """渲染侧边栏：配置状态和用户偏好。"""
    with st.sidebar:
        st.title("📚 ResearchFlow Agent")
        st.caption("面向研究生的文献调研与精读智能体")

        st.divider()

        # 配置状态
        st.subheader("🔧 系统状态")
        issues = validate_config()
        if issues:
            st.error("⚠️ 配置问题")
            for issue in issues:
                st.warning(issue)
        else:
            st.success("✅ DeepSeek API 已配置")

        # Embedding 状态
        if is_using_fallback():
            st.warning("⚠️ 使用简化 Embedding\n建议安装 sentence-transformers")
        else:
            dim = get_embedding_dimension()
            st.success(f"✅ Embedding 模型已加载 ({dim}维)")

        # 知识库状态
        doc_count = get_document_count()
        files = list_indexed_files()
        st.metric("已索引文档片段", doc_count)
        if files:
            st.caption(f"已索引文件: {len(files)} 个")

        st.divider()

        # 用户偏好
        st.subheader("🎯 用户研究偏好")
        memory = load_memory()

        new_topic = st.text_input(
            "研究方向",
            value=memory.get("research_topic", ""),
            placeholder="例如：Internet of Agents",
        )
        new_filter = st.text_area(
            "论文筛选偏好",
            value=memory.get("paper_filter_preference", ""),
            placeholder="例如：不要综述类，偏应用场景",
            height=68,
        )
        new_style = st.selectbox(
            "输出风格",
            options=["中文，结构化，适合交给老师看", "中文，简洁", "英文，学术风格"],
            index=0 if memory.get("output_style", "").startswith("中文，结构化") else 0,
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 保存偏好", use_container_width=True):
                memory["research_topic"] = new_topic
                memory["paper_filter_preference"] = new_filter
                memory["output_style"] = new_style
                save_memory(memory)
                st.toast("✅ 偏好已保存")

        with col2:
            if st.button("🔄 重置", use_container_width=True):
                reset_memory()
                st.rerun()


# ── Tab 1: 文档上传与知识库构建 ─────────────────────────────
def render_upload_tab():
    """渲染文档上传与知识库构建页面。"""
    st.header("📤 文档上传与知识库构建")

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("上传文档")
        uploaded_files = st.file_uploader(
            "支持 PDF、TXT、Markdown 格式",
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
            key="uploader",
        )

        if uploaded_files:
            for uf in uploaded_files:
                # 保存文件
                file_path = UPLOAD_DIR / uf.name
                file_path.write_bytes(uf.getvalue())

                # 加载并索引
                with st.spinner(f"正在处理 {uf.name}..."):
                    text = load_document(str(file_path))
                    if text:
                        chunks = split_document(text, uf.name)
                        count = add_documents_to_vector_store(chunks)
                        st.success(f"✅ {uf.name} — {len(chunks)} 个片段已索引")
                    else:
                        st.error(f"❌ {uf.name} — 加载失败")

        st.divider()

        # 批量索引已上传但未索引的文件
        st.subheader("索引已有文件")
        if UPLOAD_DIR.exists():
            unindexed = []
            indexed = set(list_indexed_files())
            for f in UPLOAD_DIR.iterdir():
                if f.is_file() and f.name not in indexed:
                    unindexed.append(f)

            if unindexed:
                st.info(f"发现 {len(unindexed)} 个未索引文件")
                if st.button("📥 全部索引"):
                    for f in unindexed:
                        with st.spinner(f"索引 {f.name}..."):
                            text = load_document(str(f))
                            if text:
                                chunks = split_document(text, f.name)
                                add_documents_to_vector_store(chunks)
                    st.rerun()
            else:
                st.success("所有文件已索引")

    with col2:
        st.subheader("📊 知识库状态")
        stats = get_vector_store_stats()
        st.metric("文档片段数", stats.get("document_count", 0))
        st.metric("状态", stats.get("status", "未知"))

        st.subheader("📋 已索引文件")
        files = list_indexed_files()
        if files:
            for f in files:
                st.text(f"📄 {f}")
        else:
            st.info("暂无已索引文件")

        if files:
            st.divider()
            if st.button("🗑️ 清空知识库", type="secondary"):
                clear_vector_store()
                st.rerun()


# ── Tab 2: 文献问答 ──────────────────────────────────────────
def render_qa_tab():
    """渲染文献问答页面。"""
    st.header("💬 文献问答")

    files = list_indexed_files()
    if not files:
        st.warning("⚠️ 知识库为空，请先在「文档上传」页面上传并索引文献。")
        return

    # 输入区
    query = st.text_area(
        "输入你的问题",
        placeholder="例如：这些论文中提出的方法有哪些共同点？哪些方法在实验中表现最好？",
        height=100,
    )

    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        submit_btn = st.button("🚀 提交问题", type="primary", use_container_width=True)
    with col2:
        clear_btn = st.button("🔄 清空", use_container_width=True)

    if clear_btn:
        st.session_state.qa_result = None
        st.rerun()

    # 处理查询
    if submit_btn and query.strip():
        with st.spinner("Agent 处理中...\n\nPlanner → Retriever → Reader → Writer → Evaluator → Memory"):
            try:
                result = run_agent(query)

                st.divider()

                # 元信息
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("任务类型", result.get("task_type", "未知"))
                with col2:
                    eval_data = result.get("evaluation", {})
                    score = eval_data.get("score", 0)
                    st.metric("评估得分", f"{score}/100")
                with col3:
                    st.metric("引用数", len(result.get("citations", [])))

                # 引用检查
                eval_data = result.get("evaluation", {})
                if eval_data.get("has_citation"):
                    st.success("✅ 已包含引用标注")
                else:
                    st.warning("⚠️ 未检测到引用标注")

                # 回答
                st.subheader("📝 回答")
                st.markdown(result.get("final_answer", "无回答"))

                # 引用列表
                citations = result.get("citations", [])
                if citations:
                    with st.expander("📎 引用来源"):
                        for i, c in enumerate(citations, 1):
                            st.markdown(
                                f"**[{i}] {c.get('source_file', '未知')}**\n\n"
                                f"> {c.get('content_preview', '')[:200]}..."
                            )

                # 错误信息
                if result.get("error"):
                    st.error(f"⚠️ 错误: {result['error']}")

            except ValueError as e:
                st.error(f"❌ 配置错误: {e}")
                st.info("请在 .env 文件中设置 DEEPSEEK_API_KEY")
            except Exception as e:
                st.error(f"❌ Agent 运行失败: {e}")


# ── Tab 3: 论文精读 / 多论文对比 ────────────────────────────
def render_reading_tab():
    """渲染论文精读和多论文对比页面。"""
    st.header("🔬 论文精读与对比")

    files = list_indexed_files()
    if not files:
        st.warning("⚠️ 知识库为空，请先在「文档上传」页面上传并索引文献。")
        return

    tab1, tab2 = st.tabs(["📖 单篇精读", "📊 多论文对比"])

    # 单篇精读
    with tab1:
        st.subheader("单篇论文精读摘要")
        selected_file = st.selectbox("选择论文", files, key="summarize_select")

        if st.button("🔍 生成精读摘要", type="primary"):
            with st.spinner(f"正在精读 {selected_file}..."):
                try:
                    summary = summarize_paper(selected_file)
                    st.markdown(summary)
                except Exception as e:
                    st.error(f"生成失败: {e}")

    # 多论文对比
    with tab2:
        st.subheader("多论文对比分析")
        selected_files = st.multiselect(
            "选择多篇论文（至少 2 篇）",
            files,
            key="compare_select",
        )

        if st.button("📊 生成对比分析", type="primary") and len(selected_files) >= 2:
            with st.spinner("正在对比分析..."):
                try:
                    comparison = compare_papers(selected_files)
                    st.markdown(comparison)
                except Exception as e:
                    st.error(f"生成失败: {e}")

    # 研究报告
    st.divider()
    st.subheader("📋 生成综合研究报告")
    col1, col2 = st.columns([3, 1])
    with col1:
        report_topic = st.text_input("报告主题（留空使用用户研究方向）", placeholder="例如：多智能体协作")
    with col2:
        st.write("")
        st.write("")
        if st.button("📝 生成报告", type="primary", use_container_width=True):
            with st.spinner("正在生成研究报告..."):
                try:
                    report = generate_markdown_report(report_topic)
                    st.markdown(report)

                    # 下载按钮
                    st.download_button(
                        "⬇️ 下载报告 (Markdown)",
                        data=report,
                        file_name=f"research_report_{report_topic or 'topic'}.md",
                        mime="text/markdown",
                    )
                except Exception as e:
                    st.error(f"生成失败: {e}")


# ── Tab 4: 评估与系统状态 ────────────────────────────────────
def render_eval_tab():
    """渲染评估与系统状态页面。"""
    st.header("📊 评估与系统状态")

    # 系统状态
    st.subheader("🔧 系统配置状态")
    col1, col2, col3, col4 = st.columns(4)

    issues = validate_config()
    with col1:
        st.metric("API 配置", "✅ 正常" if not issues else "❌ 异常")
    with col2:
        emb_status = "⚠️ 简化" if is_using_fallback() else "✅ 正常"
        st.metric("Embedding", emb_status)
    with col3:
        st.metric("文档片段数", get_document_count())
    with col4:
        st.metric("已索引文件", len(list_indexed_files()))

    # Benchmark
    st.divider()
    st.subheader("🏆 Benchmark 评估")

    if st.button("▶️ 运行 Benchmark", type="primary"):
        with st.spinner("正在运行评估..."):
            try:
                results = run_benchmark()
                metrics = results.get("metrics", {})

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("引用率 (Citation Rate)", f"{metrics.get('citation_rate', 0):.1%}")
                with col2:
                    st.metric("关键词命中率 (Keyword Hit)", f"{metrics.get('keyword_hit_rate', 0):.1%}")
                with col3:
                    st.metric("任务成功率 (Task Success)", f"{metrics.get('task_success_rate', 0):.1%}")
                with col4:
                    st.metric("空回答率 (Empty Answer)", f"{metrics.get('empty_answer_rate', 0):.1%}")

                st.subheader("各问题详情")
                for item in results.get("details", []):
                    with st.expander(
                        f"{'✅' if item.get('success') else '❌'} {item.get('query', '')[:80]}"
                    ):
                        st.write(f"**任务类型**: {item.get('task_type', 'N/A')}")
                        st.write(f"**有引用**: {item.get('has_citation', False)}")
                        st.write(f"**关键词命中**: {item.get('keyword_hit', False)}")
                        st.write(f"**回答**: {item.get('answer', '')[:300]}...")

            except Exception as e:
                st.error(f"评估运行失败: {e}")

    # 记忆查看
    st.divider()
    st.subheader("🧠 用户偏好记忆")
    memory = load_memory()
    st.json(memory)


# ── 主入口 ───────────────────────────────────────────────────
def main():
    """Streamlit 主入口。"""
    render_sidebar()

    tabs = st.tabs([
        "📤 文档上传",
        "💬 文献问答",
        "🔬 论文精读与对比",
        "📊 评估与状态",
    ])

    with tabs[0]:
        render_upload_tab()
    with tabs[1]:
        render_qa_tab()
    with tabs[2]:
        render_reading_tab()
    with tabs[3]:
        render_eval_tab()


if __name__ == "__main__":
    main()
