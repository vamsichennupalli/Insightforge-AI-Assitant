"""
app.py
------
InsightForge — AI-Powered Business Intelligence Assistant
Streamlit UI with chat interface, visualizations, and evaluation dashboard.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import json
import time

from data_loader import load_sales_data, compute_summary_statistics
from knowledge_base import build_retriever
from rag_chain import build_rag_chain, DEFAULT_MODEL
from evaluator import build_eval_dataset, RAGEvaluator
from visualizations import get_all_figures

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="InsightForge — BI Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F9FAFB; }
    .stChatMessage { border-radius: 12px; }
    .metric-card {
        background: white; border-radius: 12px; padding: 16px 20px;
        border: 1px solid #E5E7EB; text-align: center;
    }
    .metric-card h3 { color: #4F46E5; font-size: 26px; margin: 0; }
    .metric-card p { color: #6B7280; font-size: 13px; margin: 4px 0 0; }
    .insight-box {
        background: linear-gradient(135deg, #EEF2FF 0%, #F0FDF4 100%);
        border-left: 4px solid #4F46E5; border-radius: 8px;
        padding: 12px 16px; margin: 8px 0;
    }
    h1 { color: #111827 !important; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 500; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Cached resources
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading data and building knowledge base...")
def init_system(model_name: str):
    df = load_sales_data("sales_data.csv")
    stats = compute_summary_statistics(df)
    retriever, _ = build_retriever("sales_data.csv")
    rag = build_rag_chain(retriever, model=model_name)
    figs = get_all_figures(df)
    eval_pairs = build_eval_dataset(stats)
    return df, stats, rag, figs, eval_pairs


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/InsightForge-BI%20Assistant-4F46E5?style=for-the-badge", use_container_width=True)
    st.markdown("---")

    st.subheader("⚙️ Configuration")
    model_name = st.selectbox(
        "Ollama Model",
        ["llama3.2", "llama3.1", "llama3", "mistral", "gemma2", "phi3"],
        index=0,
        help="Select a locally available Ollama model"
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05,
                            help="Lower = more factual, Higher = more creative")

    st.markdown("---")
    st.subheader("📋 About")
    st.markdown("""
**InsightForge** is an AI-powered Business Intelligence assistant using:
- 🔍 **RAG** — Retrieval-Augmented Generation
- 🧠 **LangChain** — orchestration & memory
- 🦙 **Ollama** — local LLM inference
- 📊 **FAISS** — vector similarity search
- 📈 **Plotly** — interactive visualizations
    """)

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.rag_ready = False
        st.rerun()

# ─────────────────────────────────────────────
# Init
# ─────────────────────────────────────────────
df, stats, rag, figs, eval_pairs = init_system(model_name)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.title("📊 InsightForge — AI Business Intelligence Assistant")
st.caption(f"Powered by Ollama ({model_name}) · RAG · LangChain · {stats['total_transactions']:,} transactions · {stats['date_range']}")

# ─────────────────────────────────────────────
# KPI cards
# ─────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="metric-card"><h3>{stats['total_sales']:,}</h3><p>Total Sales</p></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="metric-card"><h3>{stats['total_transactions']:,}</h3><p>Transactions</p></div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="metric-card"><h3>{stats['avg_sales']}</h3><p>Avg Sale Value</p></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="metric-card"><h3>{stats['top_product']}</h3><p>Top Product</p></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="metric-card"><h3>{stats['avg_satisfaction']}</h3><p>Avg Satisfaction</p></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab_chat, tab_viz, tab_eval, tab_data = st.tabs([
    "💬 AI Chat Assistant",
    "📈 Visualizations",
    "🔬 Model Evaluation",
    "🗃️ Raw Data Explorer",
])

# ───────── TAB 1: CHAT ──────────────────────
with tab_chat:
    st.subheader("Ask anything about your sales data")

    # Quick-start suggestions
    with st.expander("💡 Suggested questions", expanded=False):
        suggestions = [
            "What is the overall sales performance summary?",
            "Which product generates the most revenue and why?",
            "Compare sales performance across all four regions.",
            "What customer age group buys the most?",
            "How does customer satisfaction differ by product?",
            "What are the top trends I should act on next quarter?",
        ]
        cols = st.columns(2)
        for i, s in enumerate(suggestions):
            if cols[i % 2].button(s, key=f"sugg_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": s})
                st.rerun()

    # Chat history display
    chat_container = st.container(height=460)
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
<div class="insight-box">
👋 Hello! I'm <b>InsightForge</b>, your AI-powered BI assistant.<br>
Ask me anything about your sales data — products, regions, customer trends, or recommendations.
</div>""", unsafe_allow_html=True)
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "📊"):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("📎 Retrieved context chunks", expanded=False):
                        for j, doc in enumerate(msg["sources"]):
                            st.caption(f"Chunk {j+1} (score: {doc.metadata.get('score', 0):.3f})")
                            st.text(doc.page_content[:200] + "...")

    # Input
    if prompt := st.chat_input("Ask a business question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("🔍 Retrieving relevant data and generating insights..."):
            try:
                result = rag.ask(prompt)
                answer = result["answer"]
                sources = result["source_docs"]
            except Exception as e:
                answer = (
                    f"⚠️ **Ollama connection error**: {str(e)}\n\n"
                    "Please ensure Ollama is running locally (`ollama serve`) and "
                    f"the model `{model_name}` is pulled (`ollama pull {model_name}`)."
                )
                sources = []

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
        st.rerun()

    # Memory info
    if rag.history:
        st.caption(f"🧠 Memory: {len(rag.history)//2} turns in context")

# ───────── TAB 2: VISUALIZATIONS ────────────
with tab_viz:
    st.subheader("Sales Data Visualizations")

    viz_choice = st.radio(
        "Select chart:",
        ["Sales Trend", "Product Performance", "Regional Analysis",
         "Customer Demographics", "Satisfaction Analysis"],
        horizontal=True,
    )

    chart_map = {
        "Sales Trend":         figs["sales_trend"],
        "Product Performance": figs["product_performance"],
        "Regional Analysis":   figs["regional_analysis"],
        "Customer Demographics": figs["demographics"],
        "Satisfaction Analysis": figs["satisfaction"],
    }

    st.plotly_chart(chart_map[viz_choice], use_container_width=True)

    # Show all charts option
    if st.checkbox("Show all charts"):
        for name, fig in figs.items():
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("---")

# ───────── TAB 3: EVALUATION ────────────────
with tab_eval:
    st.subheader("Model Evaluation — QA Accuracy Assessment")
    st.markdown("""
Evaluates the RAG pipeline against **10 ground-truth Q&A pairs** derived directly from the sales statistics.
Each answer is scored on keyword overlap and numeric accuracy (0–1 scale).
    """)

    col_run, col_info = st.columns([1, 2])
    with col_run:
        run_eval = st.button("▶ Run Evaluation", type="primary", use_container_width=True)
    with col_info:
        st.info(f"📋 {len(eval_pairs)} ground-truth questions across 5 categories")

    if run_eval or "eval_results" in st.session_state:
        if run_eval:
            with st.spinner("Running evaluation... this may take a moment."):
                evaluator = RAGEvaluator(rag, eval_pairs)
                try:
                    results = evaluator.run(verbose=False)
                    summary = evaluator.summary()
                    st.session_state.eval_results = evaluator.to_dict_list()
                    st.session_state.eval_summary = summary
                except Exception as e:
                    st.error(f"Evaluation error: {e}. Ensure Ollama is running.")
                    st.stop()

        if "eval_summary" in st.session_state:
            summary = st.session_state.eval_summary
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Avg Score", f"{summary['avg_score']:.3f}")
            e2.metric("Accuracy", f"{summary['accuracy_pct']}%")
            e3.metric("Correct", f"{summary['correct_count']}/{summary['total_questions']}")
            e4.metric("Score Range", f"{summary['min_score']} – {summary['max_score']}")

            st.markdown("**Score by Category**")
            cat_df = pd.DataFrame([
                {"Category": k, "Avg Score": v, "Rating": "✅ Good" if v >= 0.5 else "⚠️ Needs work"}
                for k, v in summary["by_category"].items()
            ])
            st.dataframe(cat_df, use_container_width=True, hide_index=True)

        if "eval_results" in st.session_state:
            st.markdown("**Detailed Results**")
            results_df = pd.DataFrame(st.session_state.eval_results)
            results_df["score_bar"] = results_df["score"]

            def color_score(val):
                if val >= 0.75:
                    return "background-color: #D1FAE5"
                elif val >= 0.5:
                    return "background-color: #FEF3C7"
                else:
                    return "background-color: #FEE2E2"

            styled = (
                results_df[["question", "score", "correct", "feedback", "category"]]
                .style.applymap(color_score, subset=["score"])
            )
            st.dataframe(styled, use_container_width=True, hide_index=True, height=380)

# ───────── TAB 4: DATA EXPLORER ─────────────
with tab_data:
    st.subheader("Raw Data Explorer")
    col_f1, col_f2, col_f3 = st.columns(3)

    with col_f1:
        products = ["All"] + sorted(df["Product"].unique().tolist())
        sel_prod = st.selectbox("Product", products)
    with col_f2:
        regions = ["All"] + sorted(df["Region"].unique().tolist())
        sel_reg = st.selectbox("Region", regions)
    with col_f3:
        genders = ["All"] + sorted(df["Customer_Gender"].unique().tolist())
        sel_gender = st.selectbox("Gender", genders)

    filtered = df.copy()
    if sel_prod != "All":
        filtered = filtered[filtered["Product"] == sel_prod]
    if sel_reg != "All":
        filtered = filtered[filtered["Region"] == sel_reg]
    if sel_gender != "All":
        filtered = filtered[filtered["Customer_Gender"] == sel_gender]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} rows")
    st.dataframe(
        filtered[["Date", "Product", "Region", "Sales", "Customer_Age",
                  "Customer_Gender", "Customer_Satisfaction"]].head(500),
        use_container_width=True, height=420,
    )

    st.markdown("**Summary Statistics for filtered data**")
    st.dataframe(
        filtered[["Sales", "Customer_Age", "Customer_Satisfaction"]].describe().round(2),
        use_container_width=True,
    )
