"""Streamlit web interface for Smart Career & Resume Coach."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.agent import CareerCoachAgent, format_api_error
from src.config import load_config
from src.rag import ResumeVectorStore, extract_text_from_bytes

SAMPLE_DIR = Path(__file__).parent / "sample_data"

st.set_page_config(
    page_title="Smart Career & Resume Coach",
    page_icon="🎯",
    layout="wide",
)


def _read_sample_file(filename: str) -> str:
    path = SAMPLE_DIR / filename
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _init_session_state() -> None:
    defaults = {
        "resume_text": "",
        "resume_name": "",
        "job_description": "",
        "vector_store": None,
        "chunk_count": 0,
        "chat_history": [],
        "ats_report": "",
        "interview_output": "",
        "bullets_output": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _build_agent(api_key: str, model_name: str) -> CareerCoachAgent:
    return CareerCoachAgent(
        api_key=api_key,
        model_name=model_name,
        vector_store=st.session_state.vector_store,
        resume_text=st.session_state.resume_text,
        job_description=st.session_state.job_description,
    )


def _index_resume(api_key: str, embedding_model: str) -> None:
    if not api_key:
        st.sidebar.error("Please provide an OpenAI API key first.")
        return
    if not st.session_state.resume_text.strip():
        st.sidebar.error("Please upload a resume or load the sample resume first.")
        return
    try:
        with st.spinner("Chunking resume and generating OpenAI embeddings..."):
            vs = ResumeVectorStore(api_key=api_key, embedding_model=embedding_model)
            count = vs.index_text(st.session_state.resume_text)
            st.session_state.vector_store = vs
            st.session_state.chunk_count = count
        st.sidebar.success(f"Indexed {count} resume chunks into vector store!")
    except Exception as exc:
        st.sidebar.error(format_api_error(exc))


_init_session_state()

# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ Setup & Data")

    env_cfg = load_config()
    if env_cfg.openai_api_key:
        st.success("API Key loaded from `.env`")
        user_api_key = st.text_input(
            "Override OpenAI API Key (optional)",
            type="password",
            placeholder="sk-...",
        )
    else:
        user_api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Stored only in session memory. Prefer setting OPENAI_API_KEY in .env.",
        )

    model_choice = st.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    cfg = load_config(override_api_key=user_api_key or None, override_model=model_choice)

    st.divider()
    st.subheader("1. Upload Resume")
    uploaded_file = st.file_uploader("PDF or TXT Resume", type=["pdf", "txt", "md"])
    if uploaded_file is not None:
        try:
            extracted = extract_text_from_bytes(uploaded_file.getvalue(), uploaded_file.name)
            if extracted != st.session_state.resume_text:
                st.session_state.resume_text = extracted
                st.session_state.resume_name = uploaded_file.name
                st.session_state.vector_store = None
                st.session_state.chunk_count = 0
            st.caption(f"Loaded: `{uploaded_file.name}` ({len(extracted)} chars)")
        except Exception as exc:
            st.error(str(exc))

    if st.button("📄 Load Sample Resume", use_container_width=True):
        st.session_state.resume_text = _read_sample_file("sample_resume.txt")
        st.session_state.resume_name = "sample_resume.txt"
        st.session_state.vector_store = None
        st.session_state.chunk_count = 0
        st.rerun()

    st.subheader("2. Target Job Description")
    if st.button("💼 Load Sample JD", use_container_width=True):
        st.session_state.job_description = _read_sample_file("sample_jd.txt")
        st.rerun()

    st.session_state.job_description = st.text_area(
        "Paste Job Description (optional)",
        value=st.session_state.job_description,
        height=150,
        placeholder="Paste the target role requirements here...",
    )

    st.divider()
    if st.button("🚀 Index Resume (RAG)", type="primary", use_container_width=True):
        _index_resume(cfg.openai_api_key, cfg.embedding_model)


# --- Main Header ---
st.title("🎯 Smart Career & Resume Coach")
st.caption("RAG (OpenAI Embeddings + Vector Store) + LangGraph Tool-Calling Agent + Streamlit")

col1, col2, col3 = st.columns(3)
col1.metric("Resume", st.session_state.resume_name or "Not loaded")
col2.metric("RAG Vector Chunks", st.session_state.chunk_count)
col3.metric("Agent Status", "Ready" if st.session_state.vector_store else "Needs Indexing")

if not st.session_state.vector_store:
    st.info(
        "👈 **Get started:** Add your `OPENAI_API_KEY` (or set it in `.env`), upload a resume or click **Load Sample Resume**, "
        "and click **Index Resume (RAG)** in the sidebar."
    )

tab_chat, tab_ats, tab_prep = st.tabs(
    ["💬 AI Career Agent", "📊 ATS & JD Match", "🎤 Interview & Bullet Rewriter"]
)

# --- Tab 1: AI Career Agent Chat ---
with tab_chat:
    st.markdown("Ask anything about your resume, ATS score, skill gaps, or interview prep. The agent automatically selects the right tool.")

    quick_cols = st.columns(3)
    quick_prompt = None
    if quick_cols[0].button("Check my ATS & JD match", use_container_width=True):
        quick_prompt = "Analyze my resume against the target Job Description and give me my ATS match score and top fixes."
    if quick_cols[1].button("Ask me 5 interview questions", use_container_width=True):
        quick_prompt = "Generate 5 medium-difficulty mock interview questions based on my resume projects and the JD."
    if quick_cols[2].button("Improve my project bullets", use_container_width=True):
        quick_prompt = "Find my project descriptions in the resume and rewrite them using the STAR method."

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tool_calls"):
                with st.expander(f"🛠️ Agent Tool Calls ({len(msg['tool_calls'])})"):
                    for tc in msg["tool_calls"]:
                        st.markdown(f"**Tool:** `{tc['name']}` | **Args:** `{tc['args']}`")
                        st.text(tc["output"][:600] + ("..." if len(tc["output"]) > 600 else ""))

    user_input = st.chat_input("Ask your Career Coach...") or quick_prompt
    if user_input:
        if not cfg.openai_api_key:
            st.error("Please configure your OpenAI API key in the sidebar or `.env`.")
        elif not st.session_state.vector_store:
            st.warning("Please index your resume first using **Index Resume (RAG)** in the sidebar.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Agent is reasoning and calling tools..."):
                    try:
                        agent = _build_agent(cfg.openai_api_key, cfg.chat_model)
                        resp = agent.run(user_input, chat_history=st.session_state.chat_history[:-1])
                        st.markdown(resp.answer)
                        if resp.tool_calls:
                            with st.expander(f"🛠️ Agent Tool Calls ({len(resp.tool_calls)})"):
                                for tc in resp.tool_calls:
                                    st.markdown(f"**Tool:** `{tc['name']}` | **Args:** `{tc['args']}`")
                                    st.text(tc["output"][:600] + ("..." if len(tc["output"]) > 600 else ""))
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": resp.answer,
                                "tool_calls": resp.tool_calls,
                            }
                        )
                    except Exception as exc:
                        st.error(str(exc))

# --- Tab 2: ATS & JD Match ---
with tab_ats:
    st.subheader("ATS Compatibility & Job Description Match")
    if st.button("🔍 Run ATS & JD Match Analysis", type="primary"):
        if not cfg.openai_api_key or not st.session_state.vector_store:
            st.warning("Please configure your API key and index your resume first.")
        else:
            with st.spinner("Analyzing resume vs. Job Description..."):
                try:
                    agent = _build_agent(cfg.openai_api_key, cfg.chat_model)
                    resp = agent.run(
                        "Run `analyze_ats_and_jd_match` with focus_area='overall' and present the full report clearly."
                    )
                    st.session_state.ats_report = resp.answer
                except Exception as exc:
                    st.error(str(exc))

    if st.session_state.ats_report:
        st.markdown(st.session_state.ats_report)

    if st.session_state.vector_store:
        with st.expander("📦 Inspect Indexed RAG Chunks"):
            for idx, chunk in enumerate(st.session_state.vector_store.chunks):
                st.markdown(f"**Chunk {idx}**")
                st.code(chunk, language="text")

# --- Tab 3: Mock Interview & Bullet Rewriter ---
with tab_prep:
    left, right = st.columns(2)

    with left:
        st.subheader("🎤 Tailored Mock Interview")
        difficulty = st.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
        q_count = st.slider("Number of Questions", min_value=3, max_value=8, value=5)
        if st.button("Generate Interview Questions", type="primary", use_container_width=True):
            if not cfg.openai_api_key or not st.session_state.vector_store:
                st.warning("Please configure your API key and index your resume first.")
            else:
                with st.spinner("Generating tailored questions..."):
                    try:
                        agent = _build_agent(cfg.openai_api_key, cfg.chat_model)
                        resp = agent.run(
                            f"Call `generate_mock_interview_questions` with difficulty='{difficulty}' and count={q_count}."
                        )
                        st.session_state.interview_output = resp.answer
                    except Exception as exc:
                        st.error(str(exc))
        if st.session_state.interview_output:
            st.markdown(st.session_state.interview_output)

    with right:
        st.subheader("✍️ STAR Bullet Rewriter")
        bullets_input = st.text_area(
            "Paste resume bullet points to improve",
            height=140,
            placeholder="- Built a chatbot using Python and OpenAI.\n- Worked on a web dashboard for attendance.",
        )
        if st.button("Rewrite with STAR Method", type="primary", use_container_width=True):
            if not cfg.openai_api_key or not st.session_state.vector_store:
                st.warning("Please configure your API key and index your resume first.")
            elif not bullets_input.strip():
                st.warning("Please enter at least one bullet point to rewrite.")
            else:
                with st.spinner("Rewriting bullets..."):
                    try:
                        agent = _build_agent(cfg.openai_api_key, cfg.chat_model)
                        resp = agent.run(
                            f"Use `rewrite_resume_bullets` to improve these bullets:\n{bullets_input}"
                        )
                        st.session_state.bullets_output = resp.answer
                    except Exception as exc:
                        st.error(str(exc))
        if st.session_state.bullets_output:
            st.markdown(st.session_state.bullets_output)
