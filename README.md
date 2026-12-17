# Smart Career & Resume Coach

🚀 **Live Demo (Vercel):** https://smart-career-coach-six.vercel.app  
📦 **GitHub Repository:** https://github.com/anshjaiswal2562-dot/PROJECT

An end-to-end AI Career Assistant built for the **SIP Final Assignment (Modern AI Engineering and Tools, 2026)**. It combines **RAG (Retrieval-Augmented Generation)** with a **LangGraph Tool-Calling AI Agent**, powered by the **OpenAI API** and **FastAPI / Streamlit** web interfaces.

## Features
- **RAG Pipeline (`src/rag.py`)**: Extracts text from PDF/TXT resumes, splits it into semantic chunks (`RecursiveCharacterTextSplitter`), generates embeddings via OpenAI (`text-embedding-3-small`), and indexes them in LangChain's `InMemoryVectorStore` for similarity search.
- **LangGraph Tool-Calling Agent (`src/agent.py`)**: Uses `create_react_agent` with `ChatOpenAI` (`gpt-4o-mini` / `gpt-4o`) and 4 custom tools:
  1. `search_resume` — Semantic RAG lookup over indexed resume chunks.
  2. `analyze_ats_and_jd_match` — ATS compatibility score, matched keywords, skill gaps, and top fixes against a target Job Description.
  3. `generate_mock_interview_questions` — Tailored technical & behavioral questions grounded in the candidate's projects and JD.
  4. `rewrite_resume_bullets` — Rewrites weak bullet points into high-impact STAR-format bullets.
- **Interactive Streamlit UI (`app.py`)**: Includes live Agent Chat with visible tool-call traces, one-click ATS & JD Match report, Mock Interview generator, STAR Bullet Rewriter, and built-in sample data for instant demos.
- **Secure & Resilient**: Loads `OPENAI_API_KEY` from `.env` (`python-dotenv`) and handles authentication, rate-limit, and network errors gracefully.

## Setup & Run

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Configure environment variables
copy .env.example .env
# Edit .env and set your OPENAI_API_KEY

# 3. Run the Streamlit app
streamlit run app.py
```

## Run Tests

```powershell
pytest
```
