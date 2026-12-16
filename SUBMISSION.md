# SIP Final Assignment Submission

## 1. Project Title
**Smart Career & Resume Coach (RAG + Tool-Calling AI Agent)**

## 2. Project Description
**Problem Solved:** Students and job seekers often struggle to tailor their resumes for Applicant Tracking Systems (ATS), identify missing skills for a specific Job Description (JD), and prepare for project-specific technical interviews.

**What It Does:** Smart Career & Resume Coach is an end-to-end AI career assistant where users upload their resume (PDF/TXT) and paste a target Job Description. The application indexes the resume into a vector store using RAG and provides an autonomous AI Agent that can inspect the resume, compute an ATS & JD match score with skill-gap fixes, generate tailored mock interview questions, and rewrite weak bullet points using the STAR method.

**How It Works:**
1. **Document Ingestion & RAG (`src/rag.py`):** Uploaded PDF/TXT resumes are parsed (`pypdf`), split into overlapping chunks (`RecursiveCharacterTextSplitter`), embedded using OpenAI's `text-embedding-3-small`, and stored in LangChain's `InMemoryVectorStore`.
2. **AI Agent & Tool Calling (`src/agent.py`):** A LangGraph ReAct agent (`create_react_agent` + `ChatOpenAI`) automatically selects and invokes 4 specialized tools (`search_resume`, `analyze_ats_and_jd_match`, `generate_mock_interview_questions`, `rewrite_resume_bullets`) based on the user's query.
3. **Web Interface & Security (`app.py`, `src/config.py`):** A Streamlit UI provides an interactive chat with visible tool-call traces, dedicated ATS/Interview tabs, proper OpenAI error handling, and `.env` environment variable management so API keys are never hardcoded.

## 3. Tech Used
- **Concepts:** RAG (Retrieval-Augmented Generation), AI Agents & Tool Calling
- **Frameworks & Libraries:** LangChain, LangGraph, Streamlit, PyPDF, python-dotenv, pytest
- **LLM & Embeddings API:** OpenAI API (`gpt-4o-mini` / `gpt-4o`, `text-embedding-3-small`)
- **Vector Store:** LangChain `InMemoryVectorStore`
- **Language:** Python 3.15
