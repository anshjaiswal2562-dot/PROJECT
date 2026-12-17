"""Offline / No-API-Key RAG and Rule-Based Career Agent fallback.

Allows the app to run end-to-end without an OpenAI API key using local
TF-IDF similarity search and deterministic career analysis tools.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.agent import AgentResponse

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "you", "your", "using", "used", "build", "built", "work",
    "worked", "role", "responsibilities", "required", "skills", "experience",
    "bonus", "strong", "proficiency", "hands", "familiarity", "clean", "modular",
}

TECH_KEYWORDS = [
    "python", "java", "c++", "javascript", "typescript", "sql", "nosql", "react",
    "node", "fastapi", "flask", "django", "streamlit", "langchain", "langgraph",
    "openai", "gemini", "llm", "rag", "faiss", "chromadb", "vector", "embeddings",
    "prompt engineering", "scikit-learn", "pytorch", "tensorflow", "docker", "git",
    "rest", "api", "apis", "aws", "azure", "gcp", "vercel", "html", "css", "tailwind",
    "sqlite", "postgresql", "mongodb", "redis", "mcp", "n8n", "testing", "pytest",
    "ci/cd", "linux", "machine learning", "deep learning", "nlp", "agents",
]


def _tokenize(text: str) -> list[str]:
    return [
        tok for tok in re.findall(r"[a-zA-Z0-9+#./-]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


class LocalResumeVectorStore:
    """Pure-Python TF-IDF vector store for local semantic-style resume retrieval."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.chunks: list[str] = []
        self._tfidf_vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}

    def index_text(self, text: str) -> int:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot index empty resume text.")
        self.chunks = self.splitter.split_text(cleaned)
        tokenized_chunks = [_tokenize(c) for c in self.chunks]

        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_chunks:
            doc_freq.update(set(tokens))

        num_docs = len(self.chunks)
        self._idf = {
            term: math.log((num_docs + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }

        self._tfidf_vectors = []
        for tokens in tokenized_chunks:
            tf = Counter(tokens)
            total = max(len(tokens), 1)
            vec = {term: (count / total) * self._idf.get(term, 1.0) for term, count in tf.items()}
            self._tfidf_vectors.append(vec)

        return len(self.chunks)

    def search(self, query: str, k: int = 4) -> list[dict[str, str | float]]:
        if not self.chunks:
            raise RuntimeError("Resume has not been indexed yet.")

        q_tokens = _tokenize(query)
        q_tf = Counter(q_tokens)
        q_total = max(len(q_tokens), 1)
        q_vec = {term: (count / q_total) * self._idf.get(term, 1.0) for term, count in q_tf.items()}

        scored: list[tuple[float, int]] = []
        for idx, doc_vec in enumerate(self._tfidf_vectors):
            dot = sum(q_vec.get(t, 0.0) * w for t, w in doc_vec.items())
            q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
            d_norm = math.sqrt(sum(v * v for v in doc_vec.values())) or 1.0
            sim = dot / (q_norm * d_norm)
            scored.append((sim, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "content": self.chunks[idx],
                "chunk_id": idx,
                "score": round(float(sim), 4),
            }
            for sim, idx in scored[:k]
        ]


def _extract_keywords(text: str) -> list[str]:
    lower = text.lower()
    found = [kw for kw in TECH_KEYWORDS if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", lower)]
    return found


def _extract_projects(resume_text: str) -> list[str]:
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    projects: list[str] = []
    for line in lines:
        if re.match(r"^(\d+[\.\)]\s+|[•\-\*]\s+)", line) and len(line) > 15:
            projects.append(re.sub(r"^(\d+[\.\)]\s+|[•\-\*]\s+)", "", line))
    return projects[:5]


class OfflineCareerCoachAgent:
    """Zero-API-key career agent that mirrors the CareerCoachAgent tool interface."""

    def __init__(
        self,
        vector_store: LocalResumeVectorStore,
        resume_text: str,
        job_description: str = "",
    ) -> None:
        self.vector_store = vector_store
        self.resume_text = resume_text
        self.job_description = job_description.strip()

    def _tool_search_resume(self, query: str) -> str:
        chunks = self.vector_store.search(query, k=4)
        if not chunks:
            return "No matching sections found in the resume."
        return "\n\n---\n\n".join(
            f"[Chunk {c['chunk_id']} | similarity={c['score']}]\n{c['content']}"
            for c in chunks
        )

    def _tool_analyze_ats(self) -> str:
        resume_kws = set(_extract_keywords(self.resume_text))
        jd_kws = _extract_keywords(self.job_description) if self.job_description else []

        if jd_kws:
            matched = [kw for kw in jd_kws if kw in resume_kws]
            missing = [kw for kw in jd_kws if kw not in resume_kws]
            kw_score = round((len(matched) / max(len(jd_kws), 1)) * 75)
        else:
            matched = sorted(resume_kws)
            missing = ["Add a target Job Description to detect role-specific gaps"]
            kw_score = min(70, len(resume_kws) * 6)

        has_metrics = bool(re.search(r"\b\d+[%+]|\b\d+\s*(users|ms|seconds|hours|projects)\b", self.resume_text.lower()))
        has_sections = sum(
            1 for sec in ("education", "skills", "projects", "experience", "internship")
            if sec in self.resume_text.lower()
        )
        bonus = (10 if has_metrics else 3) + min(15, has_sections * 4)
        total_score = max(35, min(96, kw_score + bonus))

        matched_str = ", ".join(f"`{k}`" for k in matched) if matched else "_None detected_"
        missing_str = ", ".join(f"`{k}`" for k in missing) if missing else "_None — great coverage!_"

        return (
            "### 📊 ATS & Job Description Match Report *(Offline RAG Mode)*\n\n"
            f"**Estimated Match Score:** **{total_score} / 100**\n\n"
            f"- **Matched Keywords & Strengths:** {matched_str}\n"
            f"- **Missing Skills / Keyword Gaps:** {missing_str}\n\n"
            "#### Top 3 Actionable Fixes\n"
            "1. **Mirror JD Keywords:** Naturally integrate missing keywords into your Skills and Project descriptions.\n"
            "2. **Quantify Impact:** Add measurable numbers (e.g., latency reduced by 30%, 200+ users, 95% accuracy) to project bullets.\n"
            "3. **Use Clean Section Headings:** Keep standard ATS headings (`Education`, `Technical Skills`, `Projects`, `Experience`)."
        )

    def _tool_mock_interview(self, count: int = 5) -> str:
        resume_kws = _extract_keywords(self.resume_text)
        jd_kws = _extract_keywords(self.job_description) if self.job_description else []
        focus_skills = jd_kws[:3] if jd_kws else resume_kws[:3]
        skills_label = ", ".join(focus_skills) if focus_skills else "Python and system design"
        projects = _extract_projects(self.resume_text)
        proj_ref = projects[0] if projects else "your flagship project"

        questions = [
            (
                f"Walk me through **{proj_ref}** — what architecture did you choose and what bottleneck did you solve?",
                "Clear problem statement, component breakdown, and trade-offs.",
            ),
            (
                f"How does your experience with **{skills_label}** apply to building production AI/software features?",
                "Practical understanding of tools, error handling, and APIs.",
            ),
            (
                "In a RAG pipeline, how do chunk size, chunk overlap, and embedding quality affect retrieval accuracy?",
                "Understanding of context fragmentation, recall vs. precision, and vector similarity.",
            ),
            (
                "How do you handle API rate limits, invalid inputs, and secret keys securely in your backend?",
                "Environment variables (.env), try/except handling, and graceful user feedback.",
            ),
            (
                "Tell me about a tough bug or deadline you faced while building a project and how you resolved it.",
                "Structured STAR response (Situation, Task, Action, Result).",
            ),
        ]

        lines = ["### 🎤 Tailored Mock Interview Questions *(Offline Mode)*\n"]
        for idx, (q, hint) in enumerate(questions[:count], start=1):
            lines.append(f"{idx}. {q}\n   - *What interviewer looks for:* {hint}")
        return "\n\n".join(lines)

    def _tool_rewrite_bullets(self, user_message: str) -> str:
        candidates = [
            line.strip(" -•*\t")
            for line in user_message.splitlines()
            if len(line.strip()) > 12 and not line.lower().startswith(("use `rewrite", "search my resume", "find my project"))
        ]
        if not candidates:
            candidates = _extract_projects(self.resume_text)[:3]
        if not candidates:
            candidates = ["Built an AI application using Python and LangChain."]

        lines = ["### ✍️ STAR-Format Resume Bullet Upgrades *(Offline Mode)*\n"]
        for raw in candidates[:4]:
            clean = raw.rstrip(".")
            lines.append(
                f"- **Original:** {clean}\n"
                f"  - **STAR Upgrade:** Engineered and deployed *{clean}* using modular architecture and automated validation, improving reliability and reducing manual effort by **[X%]**."
            )
        return "\n\n".join(lines)

    def run(self, user_message: str, chat_history: list[dict[str, str]] | None = None) -> AgentResponse:
        lower = user_message.lower()
        tool_calls: list[dict[str, Any]] = []

        if any(word in lower for word in ("ats", "score", "match", "gap", "jd", "job description")):
            out = self._tool_analyze_ats()
            tool_calls.append({"name": "analyze_ats_and_jd_match", "args": {"focus_area": "overall"}, "output": out})
            return AgentResponse(answer=out, tool_calls=tool_calls)

        if any(word in lower for word in ("interview", "question", "mock", "viva")):
            out = self._tool_mock_interview(count=5)
            tool_calls.append({"name": "generate_mock_interview_questions", "args": {"difficulty": "medium", "count": 5}, "output": out})
            return AgentResponse(answer=out, tool_calls=tool_calls)

        if any(word in lower for word in ("rewrite", "bullet", "star", "improve")):
            search_out = self._tool_search_resume("projects experience skills")
            tool_calls.append({"name": "search_resume", "args": {"query": "projects experience skills"}, "output": search_out})
            out = self._tool_rewrite_bullets(user_message)
            tool_calls.append({"name": "rewrite_resume_bullets", "args": {"bullets_or_section": "projects"}, "output": out})
            return AgentResponse(answer=out, tool_calls=tool_calls)

        # Default: RAG semantic lookup on resume
        search_out = self._tool_search_resume(user_message)
        tool_calls.append({"name": "search_resume", "args": {"query": user_message}, "output": search_out})
        answer = (
            "### 🔍 Relevant Resume Context *(Offline RAG Mode)*\n\n"
            f"{search_out}\n\n"
            "---\n"
            "💡 *Tip: Try asking for **ATS & JD Match**, **Mock Interview Questions**, or **STAR Bullet Rewrites**.*"
        )
        return AgentResponse(answer=answer, tool_calls=tool_calls)
