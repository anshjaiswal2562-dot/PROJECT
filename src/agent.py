"""LangGraph AI Agent with custom tool calling backed by FAISS RAG and OpenAI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import openai
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from src.rag import ResumeVectorStore

SYSTEM_PROMPT = """You are Smart Career & Resume Coach, an expert AI career advisor, ATS specialist, and technical interviewer.

You have access to tools to inspect the candidate's resume (via RAG vector search), evaluate ATS & Job Description match, generate tailored mock interview questions, and rewrite resume bullet points using the STAR method.

Guidelines:
- Always ground your answers in the candidate's actual resume using `search_resume` or the other specialized tools before making claims about their background.
- If the user asks about ATS score, skill gaps, or JD fit, call `analyze_ats_and_jd_match`.
- If the user asks for interview prep or mock questions, call `generate_mock_interview_questions`.
- If the user asks to improve or rewrite resume bullets, call `rewrite_resume_bullets`.
- Be constructive, specific, and concise. Format responses cleanly with Markdown headings and bullet points.
"""


@dataclass
class AgentResponse:
    """Structured response from the career agent, including tool trace."""

    answer: str
    tool_calls: list[dict[str, Any]]


def format_api_error(exc: Exception) -> str:
    """Return a user-friendly message for OpenAI and runtime errors."""
    if isinstance(exc, openai.AuthenticationError):
        return "Authentication failed: Please check that your `OPENAI_API_KEY` is valid and active."
    if isinstance(exc, openai.RateLimitError):
        return "OpenAI rate limit or quota exceeded. Please check your billing/quota or wait a moment."
    if isinstance(exc, openai.APIConnectionError):
        return "Network error: Could not connect to OpenAI API. Check your internet connection."
    if isinstance(exc, openai.APIError):
        return f"OpenAI API error: {exc}"
    return f"Unexpected error: {exc}"


class CareerCoachAgent:
    """Tool-calling LangGraph agent for resume RAG, ATS analysis, and interview prep."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        vector_store: ResumeVectorStore,
        resume_text: str,
        job_description: str = "",
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required to initialize the agent.")

        self.llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            temperature=0.3,
        )
        self.vector_store = vector_store
        self.resume_text = resume_text
        self.job_description = job_description.strip()
        self.tools = self._build_tools()
        self.graph = create_react_agent(self.llm, tools=self.tools)

    def _build_tools(self) -> list[Any]:
        vector_store = self.vector_store
        resume_text = self.resume_text
        job_description = self.job_description
        llm = self.llm

        @tool
        def search_resume(query: str) -> str:
            """Search the candidate's indexed resume using semantic RAG retrieval.
            Use this tool to look up specific skills, projects, education, internships, or achievements.
            """
            chunks = vector_store.search(query, k=4)
            if not chunks:
                return "No matching sections found in the resume."
            formatted = [
                f"[Chunk {c['chunk_id']} | distance={c['score']}]\n{c['content']}"
                for c in chunks
            ]
            return "\n\n---\n\n".join(formatted)

        @tool
        def analyze_ats_and_jd_match(focus_area: str = "overall") -> str:
            """Analyze how well the candidate's resume matches the target Job Description (JD) and ATS best practices.
            Args:
                focus_area: Specific area to emphasize (e.g., 'overall', 'technical skills', 'projects').
            """
            jd_section = job_description if job_description else "No Job Description provided. Perform a general software/AI engineering ATS review."
            prompt = (
                f"Focus area: {focus_area}\n\n"
                f"=== CANDIDATE RESUME ===\n{resume_text}\n\n"
                f"=== TARGET JOB DESCRIPTION ===\n{jd_section}\n\n"
                "Provide a structured ATS & JD Match Report with:\n"
                "1. Estimated Match Score (0-100) with brief justification\n"
                "2. Matched Keywords & Strengths\n"
                "3. Missing Skills / Keyword Gaps\n"
                "4. Top 3 Actionable Fixes to improve ATS ranking"
            )
            result = llm.invoke([HumanMessage(content=prompt)])
            return str(result.content)

        @tool
        def generate_mock_interview_questions(difficulty: str = "medium", count: int = 5) -> str:
            """Generate tailored technical and behavioral mock interview questions based on the resume and JD.
            Args:
                difficulty: 'easy', 'medium', or 'hard'.
                count: Number of questions to generate (1 to 10).
            """
            safe_count = max(1, min(int(count), 10))
            jd_section = job_description if job_description else "General Software / AI Engineering role"
            prompt = (
                f"Generate {safe_count} {difficulty}-level mock interview questions tailored to this candidate.\n"
                "Mix project deep-dive questions, technical concepts, and 1 behavioral question.\n"
                "For each question, include a short 'What the interviewer is looking for' hint.\n\n"
                f"=== CANDIDATE RESUME ===\n{resume_text}\n\n"
                f"=== TARGET ROLE / JD ===\n{jd_section}"
            )
            result = llm.invoke([HumanMessage(content=prompt)])
            return str(result.content)

        @tool
        def rewrite_resume_bullets(bullets_or_section: str) -> str:
            """Rewrite weak resume bullet points or a project section into impactful STAR-format bullets.
            Args:
                bullets_or_section: The bullet points or section name/text to improve.
            """
            prompt = (
                "Rewrite the following resume content into strong, ATS-friendly bullet points using the STAR method "
                "(Action Verb + Task/Tech + Measurable Impact).\n"
                "Keep facts truthful to the original resume; use placeholders like [X%] only where metrics are missing.\n\n"
                f"=== CONTENT TO IMPROVE ===\n{bullets_or_section}\n\n"
                f"=== FULL RESUME CONTEXT ===\n{resume_text}"
            )
            result = llm.invoke([HumanMessage(content=prompt)])
            return str(result.content)

        return [
            search_resume,
            analyze_ats_and_jd_match,
            generate_mock_interview_questions,
            rewrite_resume_bullets,
        ]

    def run(self, user_message: str, chat_history: list[dict[str, str]] | None = None) -> AgentResponse:
        """Execute the LangGraph agent for a user query and return answer + tool call trace."""
        messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT)]
        for msg in (chat_history or [])[-6:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=user_message))

        try:
            state = self.graph.invoke({"messages": messages})
        except Exception as exc:
            raise RuntimeError(format_api_error(exc)) from exc

        result_messages = state.get("messages", [])
        tool_calls: list[dict[str, Any]] = []
        final_answer = "I could not generate a response. Please try again."

        # Extract tool calls and outputs from this turn (after the last HumanMessage)
        last_human_idx = 0
        for idx, msg in enumerate(result_messages):
            if isinstance(msg, HumanMessage):
                last_human_idx = idx

        tool_outputs_by_id: dict[str, str] = {}
        for msg in result_messages[last_human_idx + 1 :]:
            if isinstance(msg, ToolMessage):
                tool_outputs_by_id[msg.tool_call_id] = str(msg.content)

        for msg in result_messages[last_human_idx + 1 :]:
            if isinstance(msg, AIMessage):
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        tc_id = tc.get("id", "")
                        tool_calls.append(
                            {
                                "name": tc.get("name", "unknown_tool"),
                                "args": tc.get("args", {}),
                                "output": tool_outputs_by_id.get(tc_id, ""),
                            }
                        )
                elif msg.content:
                    final_answer = str(msg.content)

        return AgentResponse(answer=final_answer, tool_calls=tool_calls)
