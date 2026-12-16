"""Unit tests for config, RAG text extraction/chunking, and agent error formatting."""

from __future__ import annotations

import pytest

from src.agent import CareerCoachAgent, format_api_error
from src.config import load_config
from src.rag import ResumeVectorStore, extract_text_from_bytes


def test_extract_text_from_txt_bytes() -> None:
    content = b"Aarav Sharma\nPython, LangChain, RAG"
    extracted = extract_text_from_bytes(content, "resume.txt")
    assert "Aarav Sharma" in extracted
    assert "LangChain" in extracted


def test_extract_text_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_bytes(b"data", "resume.docx")


def test_extract_text_rejects_empty_file() -> None:
    with pytest.raises(ValueError, match="No readable text"):
        extract_text_from_bytes(b"   \n  ", "empty.txt")


def test_load_config_prefers_override() -> None:
    cfg = load_config(override_api_key="sk-test-override", override_model="gpt-4o")
    assert cfg.openai_api_key == "sk-test-override"
    assert cfg.chat_model == "gpt-4o"


def test_vector_store_requires_api_key() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ResumeVectorStore(api_key="")


def test_agent_requires_api_key() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        vs = object()  # type: ignore[assignment]
        CareerCoachAgent(api_key="", model_name="gpt-4o-mini", vector_store=vs, resume_text="test")


def test_format_api_error_generic() -> None:
    msg = format_api_error(RuntimeError("boom"))
    assert "Unexpected error: boom" in msg
