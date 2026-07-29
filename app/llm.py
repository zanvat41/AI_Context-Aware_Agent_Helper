from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda


def get_model_mode() -> str:
    return os.getenv("MODEL_PROVIDER", "demo").strip().lower()


def get_model_config() -> dict[str, str]:
    mode = get_model_mode()
    if mode == "deepseek":
        return {
            "provider": "deepseek",
            "model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        }
    if mode == "ollama":
        return {
            "provider": "ollama",
            "model": os.getenv("OLLAMA_MODEL", "llama3.1"),
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        }
    return {
        "provider": "demo",
        "model": "demo-deterministic",
        "base_url": "local",
    }


def build_chat_model() -> tuple[str, BaseChatModel | RunnableLambda]:
    mode = get_model_mode()

    if mode == "deepseek":
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            temperature=0,
            streaming=True,
        )
        return mode, model

    if mode == "ollama":
        from langchain_ollama import ChatOllama

        model = ChatOllama(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            temperature=0,
            streaming=True,
        )
        return mode, model

    return "demo", RunnableLambda(_demo_llm)


def _demo_llm(prompt_value: object) -> str:
    messages = prompt_value.to_messages()  # type: ignore[attr-defined]
    input_text = ""
    memory_context = ""

    for message in messages:
        if isinstance(message, SystemMessage) and message.content.startswith("Relevant memory:"):
            memory_context = message.content.removeprefix("Relevant memory:\n").strip()
        elif isinstance(message, HumanMessage):
            input_text = message.content

    if memory_context and memory_context.lower() != "none":
        return f"I used memory context: {memory_context}. You asked: {input_text}"
    return f"Demo reply: {input_text}"
