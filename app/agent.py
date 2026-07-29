from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from app.llm import build_chat_model


def build_demo_chain() -> tuple[str, Runnable]:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{system_prompt}"),
            ("system", "Relevant memory:\n{memory_context}"),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ]
    )
    mode, model = build_chat_model()

    # Keep the provider stream intact so /chat/stream can emit true deltas.
    return mode, prompt | model
