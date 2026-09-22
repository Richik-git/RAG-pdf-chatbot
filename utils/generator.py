from typing import List

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from config import LLM_MODEL, TEMPERATURE
from utils.prompt import (
    get_answer_prompt,
    get_rewrite_prompt
)


class Generator:

    def __init__(self):

        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=TEMPERATURE
        )

        self.answer_prompt = get_answer_prompt()
        self.rewrite_prompt = get_rewrite_prompt()

    def _format_history(
        self,
        history
    ):

        if not history:
            return "No previous conversation."

        lines = []

        for message in history[-8:]:
            role = message["role"]
            content = message["content"]

            lines.append(
                f"{role}: {content}"
            )

        return "\n".join(lines)

    def rewrite_question(
        self,
        question,
        history
    ):

        if not history:
            return question

        prompt = self.rewrite_prompt.invoke({
            "history": self._format_history(history),
            "question": question
        })

        response = self.llm.invoke(prompt)

        return response.content.strip()

    def build_context(
        self,
        documents: List[Document]
    ):

        sections = []

        for document in documents:

            page = document.metadata.get(
                "page",
                0
            ) + 1

            source = document.metadata.get(
                "document",
                "Unknown document"
            )

            sections.append(
                f"""
Document: {source}
Page: {page}

{document.page_content}
"""
            )

        return "\n".join(sections)

    def stream_answer(
        self,
        question,
        documents
    ):

        context = self.build_context(
            documents
        )

        prompt = self.answer_prompt.invoke({
            "context": context,
            "question": question
        })

        for chunk in self.llm.stream(prompt):
            if chunk.content:
                yield chunk.content

    def get_sources(
        self,
        documents
    ):

        sources = []

        seen = set()

        for document in documents:

            source = document.metadata.get(
                "document",
                "Unknown document"
            )

            page = document.metadata.get(
                "page",
                0
            ) + 1

            key = (
                source,
                page
            )

            if key in seen:
                continue

            seen.add(key)

            sources.append({
                "document": source,
                "page": page,
                "content": document.page_content,
                "score": document.metadata.get(
                    "rerank_score"
                )
            })

        return sources