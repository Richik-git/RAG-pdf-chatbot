from typing import Dict, List

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from config import (
    LLM_MODEL,
    TEMPERATURE,
)

from utils.prompt import get_prompt
from utils.retriever import Retriever


class Generator:

    def __init__(self):

        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=TEMPERATURE
        )

        self.prompt = get_prompt()

        self.chain = self.prompt | self.llm

    def _build_context(
        self,
        documents: List[Document]
    ) -> str:

        context = ""

        for document in documents:

            page = document.metadata.get("page", 0) + 1

            context += f"\n========== PAGE {page} ==========\n"

            context += document.page_content

            context += "\n"

        return context

    def ask(
        self,
        question: str,
        retriever: Retriever
    ) -> Dict:

        documents = retriever.retrieve(question)

        question_lower = question.lower()

        # -----------------------------------------
        # Special handling for research papers
        # -----------------------------------------

        if any(
            word in question_lower
            for word in [
                "title",
                "author",
                "authors",
                "abstract",
            ]
        ):

            first_page_docs = retriever.retrieve(
                "title abstract authors"
            )

            existing = {
                doc.page_content
                for doc in documents
            }

            for doc in first_page_docs:

                if doc.page_content not in existing:

                    documents.insert(0, doc)

        print("\n" + "=" * 80)
        print("QUESTION:")
        print(question)
        print("=" * 80)

        retriever.print_documents(documents)

        context = self._build_context(documents)

        response = self.chain.invoke(
            {
                "context": context,
                "question": question,
            }
        )

        pages = retriever.get_source_pages(
            documents
        )

        return {
            "answer": response.content,
            "documents": documents,
            "pages": pages,
        }