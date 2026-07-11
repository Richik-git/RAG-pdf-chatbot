from typing import List

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from config import TOP_K_RESULTS


class Retriever:
    """
    Wrapper around the FAISS Vector Store.

    Responsible for:
    - Creating the retriever
    - Retrieving relevant documents
    - Returning source pages
    - Printing retrieved documents for debugging
    """

    def __init__(
        self,
        vector_store: VectorStore,
        k: int = TOP_K_RESULTS,
    ):

        self.vector_store = vector_store

        # -------- CHANGE IS HERE --------
        self.retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": 20,
            },
        )

    def retrieve(
        self,
        question: str,
    ) -> List[Document]:
        """
        Retrieve relevant documents.
        """

        return self.retriever.invoke(question)

    def get_source_pages(
        self,
        documents: List[Document],
    ) -> List[int]:
        """
        Return unique page numbers.
        """

        pages = sorted(
            {
                doc.metadata.get("page", 0) + 1
                for doc in documents
            }
        )

        return pages

    def print_documents(
        self,
        documents: List[Document],
    ) -> None:
        """
        Print retrieved documents.
        Useful for debugging.
        """

        print("\n" + "=" * 80)
        print("Retrieved Documents")
        print("=" * 80)

        for i, doc in enumerate(documents, start=1):

            page = doc.metadata.get("page", 0) + 1

            print(f"\nChunk {i}")
            print(f"Page : {page}")

            print("-" * 80)

            print(doc.page_content[:700])

            print()