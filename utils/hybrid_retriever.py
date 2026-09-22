from collections import defaultdict

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from config import SEMANTIC_TOP_K, KEYWORD_TOP_K


class HybridRetriever:

    def __init__(
        self,
        vector_store,
        documents
    ):
        self.vector_store = vector_store
        self.documents = documents

        self.bm25 = BM25Retriever.from_documents(
            documents
        )

        self.bm25.k = KEYWORD_TOP_K

    def _filter_documents(
        self,
        documents,
        selected_documents
    ):
        if not selected_documents:
            return documents

        return [
            document
            for document in documents
            if document.metadata.get("document")
            in selected_documents
        ]

    def _document_key(self, document):
        return (
            document.metadata.get("document", ""),
            document.metadata.get("page", 0),
            document.metadata.get("chunk_id", 0)
        )

    def retrieve(
        self,
        query,
        selected_documents=None
    ):
        semantic_results = (
            self.vector_store.similarity_search_with_score(
                query,
                k=SEMANTIC_TOP_K
            )
        )

        semantic_documents = [
            document
            for document, _ in semantic_results
        ]

        semantic_documents = self._filter_documents(
            semantic_documents,
            selected_documents
        )

        keyword_documents = self.bm25.invoke(query)

        keyword_documents = self._filter_documents(
            keyword_documents,
            selected_documents
        )

        combined = defaultdict(
            lambda: {
                "document": None,
                "score": 0
            }
        )

        for rank, document in enumerate(
            semantic_documents
        ):
            key = self._document_key(document)

            combined[key]["document"] = document
            combined[key]["score"] += (
                1 / (rank + 1)
            )

        for rank, document in enumerate(
            keyword_documents
        ):
            key = self._document_key(document)

            combined[key]["document"] = document
            combined[key]["score"] += (
                1 / (rank + 1)
            )

        results = sorted(
            combined.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return [
            item["document"]
            for item in results
        ]