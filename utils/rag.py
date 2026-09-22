import os

from utils.pdf_loader import load_pdf
from utils.splitter import split_documents
from utils.embeddings import get_embedding_model

from utils.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    save_documents,
    load_documents,
    vector_store_exists
)

from utils.hybrid_retriever import HybridRetriever
from utils.reranker import Reranker
from utils.generator import Generator


class RAG:

    def __init__(self):

        self.embedding_model = get_embedding_model()

        self.generator = Generator()

        self.reranker = Reranker(
            top_k=5
        )

        self.vector_store = None
        self.documents = []

        self.retriever = None

        self.ready = False

        if vector_store_exists():

            self.vector_store = load_vector_store(
                self.embedding_model
            )

            self.documents = load_documents()

            if self.documents:

                self.retriever = HybridRetriever(
                    self.vector_store,
                    self.documents
                )

                self.ready = True

    def process_pdfs(
        self,
        pdf_paths
    ):

        all_documents = []

        for pdf_path in pdf_paths:

            documents = load_pdf(
                pdf_path
            )

            chunks = split_documents(
                documents
            )

            all_documents.extend(
                chunks
            )

        if not all_documents:
            raise ValueError(
                "No readable content found in the PDFs."
            )

        self.vector_store = create_vector_store(
            all_documents,
            self.embedding_model
        )

        save_vector_store(
            self.vector_store
        )

        save_documents(
            all_documents
        )

        self.documents = all_documents

        self.retriever = HybridRetriever(
            self.vector_store,
            self.documents
        )

        self.ready = True

    def ask(
        self,
        question,
        history=None,
        selected_documents=None
    ):

        if not self.ready:
            raise RuntimeError(
                "Please process documents first."
            )

        search_query = self.generator.rewrite_question(
            question,
            history or []
        )

        documents = self.retriever.retrieve(
            search_query,
            selected_documents
        )

        documents = self.reranker.rerank(
            search_query,
            documents
        )

        return {
            "search_query": search_query,
            "documents": documents,
            "sources": self.generator.get_sources(
                documents
            )
        }

    def stream_answer(
        self,
        question,
        documents
    ):

        return self.generator.stream_answer(
            question,
            documents
        )

    def get_document_names(self):

        return sorted({
            document.metadata.get(
                "document"
            )
            for document in self.documents
            if document.metadata.get(
                "document"
            )
        })