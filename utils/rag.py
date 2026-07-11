import os
from typing import Dict

from utils.pdf_loader import load_pdf
from utils.splitter import split_documents
from utils.embeddings import get_embedding_model

from utils.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    vector_store_exists,
)

from utils.retriever import Retriever
from utils.generator import Generator


class RAG:
    """
    Complete RAG Pipeline

    PDF
      ↓
    Loader
      ↓
    Splitter
      ↓
    Embeddings
      ↓
    FAISS
      ↓
    Retriever
      ↓
    Generator
    """

    def __init__(self):

        self.embedding_model = get_embedding_model()

        self.generator = Generator()

        self.retriever = None

        self.current_pdf = None

        self.ready = False

    def process_pdf(self, pdf_path: str) -> None:
        """
        Process a PDF.

        If a FAISS index already exists, load it.
        Otherwise create one and save it.
        """

        pdf_name = os.path.splitext(
            os.path.basename(pdf_path)
        )[0]

        folder_name = pdf_name.replace(" ", "_")

        if vector_store_exists(folder_name):

            print("Loading existing FAISS index...")

            vector_store = load_vector_store(
                self.embedding_model,
                folder_name,
            )

        else:

            print("Creating new FAISS index...")

            documents = load_pdf(pdf_path)

            chunks = split_documents(documents)

            vector_store = create_vector_store(
                chunks,
                self.embedding_model,
            )

            save_vector_store(
                vector_store,
                folder_name,
            )

            print("FAISS index saved.")

        self.retriever = Retriever(vector_store)

        self.current_pdf = pdf_path

        self.ready = True

    def ask(self, question: str) -> Dict:
        """
        Ask a question.

        Returns

        {
            "answer": "...",
            "documents": [...],
            "pages": [...]
        }
        """

        if not self.ready:
            raise RuntimeError(
                "Please process a PDF first."
            )

        return self.generator.ask(
            question,
            self.retriever,
        )