import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings


def create_vector_store(
    chunks: list[Document],
    embedding_model: OpenAIEmbeddings
) -> VectorStore:

    return FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )


def save_vector_store(
    vector_store: VectorStore,
    folder_name: str
):

    path = os.path.join(
        "vectorstore",
        folder_name
    )

    os.makedirs(path, exist_ok=True)

    vector_store.save_local(path)


def load_vector_store(
    embedding_model: OpenAIEmbeddings,
    folder_name: str
):

    path = os.path.join(
        "vectorstore",
        folder_name
    )

    return FAISS.load_local(
        folder_path=path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True
    )


def vector_store_exists(
    folder_name: str
) -> bool:

    path = os.path.join(
        "vectorstore",
        folder_name
    )

    return os.path.exists(path)