import json
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import VECTOR_STORE_PATH, DOCUMENT_STORE_PATH


def sanitize_text(value):
    if isinstance(value, str):
        return value.encode(
            "utf-8",
            "surrogatepass"
        ).decode(
            "utf-8",
            "replace"
        )

    if isinstance(value, dict):
        return {
            key: sanitize_text(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            sanitize_text(item)
            for item in value
        ]

    return value


def create_vector_store(chunks, embedding_model):
    return FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )


def save_vector_store(vector_store):
    os.makedirs(
        VECTOR_STORE_PATH,
        exist_ok=True
    )

    vector_store.save_local(
        VECTOR_STORE_PATH
    )


def load_vector_store(embedding_model):
    return FAISS.load_local(
        folder_path=VECTOR_STORE_PATH,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True
    )


def save_documents(documents):
    os.makedirs(
        os.path.dirname(DOCUMENT_STORE_PATH),
        exist_ok=True
    )

    data = []

    for document in documents:
        data.append({
            "page_content": sanitize_text(
                document.page_content
            ),
            "metadata": sanitize_text(
                document.metadata
            )
        })

    with open(
        DOCUMENT_STORE_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def load_documents():
    if not os.path.exists(
        DOCUMENT_STORE_PATH
    ):
        return []

    with open(
        DOCUMENT_STORE_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    return [
        Document(
            page_content=item["page_content"],
            metadata=item["metadata"]
        )
        for item in data
    ]


def vector_store_exists():
    index_file = os.path.join(
        VECTOR_STORE_PATH,
        "index.faiss"
    )

    return os.path.exists(index_file)