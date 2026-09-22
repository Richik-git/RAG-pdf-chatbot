import os

from langchain_community.document_loaders import PyPDFLoader


def clean_text(text):
    return text.encode(
        "utf-8",
        "surrogatepass"
    ).decode(
        "utf-8",
        "replace"
    )


def load_pdf(path: str):
    loader = PyPDFLoader(path)

    documents = loader.load()

    filename = os.path.basename(path)

    cleaned_documents = []

    for document in documents:

        document.page_content = clean_text(
            document.page_content
        )

        document.metadata["source"] = filename
        document.metadata["document"] = filename

        cleaned_documents.append(
            document
        )

    return cleaned_documents