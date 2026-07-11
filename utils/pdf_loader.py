from langchain_community.document_loaders import PyPDFLoader


def load_pdf(path: str):
    """
    Load a PDF and return a list of LangChain Document objects.
    """

    loader = PyPDFLoader(path)

    documents = loader.load()

    return documents