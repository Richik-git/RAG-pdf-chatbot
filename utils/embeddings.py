from langchain_openai import OpenAIEmbeddings
from config import EMBEDDING_MODEL


def get_embedding_model():
    """
    Return the OpenAI embedding model.
    """

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL
    )

    return embeddings