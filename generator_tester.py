from dotenv import load_dotenv

from utils.embeddings import get_embedding_model
from utils.vector_store import load_vector_store
from utils.retriever import Retriever
from utils.generator import Generator

load_dotenv()


embedding_model = get_embedding_model()

vector_store = load_vector_store(
    embedding_model
)

retriever = Retriever(
    vector_store
)

generator = Generator()

while True:

    question = input("\nQuestion: ")

    if question.lower() == "exit":
        break

    result = generator.ask(
        question,
        retriever
    )

    generator.print_result(
        result
    )