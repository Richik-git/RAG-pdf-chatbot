from dotenv import load_dotenv

from utils.rag import RAG

load_dotenv()

rag = RAG()

rag.process_pdf("data/paper.pdf")

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        break

    result = rag.ask(question)

    print("\nAnswer:\n")

    print(result["answer"])

    print("\nPages:", result["pages"])