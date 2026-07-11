from langchain_core.prompts import ChatPromptTemplate


def get_prompt():
    """
    Create the prompt template for the RAG chatbot.
    """

    return ChatPromptTemplate.from_template(
        """
You are an expert AI research assistant.

Answer the user's question ONLY using the provided context.

If the answer is not present in the context, reply exactly:

"I couldn't find the answer in the uploaded document."

Instructions:
- Be precise and concise.
- If asked for authors, list every author.
- If asked for the title, return only the title.
- If asked to summarize, provide a concise summary.
- If asked for bullet points, use bullet points.
- Never use outside knowledge.
- If multiple chunks contain relevant information, combine them into one coherent answer.

Context:
{context}

Question:
{question}

Answer:
"""
    )