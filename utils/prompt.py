from langchain_core.prompts import ChatPromptTemplate


def get_answer_prompt():

    return ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are a document question-answering assistant.

Answer the user's question only using the provided document context.

If the answer cannot be found in the provided context, say:

"I couldn't find the answer in the provided documents."

Do not use outside knowledge.

Be accurate, concise, and clear.

When useful, mention the relevant document and page number.

Context:
{context}
"""
        ),
        (
            "human",
            "{question}"
        )
    ])


def get_rewrite_prompt():

    return ChatPromptTemplate.from_messages([
        (
            "system",
            """
Rewrite the user's latest question into a standalone search query.

Use the conversation history to resolve references such as:
"it", "they", "this", "that paper", "the previous study", and similar references.

Do not answer the question.

Return only the rewritten search query.

Conversation:
{history}
"""
        ),
        (
            "human",
            "{question}"
        )
    ])